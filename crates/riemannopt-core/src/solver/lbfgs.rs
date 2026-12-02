//! Riemannian limited-memory BFGS.
//!
//! The inverse-Hessian approximation is applied by the two-loop recursion
//! (Nocedal & Wright, *Numerical Optimization*, 2nd ed., Algorithm 7.4) on
//! the m most recent pairs
//!
//! ```text
//! s_k = T(α_k d_k),   y_k = grad f(x_{k+1}) − T(grad f(x_k)),
//! ```
//!
//! all transported to the current tangent space by the manifold's vector
//! transport T at every iteration, with the initial scaling
//! γ = ⟨s, y⟩/⟨y, y⟩ of the newest pair. Steps satisfy the strong Wolfe
//! conditions, whose curvature condition gives ⟨s, y⟩ > 0 for isometric
//! transports (Huang, Gallivan & Absil, SIAM J. Optim. 2015); a pair is
//! stored only if ⟨s, y⟩ ≥ θ‖grad f‖‖s‖² (cautious update, Huang, Absil &
//! Gallivan, Math. Program. 2018), which keeps the approximation positive
//! definite for non-isometric transports too.
//!
//! The memory is a ring buffer allocated before the loop: iterations do not
//! allocate.

use num_traits::Float;
use std::fmt::Debug;
use std::time::Instant;

use crate::{
	manifold::Manifold,
	preconditioner::Preconditioner,
	problem::Problem,
	solver::{
		IterationStatus, Solver, SolverResult, StoppingCriterion, TerminationReason,
		line_search::StrongWolfe,
	},
	types::Scalar,
};

/// Configuration of [`LBFGS`].
#[derive(Debug, Clone)]
pub struct LBFGSConfig<T: Scalar> {
	/// Number m of stored pairs.
	pub memory_size: usize,
	/// θ of the cautious update ⟨s, y⟩ ≥ θ‖grad f‖‖s‖².
	pub cautious_threshold: T,
	/// Sufficient decrease constant c₁ of the Wolfe conditions.
	pub wolfe_c1: T,
	/// Curvature constant c₂ of the Wolfe conditions.
	pub wolfe_c2: T,
	/// Maximum number of evaluations per line search.
	pub max_line_search_evaluations: usize,
}

impl<T: Scalar> Default for LBFGSConfig<T> {
	/// m = 10, θ = 10⁻⁴, c₁ = 10⁻⁴, c₂ = 0.9, 25 evaluations per search.
	fn default() -> Self {
		Self {
			memory_size: 10,
			cautious_threshold: <T as Scalar>::from_f64(1e-4),
			wolfe_c1: <T as Scalar>::from_f64(1e-4),
			wolfe_c2: <T as Scalar>::from_f64(0.9),
			max_line_search_evaluations: 25,
		}
	}
}

impl<T: Scalar> LBFGSConfig<T> {
	/// The default configuration.
	pub fn new() -> Self {
		Self::default()
	}

	/// Sets the memory size m.
	#[must_use]
	pub const fn with_memory_size(mut self, size: usize) -> Self {
		self.memory_size = size;
		self
	}

	/// Sets the cautious-update threshold θ (0 keeps every pair with
	/// ⟨s, y⟩ > 0).
	#[must_use]
	pub const fn with_cautious_threshold(mut self, threshold: T) -> Self {
		self.cautious_threshold = threshold;
		self
	}
}

/// Riemannian L-BFGS.
#[derive(Debug, Clone)]
pub struct LBFGS<T: Scalar> {
	config: LBFGSConfig<T>,
}

impl<T: Scalar> LBFGS<T> {
	/// Creates the solver.
	pub const fn new(config: LBFGSConfig<T>) -> Self {
		Self { config }
	}

	/// Creates the solver with [`LBFGSConfig::default`].
	pub fn with_default_config() -> Self {
		Self::new(LBFGSConfig::default())
	}
}

/// Ring buffer of the curvature pairs, newest at `newest()`.
struct Memory<TV, T> {
	s: Vec<TV>,
	y: Vec<TV>,
	rho: Vec<T>,
	alpha: Vec<T>,
	/// Index of the oldest pair.
	start: usize,
	len: usize,
}

impl<TV, T: Copy> Memory<TV, T> {
	const fn capacity(&self) -> usize {
		self.s.len()
	}

	/// Physical index of the i-th oldest pair.
	const fn index(&self, i: usize) -> usize {
		(self.start + i) % self.capacity()
	}

	/// Slot that receives the next pair (overwriting the oldest when full).
	const fn next_slot(&mut self) -> usize {
		if self.len < self.capacity() {
			self.len += 1;
			self.index(self.len - 1)
		} else {
			let slot = self.start;
			self.start = (self.start + 1) % self.capacity();
			slot
		}
	}
}

impl<T: Scalar + Float> LBFGS<T> {
	/// `direction ← −H gradient` by the two-loop recursion.
	fn two_loop<M: Manifold<T>>(
		manifold: &M,
		point: &M::Point,
		gradient: &M::TangentVector,
		memory: &mut Memory<M::TangentVector, T>,
		direction: &mut M::TangentVector,
		man_ws: &mut M::Workspace,
	) {
		manifold.copy_tangent(direction, gradient);
		for i in (0..memory.len).rev() {
			let k = memory.index(i);
			let a = memory.rho[k] * manifold.inner_product(point, &memory.s[k], direction, man_ws);
			memory.alpha[k] = a;
			manifold.axpy_tangent(-a, &memory.y[k], direction);
		}
		if memory.len > 0 {
			let k = memory.index(memory.len - 1);
			let yy = manifold.inner_product(point, &memory.y[k], &memory.y[k], man_ws);
			// γ = ⟨s, y⟩/⟨y, y⟩ = 1/(ρ⟨y, y⟩)
			manifold.scale_tangent((memory.rho[k] * yy).recip(), direction);
		}
		for i in 0..memory.len {
			let k = memory.index(i);
			let b = memory.rho[k] * manifold.inner_product(point, &memory.y[k], direction, man_ws);
			manifold.axpy_tangent(memory.alpha[k] - b, &memory.s[k], direction);
		}
		manifold.scale_tangent(-T::one(), direction);
	}
}

impl<T: Scalar + Float> Solver<T> for LBFGS<T> {
	fn name(&self) -> &'static str {
		"Riemannian L-BFGS"
	}

	#[expect(
		clippy::too_many_lines,
		reason = "the iteration follows the reference algorithm step by step"
	)]
	fn solve<M, P, Pre>(
		&mut self,
		problem: &P,
		manifold: &M,
		initial_point: &M::Point,
		_preconditioner: &mut Pre,
		stopping_criterion: &StoppingCriterion<T>,
	) -> SolverResult<T, M::Point>
	where
		M: Manifold<T>,
		P: Problem<T, M>,
		Pre: Preconditioner<T, M>,
	{
		let start_time = Instant::now();
		let config = &self.config;
		let line_search = StrongWolfe {
			sufficient_decrease: config.wolfe_c1,
			curvature: config.wolfe_c2,
			max_evaluations: config.max_line_search_evaluations,
			max_step: <T as Scalar>::from_f64(1e10),
		};

		// ── Allocation ──────────────────────────────────────────────────
		let mut point = initial_point.clone();
		let mut trial = manifold.allocate_point();
		let mut gradient = manifold.allocate_tangent();
		let mut trial_gradient = manifold.allocate_tangent();
		let mut direction = manifold.allocate_tangent();
		let mut step = manifold.allocate_tangent();
		let mut transported = manifold.allocate_tangent();
		let mut scratch = manifold.allocate_tangent();
		let m = config.memory_size.max(1);
		let mut memory = Memory {
			s: (0..m).map(|_| manifold.allocate_tangent()).collect(),
			y: (0..m).map(|_| manifold.allocate_tangent()).collect(),
			rho: vec![T::zero(); m],
			alpha: vec![T::zero(); m],
			start: 0,
			len: 0,
		};
		let mut prob_ws = problem.create_workspace(manifold, &point);
		let mut man_ws = manifold.create_workspace(&point);

		// ── Initial state ───────────────────────────────────────────────
		let mut cost =
			problem.cost_and_gradient(manifold, &point, &mut gradient, &mut prob_ws, &mut man_ws);
		let mut grad_norm = manifold.norm(&point, &gradient, &mut man_ws);
		let mut status = IterationStatus {
			iteration: 0,
			function_evaluations: 1,
			cost,
			previous_cost: None,
			gradient_norm: grad_norm,
			step_norm: None,
			elapsed: start_time.elapsed(),
		};
		let mut gradient_evaluations = 1;
		let mut termination = stopping_criterion.check(&status);

		while termination.is_none() {
			// ── Direction ───────────────────────────────────────────────
			Self::two_loop(
				manifold,
				&point,
				&gradient,
				&mut memory,
				&mut direction,
				&mut man_ws,
			);
			let mut slope = manifold.inner_product(&point, &gradient, &direction, &mut man_ws);
			if slope >= T::zero() {
				memory.len = 0;
				manifold.copy_tangent(&mut direction, &gradient);
				manifold.scale_tangent(-T::one(), &mut direction);
				slope = -grad_norm * grad_norm;
			}
			// Without curvature information, the first trial step has unit
			// length (Nocedal & Wright, §6.1); otherwise the quasi-Newton
			// step α = 1.
			let initial = if memory.len == 0 {
				T::one().min(grad_norm.recip())
			} else {
				T::one()
			};

			// ── Line search ─────────────────────────────────────────────
			let outcome = line_search.search(
				manifold,
				problem,
				&point,
				cost,
				slope,
				&direction,
				initial,
				&mut step,
				&mut trial,
				&mut trial_gradient,
				&mut transported,
				&mut prob_ws,
				&mut man_ws,
			);
			status.function_evaluations += outcome.evaluations;
			gradient_evaluations += outcome.evaluations;
			if !outcome.accepted {
				termination = Some(TerminationReason::LineSearchFailed);
				break;
			}
			let step_norm = manifold.norm(&point, &step, &mut man_ws);

			// ── Memory update, in T_{x_{k+1}} ───────────────────────────
			for i in 0..memory.len {
				let k = memory.index(i);
				manifold.vector_transport(&point, &trial, &memory.s[k], &mut scratch, &mut man_ws);
				std::mem::swap(&mut memory.s[k], &mut scratch);
				manifold.vector_transport(&point, &trial, &memory.y[k], &mut scratch, &mut man_ws);
				std::mem::swap(&mut memory.y[k], &mut scratch);
			}
			// s = T(α d) = α T(d), with T(d) left in `transported` by the search.
			manifold.scale_tangent(outcome.alpha, &mut transported);
			// y = grad f(x_{k+1}) − T(grad f(x_k)), built in `scratch`.
			manifold.vector_transport(&point, &trial, &gradient, &mut scratch, &mut man_ws);
			manifold.scale_tangent(-T::one(), &mut scratch);
			manifold.add_tangents(&mut scratch, &trial_gradient);
			let sy = manifold.inner_product(&trial, &transported, &scratch, &mut man_ws);
			let ss = manifold.inner_product(&trial, &transported, &transported, &mut man_ws);
			let new_grad_norm = manifold.norm(&trial, &trial_gradient, &mut man_ws);
			if sy > T::zero() && sy >= config.cautious_threshold * new_grad_norm * ss {
				let k = memory.next_slot();
				std::mem::swap(&mut memory.s[k], &mut transported);
				std::mem::swap(&mut memory.y[k], &mut scratch);
				memory.rho[k] = sy.recip();
			}

			// ── Move ────────────────────────────────────────────────────
			std::mem::swap(&mut point, &mut trial);
			std::mem::swap(&mut gradient, &mut trial_gradient);
			status.previous_cost = Some(cost);
			cost = outcome.cost;
			grad_norm = new_grad_norm;
			status.iteration += 1;
			status.cost = cost;
			status.gradient_norm = grad_norm;
			status.step_norm = Some(step_norm);
			status.elapsed = start_time.elapsed();
			termination = stopping_criterion.check(&status);
		}

		SolverResult::new(
			point,
			cost,
			status.iteration,
			start_time.elapsed(),
			termination.unwrap_or(TerminationReason::MaxIterations),
		)
		.with_function_evaluations(status.function_evaluations)
		.with_gradient_evaluations(gradient_evaluations)
		.with_gradient_norm(grad_norm)
	}
}
