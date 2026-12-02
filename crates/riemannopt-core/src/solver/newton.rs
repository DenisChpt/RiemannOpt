//! # Riemannian Newton Method
//!
//! This module implements the Newton method for optimization on Riemannian manifolds.
//! Newton's method uses second-order information (Hessian) to achieve quadratic
//! convergence near the optimum, making it one of the most powerful optimization
//! algorithms when applicable.
//!
//! ## Mathematical Foundation
//!
//! At each point x_k ∈ ℳ, we solve the Newton equation:
//! ```text
//! Hess f(x_k)[η_k] = -grad f(x_k)
//! ```
//! The system is solved approximately using a linear Conjugate Gradient (tCG)
//! method, which only requires Hessian-vector products.
//!
//! ## Preconditioning
//!
//! The inner tCG solver supports preconditioning via the preconditioned CG
//! recurrence:
//! ```text
//!   z = P⁻¹ r,   β = ⟨r_new, z_new⟩ / ⟨r_old, z_old⟩,   p = z + β·p
//! ```
//! Passing [`IdentityPreconditioner`] recovers the original algorithm with
//! zero overhead.
//!
//! [`IdentityPreconditioner`]: crate::preconditioner::IdentityPreconditioner

use num_traits::Float;
use std::fmt::Debug;
use std::time::Instant;

use crate::{
	manifold::Manifold,
	preconditioner::Preconditioner,
	problem::Problem,
	solver::{
		IterationStatus, Solver, SolverResult, StoppingCriterion, TerminationReason,
		line_search::Armijo,
	},
	types::Scalar,
};

/// Configuration for the Riemannian Newton method
#[derive(Debug, Clone)]
pub struct NewtonConfig<T: Scalar> {
	/// Regularization parameter for Hessian (to ensure positive definiteness)
	pub hessian_regularization: T,
	/// Maximum number of CG iterations for solving Newton system
	pub max_cg_iterations: usize,
	/// Tolerance for CG solver relative to gradient norm
	pub cg_tolerance_factor: T,
	/// Armijo line search decrease parameter (c1)
	pub armijo_c: T,
	/// Line search backtracking step multiplier (rho)
	pub backtrack_rho: T,
}

impl<T: Scalar> Default for NewtonConfig<T> {
	fn default() -> Self {
		Self {
			hessian_regularization: <T as Scalar>::from_f64(1e-8),
			max_cg_iterations: 100,
			cg_tolerance_factor: <T as Scalar>::from_f64(0.1),
			armijo_c: <T as Scalar>::from_f64(1e-4),
			backtrack_rho: <T as Scalar>::from_f64(0.5),
		}
	}
}

impl<T: Scalar> NewtonConfig<T> {
	/// The default configuration: regularisation 10⁻⁸, 100 tCG iterations,
	/// forcing factor 0.1.
	pub fn new() -> Self {
		Self::default()
	}

	/// Sets the shift λ of the Newton system (Hess f + λI) d = −grad f.
	#[must_use]
	pub const fn with_regularization(mut self, reg: T) -> Self {
		self.hessian_regularization = reg;
		self
	}

	/// Sets the budget of the inner tCG and its forcing factor θ: it stops
	/// when ‖r‖ ≤ min(θ‖g‖, ‖g‖²), which gives superlinear convergence.
	#[must_use]
	pub const fn with_cg_params(mut self, max_iter: usize, tol_factor: T) -> Self {
		self.max_cg_iterations = max_iter;
		self.cg_tolerance_factor = tol_factor;
		self
	}
}

/// Riemannian Newton method optimizer
#[derive(Debug, Clone)]
pub struct Newton<T: Scalar> {
	config: NewtonConfig<T>,
}

impl<T: Scalar> Newton<T> {
	/// Creates the solver.
	pub const fn new(config: NewtonConfig<T>) -> Self {
		Self { config }
	}

	/// Creates the solver with [`NewtonConfig::default`].
	pub fn with_default_config() -> Self {
		Self::new(NewtonConfig::default())
	}

	/// Solves the Newton system Hess_f(x)\[d\] = −grad_f(x) using preconditioned
	/// Truncated Conjugate Gradient (tCG).
	///
	/// When `use_pre` is `true`, the CG recurrence uses z = P⁻¹r:
	///   β = ⟨r_new, z_new⟩ / ⟨r_old, z_old⟩,   p = z + β·p
	///
	/// When `use_pre` is `false` (IdentityPreconditioner), z is never
	/// touched and the standard CG recurrence is used. The flag is a
	/// compile-time constant after monomorphisation.
	///
	/// # Returns
	/// Whether the returned direction is guaranteed to be a descent direction.
	#[expect(
		clippy::too_many_arguments,
		reason = "buffers are passed in, so that the hot path does not allocate"
	)]
	fn solve_newton_system<M, P, Pre>(
		&self,
		problem: &P,
		manifold: &M,
		point: &M::Point,
		gradient: &M::TangentVector,
		grad_norm: T,
		direction: &mut M::TangentVector,
		cg_r: &mut M::TangentVector,
		cg_z: &mut M::TangentVector,
		cg_p: &mut M::TangentVector,
		cg_hp: &mut M::TangentVector,
		use_pre: bool,
		preconditioner: &Pre,
		pre_ws: &mut Pre::Workspace,
		prob_ws: &mut P::Workspace,
		man_ws: &mut M::Workspace,
	) -> bool
	where
		M: Manifold<T>,
		P: Problem<T, M>,
		Pre: Preconditioner<T, M>,
	{
		// Target residual norm
		let target_res_norm = <T as Float>::min(
			grad_norm * self.config.cg_tolerance_factor,
			grad_norm * grad_norm,
		);

		// d = 0
		manifold.scale_tangent(T::zero(), direction);

		// r = −grad
		manifold.copy_tangent(cg_r, gradient);
		manifold.scale_tangent(-T::one(), cg_r);

		// p = P⁻¹r (or r when unpreconditioned)
		let mut r_dot_z = if use_pre {
			preconditioner.apply(manifold, point, cg_r, cg_z, pre_ws, man_ws);
			manifold.copy_tangent(cg_p, cg_z);
			manifold.inner_product(point, cg_r, cg_z, man_ws)
		} else {
			manifold.copy_tangent(cg_p, cg_r);
			manifold.inner_product(point, cg_r, cg_r, man_ws)
		};

		let reg = self.config.hessian_regularization;

		for cg_iter in 0..self.config.max_cg_iterations {
			// hp = Hess(p) + reg · p
			problem
				.riemannian_hessian_vector_product(manifold, point, cg_p, cg_hp, prob_ws, man_ws);
			manifold.axpy_tangent(reg, cg_p, cg_hp);

			let php = manifold.inner_product(point, cg_p, cg_hp, man_ws);

			// Negative curvature → stop
			if php <= T::zero() {
				if cg_iter == 0 {
					// p is −P⁻¹grad (or −grad); take it as fallback.
					manifold.copy_tangent(direction, cg_p);
				}
				return true;
			}

			let alpha = r_dot_z / php;

			// d ← d + α · p
			manifold.axpy_tangent(alpha, cg_p, direction);

			// r ← r − α · hp
			manifold.axpy_tangent(-alpha, cg_hp, cg_r);

			// ── Preconditioned residual & convergence check ──────────
			let (r_next_norm_sq, r_dot_z_new) = if use_pre {
				preconditioner.apply(manifold, point, cg_r, cg_z, pre_ws, man_ws);
				let rr = manifold.inner_product(point, cg_r, cg_r, man_ws);
				let rz = manifold.inner_product(point, cg_r, cg_z, man_ws);
				(rr, rz)
			} else {
				let rr = manifold.inner_product(point, cg_r, cg_r, man_ws);
				(rr, rr)
			};

			if r_next_norm_sq.sqrt() <= target_res_norm {
				break;
			}

			let beta = r_dot_z_new / r_dot_z;

			// p ← z + β·p  (or r + β·p when unpreconditioned)
			manifold.scale_tangent(beta, cg_p);
			if use_pre {
				manifold.add_tangents(cg_p, cg_z);
			} else {
				manifold.add_tangents(cg_p, cg_r);
			}

			r_dot_z = r_dot_z_new;
		}

		true
	}
}

impl<T: Scalar> Solver<T> for Newton<T> {
	fn name(&self) -> &'static str {
		"Riemannian Newton (truncated CG)"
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
		preconditioner: &mut Pre,
		stopping_criterion: &StoppingCriterion<T>,
	) -> SolverResult<T, M::Point>
	where
		M: Manifold<T>,
		P: Problem<T, M>,
		Pre: Preconditioner<T, M>,
	{
		let start_time = Instant::now();
		let use_pre = !preconditioner.is_identity();
		let line_search = Armijo {
			sufficient_decrease: self.config.armijo_c,
			contraction: self.config.backtrack_rho,
			max_evaluations: 50,
		};

		// ── Allocation ──────────────────────────────────────────────────
		let mut point = initial_point.clone();
		let mut trial = manifold.allocate_point();
		let mut gradient = manifold.allocate_tangent();
		let mut previous_gradient = manifold.allocate_tangent();
		let mut direction = manifold.allocate_tangent();
		let mut step = manifold.allocate_tangent();
		let mut cg_r = manifold.allocate_tangent();
		let mut cg_z = manifold.allocate_tangent();
		let mut cg_p = manifold.allocate_tangent();
		let mut cg_hp = manifold.allocate_tangent();
		let mut prob_ws = problem.create_workspace(manifold, &point);
		let mut man_ws = manifold.create_workspace(&point);
		let mut pre_ws = preconditioner.create_workspace(manifold, &point);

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
			// ── Newton direction by truncated CG ────────────────────────
			self.solve_newton_system(
				problem,
				manifold,
				&point,
				&gradient,
				grad_norm,
				&mut direction,
				&mut cg_r,
				&mut cg_z,
				&mut cg_p,
				&mut cg_hp,
				use_pre,
				preconditioner,
				&mut pre_ws,
				&mut prob_ws,
				&mut man_ws,
			);
			let mut slope = manifold.inner_product(&point, &gradient, &direction, &mut man_ws);
			if slope >= T::zero() {
				manifold.copy_tangent(&mut direction, &gradient);
				manifold.scale_tangent(-T::one(), &mut direction);
				slope = -grad_norm * grad_norm;
			}

			// ── Line search from the Newton step α = 1 ──────────────────
			let outcome = line_search.search(
				manifold,
				problem,
				&point,
				cost,
				slope,
				&direction,
				T::one(),
				&mut step,
				&mut trial,
				&mut prob_ws,
				&mut man_ws,
			);
			status.function_evaluations += outcome.evaluations;
			if !outcome.accepted {
				termination = Some(TerminationReason::LineSearchFailed);
				break;
			}
			let step_norm = manifold.norm(&point, &step, &mut man_ws);

			// ── Move ────────────────────────────────────────────────────
			std::mem::swap(&mut point, &mut trial);
			std::mem::swap(&mut previous_gradient, &mut gradient);
			problem.riemannian_gradient(manifold, &point, &mut gradient, &mut prob_ws, &mut man_ws);
			gradient_evaluations += 1;
			grad_norm = manifold.norm(&point, &gradient, &mut man_ws);
			if use_pre {
				// `trial` now holds the previous iterate.
				preconditioner.update(
					manifold,
					&trial,
					&point,
					&step,
					&previous_gradient,
					&gradient,
					&mut pre_ws,
					&mut man_ws,
				);
			}

			status.previous_cost = Some(cost);
			cost = outcome.cost;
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
