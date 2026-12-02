//! Riemannian Conjugate Gradient solver.
//!
//! Conjugate gradient methods are a class of optimization algorithms that use
//! conjugate directions to achieve faster convergence than steepest descent.
//! This implementation extends classical CG methods to Riemannian manifolds
//! using parallel transport.
//!
//! # Preconditioning
//!
//! All CG variants support preconditioning. Given z = P⁻¹g, the
//! preconditioned recurrence replaces g with z in the β formulas:
//!
//! | Variant          | Standard β                        | Preconditioned β                      |
//! |------------------|-----------------------------------|---------------------------------------|
//! | Fletcher-Reeves  | ⟨g, g⟩ / ⟨g_prev, g_prev⟩        | ⟨g, z⟩ / ⟨g_prev, z_prev⟩            |
//! | Polak-Ribière    | ⟨g, y⟩ / ⟨g_prev, g_prev⟩        | ⟨z, y⟩ / ⟨g_prev, z_prev⟩            |
//! | Hestenes-Stiefel | ⟨g, y⟩ / ⟨d_prev, y⟩             | ⟨z, y⟩ / ⟨d_prev, y⟩                 |
//! | Dai-Yuan         | ⟨g, g⟩ / ⟨d_prev, y⟩             | ⟨g, z⟩ / ⟨d_prev, y⟩                 |
//! | Liu-Storey       | ⟨g, y⟩ / −⟨d_prev, g_prev⟩       | ⟨z, y⟩ / −⟨d_prev, g_prev⟩           |
//! | Hager-Zhang      | ⟨g, y⟩ / ⟨d_prev, y⟩ − 2‖y‖² ⟨d_prev, g⟩ / ⟨d_prev, y⟩² | ⟨z, y⟩ / ⟨d_prev, y⟩ − 2⟨y, P⁻¹y⟩ ⟨d_prev, g⟩ / ⟨d_prev, y⟩² |
//!
//! and the direction becomes d = −z + β·τ(d_prev) instead of d = −g + β·τ(d_prev).
//! Each preconditioned formula is the original one in the coordinates
//! x = Cx̂ with P⁻¹ = CCᵀ (ĝ = Cᵀg, d̂ = C⁻¹d), so scaling P by a constant
//! leaves the iterates unchanged.
//!
//! Passing [`IdentityPreconditioner`] recovers the original algorithm with
//! zero overhead.
//!
//! [`IdentityPreconditioner`]: crate::preconditioner::IdentityPreconditioner
//!
//! # Line search
//!
//! The line search of Hager & Zhang ([`HagerZhangLineSearch`]), as in their
//! code CG_DESCENT: Wolfe conditions, then approximate Wolfe conditions once
//! the cost stagnates to three digits. A line search on values alone, such
//! as the Armijo backtracking of Manopt and Pymanopt, cannot certify a
//! decrease below the rounding error of f, and stalls at gradient norms of
//! the order of √ε; the approximate Wolfe conditions, written with
//! derivatives, reach gradient norms of the order of ε.
//!
//! # Default
//!
//! The default configuration is that of CG_DESCENT: the β of Hager & Zhang,
//! whose directions satisfy ⟨g, d⟩ ≤ −⅞‖g‖² whatever the line search (Hager
//! & Zhang, SIAM J. Optim. 2005, Thm. 1.1), bounded below by η_k =
//! −1/(‖d_k‖ min(η, ‖g_k‖)), which makes the method converge globally under
//! the Wolfe conditions (ibid., Thm. 3.2; on manifolds, Sakai, Sato &
//! Iiduka, Appl. Math. Comput. 2023), and a restart every n iterations. To
//! these it adds Powell's restart test ([`CGConfig::orth_value`]), which
//! Fletcher–Reeves and Dai–Yuan need.

use num_traits::Float;
use std::fmt::Debug;
use std::time::Instant;

use crate::{
	manifold::Manifold,
	preconditioner::Preconditioner,
	problem::Problem,
	solver::{
		IterationStatus, Solver, SolverResult, StoppingCriterion, TerminationReason,
		line_search::{HagerZhangLineSearch, HagerZhangState, Probe},
	},
	types::Scalar,
};

/// Conjugate gradient method variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConjugateGradientMethod {
	/// Fletcher–Reeves (1964).
	FletcherReeves,
	/// Polak–Ribière (1969), truncated at 0 with `use_pr_plus` (PR+).
	PolakRibiere,
	/// Hestenes–Stiefel (1952), truncated at 0.
	HestenesStiefel,
	/// Dai–Yuan (1999).
	DaiYuan,
	/// Hager–Zhang (2005), bounded below by η_k (see
	/// [`CGConfig::hager_zhang_eta`]).
	HagerZhang,
	/// Liu–Storey (1991), truncated at 0.
	LiuStorey,
}

/// Configuration for the Conjugate Gradient solver.
#[derive(Debug, Clone)]
pub struct CGConfig<T: Scalar> {
	/// The formula for β.
	pub method: ConjugateGradientMethod,
	/// Restart along −P⁻¹g every `restart_period` iterations; by default
	/// (`None`) every n iterations, n the dimension of the manifold, as in
	/// CG_DESCENT. With exact line searches, these restarts give n-step
	/// quadratic convergence (Cohen, SIAM J. Numer. Anal. 1972).
	/// `Some(usize::MAX)` never restarts periodically.
	pub restart_period: Option<usize>,
	/// Truncate the Polak–Ribière β at 0 (PR+), which restores global
	/// convergence (Gilbert & Nocedal, 1992).
	pub use_pr_plus: bool,
	/// Lower bound on β, if any.
	pub min_beta: Option<T>,
	/// Upper bound on β, if any.
	pub max_beta: Option<T>,
	/// η > 0 of the lower bound η_k = −1/(‖d_k‖ min(η, ‖g_k‖)) on the
	/// Hager–Zhang β (Hager & Zhang 2005, eq. (1.6)).
	pub hager_zhang_eta: T,
	/// The line search.
	pub line_search: HagerZhangLineSearch<T>,
	/// ν: restart along −P⁻¹g when |⟨g_k, τ(g_{k−1})⟩| > ν‖g_k‖², that is
	/// when successive gradients are far from orthogonal (Powell, Math.
	/// Program. 1977, whose value ν = 0.2 is the default; infinity disables
	/// the test). Fletcher–Reeves and Dai–Yuan need it: their β has ‖g_k‖²
	/// for numerator, stays close to 1 once the steps become short, and so
	/// repeats a poor direction (Hager & Zhang, Pacific J. Optim. 2006,
	/// §3). The other β vanish with y_k and restart by themselves.
	pub orth_value: T,
}

impl<T: Scalar> Default for CGConfig<T> {
	fn default() -> Self {
		Self {
			method: ConjugateGradientMethod::HagerZhang,
			restart_period: None,
			use_pr_plus: true,
			min_beta: None,
			max_beta: None,
			hager_zhang_eta: <T as Scalar>::from_f64(0.01),
			line_search: HagerZhangLineSearch::default(),
			orth_value: <T as Scalar>::from_f64(0.2),
		}
	}
}

impl<T: Scalar> CGConfig<T> {
	/// The default configuration, CG_DESCENT: the Hager–Zhang β and line
	/// search.
	pub fn new() -> Self {
		Self::default()
	}

	/// The default configuration with Fletcher–Reeves.
	pub fn fletcher_reeves() -> Self {
		Self::new().with_method(ConjugateGradientMethod::FletcherReeves)
	}
	/// The default configuration with Polak–Ribière.
	pub fn polak_ribiere() -> Self {
		Self::new().with_method(ConjugateGradientMethod::PolakRibiere)
	}
	/// The default configuration with Hestenes–Stiefel.
	pub fn hestenes_stiefel() -> Self {
		Self::new().with_method(ConjugateGradientMethod::HestenesStiefel)
	}
	/// The default configuration with Dai–Yuan.
	pub fn dai_yuan() -> Self {
		Self::new().with_method(ConjugateGradientMethod::DaiYuan)
	}

	/// Sets [`method`](Self::method).
	#[must_use]
	pub const fn with_method(mut self, method: ConjugateGradientMethod) -> Self {
		self.method = method;
		self
	}
	/// Sets [`restart_period`](Self::restart_period).
	#[must_use]
	pub const fn with_restart_period(mut self, period: usize) -> Self {
		self.restart_period = Some(period);
		self
	}
	/// Sets [`use_pr_plus`](Self::use_pr_plus).
	#[must_use]
	pub const fn with_pr_plus(mut self, use_pr_plus: bool) -> Self {
		self.use_pr_plus = use_pr_plus;
		self
	}
	/// Sets [`min_beta`](Self::min_beta).
	#[must_use]
	pub const fn with_min_beta(mut self, min_beta: T) -> Self {
		self.min_beta = Some(min_beta);
		self
	}
	/// Sets [`max_beta`](Self::max_beta).
	#[must_use]
	pub const fn with_max_beta(mut self, max_beta: T) -> Self {
		self.max_beta = Some(max_beta);
		self
	}
	/// Sets [`line_search`](Self::line_search).
	#[must_use]
	pub const fn with_line_search(mut self, line_search: HagerZhangLineSearch<T>) -> Self {
		self.line_search = line_search;
		self
	}
}

/// Riemannian Conjugate Gradient solver.
#[derive(Debug, Clone)]
pub struct ConjugateGradient<T: Scalar> {
	config: CGConfig<T>,
}

impl<T: Scalar> ConjugateGradient<T> {
	/// Creates the solver.
	pub const fn new(config: CGConfig<T>) -> Self {
		Self { config }
	}

	/// Creates the solver with [`CGConfig::default`].
	pub fn with_default_config() -> Self {
		Self::new(CGConfig::default())
	}
}

impl<T: Scalar> ConjugateGradient<T> {
	/// β of the configured method, from the quantities of [`BetaTerms`].
	fn beta<M: Manifold<T>>(
		&self,
		manifold: &M,
		point: &M::Point,
		t: &BetaTerms<'_, M::TangentVector, T>,
		man_ws: &mut M::Workspace,
	) -> T {
		// The denominators are inner products of the size of ‖g‖²: positive
		// under the Wolfe conditions, and tiny near a minimiser. Only a
		// quotient that is not a number (0/0, ∞/∞) marks a breakdown, and
		// restarts the direction along −P⁻¹g.
		let ratio = |num: T, den: T| {
			let q = num / den;
			if Float::is_finite(q) { q } else { T::zero() }
		};
		let beta = match self.config.method {
			ConjugateGradientMethod::FletcherReeves => ratio(t.g_dot_z, t.prev_g_dot_z),
			ConjugateGradientMethod::PolakRibiere => {
				let b = ratio(
					manifold.inner_product(point, t.z, t.y, man_ws),
					t.prev_g_dot_z,
				);
				if self.config.use_pr_plus {
					b.max(T::zero())
				} else {
					b
				}
			}
			ConjugateGradientMethod::HestenesStiefel => ratio(
				manifold.inner_product(point, t.z, t.y, man_ws),
				manifold.inner_product(point, t.d_prev, t.y, man_ws),
			)
			.max(T::zero()),
			ConjugateGradientMethod::DaiYuan => ratio(
				t.g_dot_z,
				manifold.inner_product(point, t.d_prev, t.y, man_ws),
			),
			ConjugateGradientMethod::HagerZhang => {
				// β = ⟨y, z⟩/⟨d, y⟩ − 2 ⟨y, P⁻¹y⟩ ⟨d, g⟩/⟨d, y⟩² (Hager & Zhang,
				// 2005; preconditioned as in Hager & Zhang, 2013).
				let dy = manifold.inner_product(point, t.d_prev, t.y, man_ws);
				let zy = manifold.inner_product(point, t.z, t.y, man_ws);
				let dg = manifold.inner_product(point, t.d_prev, t.g, man_ws);
				let two = <T as Scalar>::from_f64(2.0);
				ratio(zy - two * t.y_dot_py * ratio(dg, dy), dy).max(t.hager_zhang_bound)
			}
			ConjugateGradientMethod::LiuStorey => ratio(
				manifold.inner_product(point, t.z, t.y, man_ws),
				-manifold.inner_product(point, t.g_prev, t.d_prev, man_ws),
			)
			.max(T::zero()),
		};
		let beta = self.config.min_beta.map_or(beta, |m| beta.max(m));
		self.config.max_beta.map_or(beta, |m| beta.min(m))
	}
}

/// The quantities of the β formulas at the current point, all in T_x ℳ.
struct BetaTerms<'a, V, T> {
	/// z = P⁻¹g, or g without preconditioner.
	z: &'a V,
	/// The gradient g.
	g: &'a V,
	/// y = g − τ(g_prev).
	y: &'a V,
	/// The transported previous direction τ(d_prev).
	d_prev: &'a V,
	/// The transported previous gradient τ(g_prev).
	g_prev: &'a V,
	/// ⟨g, z⟩.
	g_dot_z: T,
	/// ⟨g_prev, z_prev⟩, computed at the previous point.
	prev_g_dot_z: T,
	/// ⟨y, P⁻¹y⟩, read by Hager–Zhang only.
	y_dot_py: T,
	/// η_k = −1/(‖d_prev‖ min(η, ‖g_prev‖)), the norms being taken at the
	/// previous point; read by Hager–Zhang only.
	hager_zhang_bound: T,
}

impl<T: Scalar> Solver<T> for ConjugateGradient<T> {
	fn name(&self) -> &str {
		match self.config.method {
			ConjugateGradientMethod::FletcherReeves => "Riemannian CG-FR",
			ConjugateGradientMethod::PolakRibiere => {
				if self.config.use_pr_plus {
					"Riemannian CG-PR+"
				} else {
					"Riemannian CG-PR"
				}
			}
			ConjugateGradientMethod::HestenesStiefel => "Riemannian CG-HS",
			ConjugateGradientMethod::DaiYuan => "Riemannian CG-DY",
			ConjugateGradientMethod::HagerZhang => "Riemannian CG-HZ",
			ConjugateGradientMethod::LiuStorey => "Riemannian CG-LS",
		}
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
		let line_search = &self.config.line_search;
		let powell_restarts = Float::is_finite(self.config.orth_value);
		let restart_period = self
			.config
			.restart_period
			.unwrap_or_else(|| manifold.dimension());

		// ── Allocation ──────────────────────────────────────────────────
		let mut point = initial_point.clone();
		let mut previous_point = manifold.allocate_point();
		let mut trial = manifold.allocate_point();
		let mut gradient = manifold.allocate_tangent();
		let mut prev_gradient = manifold.allocate_tangent();
		let mut trial_gradient = manifold.allocate_tangent();
		let mut direction = manifold.allocate_tangent();
		let mut prev_direction = manifold.allocate_tangent();
		let mut step = manifold.allocate_tangent();
		let mut scratch = manifold.allocate_tangent();
		let mut transported = manifold.allocate_tangent();
		// P⁻¹g; only read when a preconditioner is active.
		let mut z = manifold.allocate_tangent();
		// P⁻¹y; only read by preconditioned Hager–Zhang.
		let mut py = manifold.allocate_tangent();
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
		let mut search_state = HagerZhangState::new(cost);
		let mut prev_g_dot_z = T::zero();
		// ‖d‖ and ‖g‖ at the previous point, for the Hager–Zhang bound.
		let (mut prev_direction_norm, mut prev_grad_norm) = (T::zero(), T::zero());
		let mut since_restart = 0;

		while termination.is_none() {
			// ── Preconditioned gradient z = P⁻¹g ────────────────────────
			let g_dot_z = if use_pre {
				preconditioner.apply(
					manifold,
					&point,
					&gradient,
					&mut z,
					&mut pre_ws,
					&mut man_ws,
				);
				manifold.inner_product(&point, &gradient, &z, &mut man_ws)
			} else {
				grad_norm * grad_norm
			};
			let z_ref = if use_pre { &z } else { &gradient };

			// ── Direction d = −z + β τ(d_prev) ──────────────────────────
			let mut restart = status.iteration == 0 || since_restart >= restart_period;
			if status.iteration > 0 {
				manifold.vector_transport(
					&previous_point,
					&point,
					&prev_gradient,
					&mut scratch,
					&mut man_ws,
				);
				std::mem::swap(&mut prev_gradient, &mut scratch);
				manifold.vector_transport(
					&previous_point,
					&point,
					&prev_direction,
					&mut scratch,
					&mut man_ws,
				);
				std::mem::swap(&mut prev_direction, &mut scratch);
				// Powell's restart test |⟨g, τ(g_prev)⟩| / ‖g‖² > ν.
				if powell_restarts {
					let overlap =
						manifold.inner_product(&point, &gradient, &prev_gradient, &mut man_ws);
					restart |=
						Float::abs(overlap) / (grad_norm * grad_norm) > self.config.orth_value;
				}
			}
			manifold.copy_tangent(&mut direction, z_ref);
			manifold.scale_tangent(-T::one(), &mut direction);
			if !restart {
				// scratch = y = g − τ(g_prev)
				manifold.copy_tangent(&mut scratch, &gradient);
				manifold.axpy_tangent(-T::one(), &prev_gradient, &mut scratch);
				let y_dot_py = match (self.config.method, use_pre) {
					(ConjugateGradientMethod::HagerZhang, true) => {
						preconditioner.apply(
							manifold,
							&point,
							&scratch,
							&mut py,
							&mut pre_ws,
							&mut man_ws,
						);
						manifold.inner_product(&point, &scratch, &py, &mut man_ws)
					}
					(ConjugateGradientMethod::HagerZhang, false) => {
						manifold.inner_product(&point, &scratch, &scratch, &mut man_ws)
					}
					_ => T::zero(),
				};
				let terms = BetaTerms {
					z: z_ref,
					g: &gradient,
					y: &scratch,
					d_prev: &prev_direction,
					g_prev: &prev_gradient,
					g_dot_z,
					prev_g_dot_z,
					y_dot_py,
					hager_zhang_bound: -(prev_direction_norm
						* self.config.hager_zhang_eta.min(prev_grad_norm))
					.recip(),
				};
				let beta = self.beta(manifold, &point, &terms, &mut man_ws);
				manifold.axpy_tangent(beta, &prev_direction, &mut direction);
			}
			let mut slope = manifold.inner_product(&point, &gradient, &direction, &mut man_ws);
			if slope >= T::zero() {
				// Not a descent direction: restart along −z.
				manifold.copy_tangent(&mut direction, z_ref);
				manifold.scale_tangent(-T::one(), &mut direction);
				slope = -g_dot_z;
				restart = true;
			}
			since_restart = if restart { 0 } else { since_restart + 1 };

			// ── Line search ─────────────────────────────────────────────
			let mut probe = Probe {
				manifold,
				problem,
				point: &point,
				direction: &direction,
				step: &mut step,
				trial: &mut trial,
				gradient: &mut trial_gradient,
				transported: &mut transported,
				prob_ws: &mut prob_ws,
				man_ws: &mut man_ws,
				function_evaluations: 0,
				gradient_evaluations: 0,
			};
			let accepted = line_search.search(&mut search_state, &mut probe, cost, slope);
			status.function_evaluations += probe.function_evaluations;
			gradient_evaluations += probe.gradient_evaluations;
			let Some(accepted) = accepted else {
				termination = Some(TerminationReason::LineSearchFailed);
				break;
			};
			let step_norm = manifold.norm(&point, &step, &mut man_ws);

			// ── Move to the accepted point, whose gradient is known ─────
			prev_direction_norm = step_norm / accepted.alpha;
			prev_grad_norm = grad_norm;
			std::mem::swap(&mut previous_point, &mut point);
			std::mem::swap(&mut point, &mut trial);
			std::mem::swap(&mut prev_gradient, &mut gradient);
			std::mem::swap(&mut gradient, &mut trial_gradient);
			std::mem::swap(&mut prev_direction, &mut direction);
			prev_g_dot_z = g_dot_z;
			grad_norm = manifold.norm(&point, &gradient, &mut man_ws);
			if use_pre {
				preconditioner.update(
					manifold,
					&previous_point,
					&point,
					&step,
					&prev_gradient,
					&gradient,
					&mut pre_ws,
					&mut man_ws,
				);
			}
			status.previous_cost = Some(cost);
			cost = accepted.value;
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
