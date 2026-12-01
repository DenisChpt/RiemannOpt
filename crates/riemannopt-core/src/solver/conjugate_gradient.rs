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
//!
//! and the direction becomes d = −z + β·τ(d_prev) instead of d = −g + β·τ(d_prev).
//!
//! Passing [`IdentityPreconditioner`] recovers the original algorithm with
//! zero overhead.
//!
//! [`IdentityPreconditioner`]: crate::preconditioner::IdentityPreconditioner
//!
//! # Line search
//!
//! Armijo backtracking with the adaptive initial step of Manopt's
//! `linesearch_adaptive` (also Pymanopt's `AdaptiveLineSearcher`):
//! - the first trial step has length `initial_step_size` (α₀ = s/‖d‖);
//! - afterwards it starts from the previous accepted α, doubled unless that
//!   search needed exactly one backtrack;
//! - the sufficient decrease constant defaults to 0.5, as in Manopt.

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

/// Conjugate gradient method variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConjugateGradientMethod {
	FletcherReeves,
	PolakRibiere,
	HestenesStiefel,
	DaiYuan,
	HagerZhang,
	LiuStorey,
}

/// Configuration for the Conjugate Gradient solver.
#[derive(Debug, Clone)]
pub struct CGConfig<T: Scalar> {
	pub method: ConjugateGradientMethod,
	pub restart_period: usize,
	pub use_pr_plus: bool,
	pub min_beta: Option<T>,
	pub max_beta: Option<T>,

	// ── Line search parameters ───────────────────────────────────────
	/// Sufficient decrease parameter (Armijo c₁).
	///
	/// Default: 0.5 (matches Pymanopt's AdaptiveLineSearcher).
	pub sufficient_decrease: T,
	/// Step size contraction factor (ρ).
	pub contraction_factor: T,
	/// Maximum number of line search evaluations per iteration.
	pub ls_max_iterations: usize,
	/// Initial step size for the first iteration (before adaptation).
	pub initial_step_size: T,
	/// Powell orthogonality threshold for adaptive restart.
	///
	/// When `|⟨g_k, τ(g_{k-1})⟩| / ‖g_k‖²` exceeds this value, CG restarts
	/// to steepest descent. Set to `T::infinity()` to disable (default).
	/// Modified H-S already self-restarts via `max(0, β)`, so Powell restart
	/// is rarely needed.
	pub orth_value: T,
}

impl<T: Scalar> Default for CGConfig<T> {
	fn default() -> Self {
		Self {
			method: ConjugateGradientMethod::HestenesStiefel,
			restart_period: 0,
			use_pr_plus: true,
			min_beta: None,
			max_beta: None,
			sufficient_decrease: <T as Scalar>::from_f64(0.5),
			contraction_factor: <T as Scalar>::from_f64(0.5),
			ls_max_iterations: 10,
			initial_step_size: T::one(),
			orth_value: T::infinity(),
		}
	}
}

impl<T: Scalar> CGConfig<T> {
	pub fn new() -> Self {
		Self::default()
	}

	pub fn fletcher_reeves() -> Self {
		Self::new().with_method(ConjugateGradientMethod::FletcherReeves)
	}
	pub fn polak_ribiere() -> Self {
		Self::new().with_method(ConjugateGradientMethod::PolakRibiere)
	}
	pub fn hestenes_stiefel() -> Self {
		Self::new().with_method(ConjugateGradientMethod::HestenesStiefel)
	}
	pub fn dai_yuan() -> Self {
		Self::new().with_method(ConjugateGradientMethod::DaiYuan)
	}

	pub fn with_method(mut self, method: ConjugateGradientMethod) -> Self {
		self.method = method;
		self
	}
	pub fn with_restart_period(mut self, period: usize) -> Self {
		self.restart_period = period;
		self
	}
	pub fn with_pr_plus(mut self, use_pr_plus: bool) -> Self {
		self.use_pr_plus = use_pr_plus;
		self
	}
	pub fn with_min_beta(mut self, min_beta: T) -> Self {
		self.min_beta = Some(min_beta);
		self
	}
	pub fn with_max_beta(mut self, max_beta: T) -> Self {
		self.max_beta = Some(max_beta);
		self
	}
	pub fn with_sufficient_decrease(mut self, c: T) -> Self {
		self.sufficient_decrease = c;
		self
	}
	pub fn with_contraction_factor(mut self, rho: T) -> Self {
		self.contraction_factor = rho;
		self
	}
	pub fn with_ls_max_iterations(mut self, max: usize) -> Self {
		self.ls_max_iterations = max;
		self
	}
}

/// Riemannian Conjugate Gradient solver.
#[derive(Debug)]
pub struct ConjugateGradient<T: Scalar> {
	config: CGConfig<T>,
}

impl<T: Scalar> ConjugateGradient<T> {
	pub fn new(config: CGConfig<T>) -> Self {
		Self { config }
	}

	pub fn with_default_config() -> Self {
		Self::new(CGConfig::default())
	}
}

impl<T: Scalar> ConjugateGradient<T> {
	/// β of the configured method. `z` is P⁻¹g (the gradient g itself
	/// without preconditioner), `y` = g − τ(g_prev), `d_prev` = τ(d_prev) and
	/// `prev_g_dot_z` = ⟨g_prev, z_prev⟩, all in T_x ℳ.
	#[allow(clippy::too_many_arguments)]
	fn beta<M: Manifold<T>>(
		&self,
		manifold: &M,
		point: &M::Point,
		z: &M::TangentVector,
		y: &M::TangentVector,
		d_prev: &M::TangentVector,
		g_prev: &M::TangentVector,
		g_dot_z: T,
		prev_g_dot_z: T,
		man_ws: &mut M::Workspace,
	) -> T {
		let tiny = T::epsilon();
		let ratio = |num: T, den: T| {
			if Float::abs(den) > tiny {
				num / den
			} else {
				T::zero()
			}
		};
		let beta = match self.config.method {
			ConjugateGradientMethod::FletcherReeves => ratio(g_dot_z, prev_g_dot_z),
			ConjugateGradientMethod::PolakRibiere => {
				let b = ratio(manifold.inner_product(point, z, y, man_ws), prev_g_dot_z);
				if self.config.use_pr_plus {
					b.max(T::zero())
				} else {
					b
				}
			}
			ConjugateGradientMethod::HestenesStiefel => ratio(
				manifold.inner_product(point, z, y, man_ws),
				manifold.inner_product(point, d_prev, y, man_ws),
			)
			.max(T::zero()),
			ConjugateGradientMethod::DaiYuan => {
				ratio(g_dot_z, manifold.inner_product(point, d_prev, y, man_ws))
			}
			ConjugateGradientMethod::HagerZhang => {
				// β = ⟨y − 2d ‖y‖²/⟨d, y⟩, z⟩ / ⟨d, y⟩ (Hager & Zhang, 2005)
				let dy = manifold.inner_product(point, d_prev, y, man_ws);
				if Float::abs(dy) <= tiny {
					T::zero()
				} else {
					let yy = manifold.inner_product(point, y, y, man_ws);
					let zd = manifold.inner_product(point, z, d_prev, man_ws);
					let zy = manifold.inner_product(point, z, y, man_ws);
					(zy - <T as Scalar>::from_f64(2.0) * yy * zd / dy) / dy
				}
			}
			ConjugateGradientMethod::LiuStorey => ratio(
				manifold.inner_product(point, z, y, man_ws),
				-manifold.inner_product(point, g_prev, d_prev, man_ws),
			)
			.max(T::zero()),
		};
		let beta = self.config.min_beta.map_or(beta, |m| beta.max(m));
		self.config.max_beta.map_or(beta, |m| beta.min(m))
	}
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
			sufficient_decrease: self.config.sufficient_decrease,
			contraction: self.config.contraction_factor,
			max_evaluations: self.config.ls_max_iterations,
		};
		let powell_restarts = Float::is_finite(self.config.orth_value);

		// ── Allocation ──────────────────────────────────────────────────
		let mut point = initial_point.clone();
		let mut previous_point = manifold.allocate_point();
		let mut trial = manifold.allocate_point();
		let mut gradient = manifold.allocate_tangent();
		let mut prev_gradient = manifold.allocate_tangent();
		let mut direction = manifold.allocate_tangent();
		let mut prev_direction = manifold.allocate_tangent();
		let mut step = manifold.allocate_tangent();
		let mut scratch = manifold.allocate_tangent();
		// P⁻¹g; only read when a preconditioner is active.
		let mut z = manifold.allocate_tangent();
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
		let mut prev_g_dot_z = T::zero();
		let mut previous_alpha: Option<T> = None;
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
			let mut restart = status.iteration == 0
				|| (self.config.restart_period > 0 && since_restart >= self.config.restart_period);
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
				let beta = self.beta(
					manifold,
					&point,
					z_ref,
					&scratch,
					&prev_direction,
					&prev_gradient,
					g_dot_z,
					prev_g_dot_z,
					&mut man_ws,
				);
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
			let initial = previous_alpha.unwrap_or_else(|| {
				let dir_norm = manifold.norm(&point, &direction, &mut man_ws);
				self.config.initial_step_size / dir_norm
			});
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
				&mut prob_ws,
				&mut man_ws,
			);
			status.function_evaluations += outcome.evaluations;
			if !outcome.accepted {
				termination = Some(TerminationReason::LineSearchFailed);
				break;
			}
			previous_alpha = Some(if outcome.evaluations == 2 {
				outcome.alpha
			} else {
				outcome.alpha + outcome.alpha
			});
			let step_norm = manifold.norm(&point, &step, &mut man_ws);

			// ── Move ────────────────────────────────────────────────────
			std::mem::swap(&mut previous_point, &mut point);
			std::mem::swap(&mut point, &mut trial);
			std::mem::swap(&mut prev_gradient, &mut gradient);
			std::mem::swap(&mut prev_direction, &mut direction);
			prev_g_dot_z = g_dot_z;
			problem.riemannian_gradient(manifold, &point, &mut gradient, &mut prob_ws, &mut man_ws);
			gradient_evaluations += 1;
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
