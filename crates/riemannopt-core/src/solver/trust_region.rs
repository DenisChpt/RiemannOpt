//! Riemannian trust-region method (Absil, Baker & Gallivan, "Trust-region
//! methods on Riemannian manifolds", FoCM 2007), with the truncated CG
//! subproblem solver of Steihaug and Toint.
//!
//! Each iteration approximately minimises the model
//!
//! ```text
//! m(η) = f(x) + ⟨grad f(x), η⟩ + ½⟨η, Hess f(x)[η]⟩   s.t.  ‖η‖_P ≤ Δ
//! ```
//!
//! and accepts R_x(η) according to the ratio ρ of actual to predicted
//! decrease. ‖·‖_P is the norm induced by the inverse of the preconditioner
//! (the metric norm without one); it is the norm in which the truncated CG
//! iterates grow monotonically (Steihaug, SIAM J. Numer. Anal. 1983,
//! Thm. 2.1), and is updated by scalar recurrences that need no extra
//! preconditioner application (as in Manopt's `tCG`).
//!
//! # Warm start
//!
//! A rejected step leaves the base point, hence the Krylov sequence of the
//! subproblem, unchanged, and that sequence does not depend on Δ until it
//! hits the boundary. The CG states are therefore cached, and after a
//! rejection the next solve resumes from the last state still inside the
//! smaller region, saving the Hessian-vector products already done.

use num_traits::Float;
use std::fmt::Debug;
use std::time::Instant;

use crate::{
	manifold::Manifold,
	preconditioner::Preconditioner,
	problem::Problem,
	solver::{IterationStatus, Solver, SolverResult, StoppingCriterion, TerminationReason},
	types::Scalar,
};

/// Configuration of [`TrustRegion`].
#[derive(Debug, Clone)]
pub struct TrustRegionConfig<T: Scalar> {
	/// Initial radius Δ₀; defaults to Δ̄/8.
	pub initial_radius: Option<T>,
	/// Maximum radius Δ̄; defaults to √(dim ℳ), Manopt's typical distance.
	pub max_radius: Option<T>,
	/// The solver stops with [`TerminationReason::TrustRegionCollapsed`] when
	/// Δ falls below this value.
	pub min_radius: T,
	/// Steps are accepted when ρ > this value.
	pub acceptance_ratio: T,
	/// Δ is enlarged when ρ exceeds this value and the step hit the boundary.
	pub increase_threshold: T,
	/// Δ is reduced when ρ falls below this value.
	pub decrease_threshold: T,
	/// Enlargement factor.
	pub increase_factor: T,
	/// Reduction factor.
	pub decrease_factor: T,
	/// Inner iteration cap; defaults to dim ℳ.
	pub max_cg_iterations: Option<usize>,
	/// κ of the inner stopping rule ‖r‖ ≤ ‖r₀‖ min(‖r₀‖^θ, κ).
	pub kappa: T,
	/// θ of the inner stopping rule.
	pub theta: T,
	/// Number of inner states kept for warm starts; defaults to all of
	/// them, 0 disables warm starts.
	pub max_tcg_snapshots: Option<usize>,
}

impl<T: Scalar> Default for TrustRegionConfig<T> {
	/// Manopt's defaults: ρ′ = 0.1, Δ ← Δ/4 if ρ < ¼, Δ ← 2Δ if ρ > ¾ on
	/// the boundary, κ = 0.1, θ = 1.
	fn default() -> Self {
		Self {
			initial_radius: None,
			max_radius: None,
			min_radius: <T as Scalar>::from_f64(1e-12),
			acceptance_ratio: <T as Scalar>::from_f64(0.1),
			increase_threshold: <T as Scalar>::from_f64(0.75),
			decrease_threshold: <T as Scalar>::from_f64(0.25),
			increase_factor: <T as Scalar>::from_f64(2.0),
			decrease_factor: <T as Scalar>::from_f64(0.25),
			max_cg_iterations: None,
			kappa: <T as Scalar>::from_f64(0.1),
			theta: T::one(),
			max_tcg_snapshots: None,
		}
	}
}

impl<T: Scalar> TrustRegionConfig<T> {
	/// The default configuration.
	pub fn new() -> Self {
		Self::default()
	}

	/// Sets Δ₀.
	#[must_use]
	pub const fn with_initial_radius(mut self, radius: T) -> Self {
		self.initial_radius = Some(radius);
		self
	}

	/// Sets Δ̄.
	#[must_use]
	pub const fn with_max_radius(mut self, radius: T) -> Self {
		self.max_radius = Some(radius);
		self
	}

	/// Sets the minimum radius.
	#[must_use]
	pub const fn with_min_radius(mut self, radius: T) -> Self {
		self.min_radius = radius;
		self
	}

	/// Sets the acceptance threshold ρ′.
	#[must_use]
	pub const fn with_acceptance_ratio(mut self, ratio: T) -> Self {
		self.acceptance_ratio = ratio;
		self
	}

	/// Caps the inner iterations.
	#[must_use]
	pub const fn with_max_cg_iterations(mut self, max_iter: usize) -> Self {
		self.max_cg_iterations = Some(max_iter);
		self
	}

	/// Caps the cached inner states.
	#[must_use]
	pub const fn with_max_tcg_snapshots(mut self, max_snap: usize) -> Self {
		self.max_tcg_snapshots = Some(max_snap);
		self
	}
}

/// State of the truncated CG at the start of an inner iteration.
struct TcgState<TV, T> {
	/// Iterate η.
	eta: TV,
	/// Hess f(x)\[η\].
	h_eta: TV,
	/// Residual r = grad f + Hess f\[η\].
	r: TV,
	/// Search direction δ.
	delta: TV,
	/// ⟨z, r⟩ with z = P⁻¹r.
	z_r: T,
	/// ‖η‖²_P, ⟨η, δ⟩_P and ‖δ‖²_P.
	e_pe: T,
	e_pd: T,
	d_pd: T,
}

/// Cache of inner states for warm starts after rejected steps.
struct TcgCache<TV, T> {
	states: Vec<TcgState<TV, T>>,
	/// Number of valid states, all computed at the current base point.
	len: usize,
}

/// Why the truncated CG stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TcgExit {
	/// Negative curvature or the region boundary: the step lies on it.
	Boundary,
	/// The residual met the inner tolerance (or the iteration cap).
	Interior,
}

/// Riemannian trust-region solver.
#[derive(Debug, Clone)]
pub struct TrustRegion<T: Scalar> {
	config: TrustRegionConfig<T>,
}

impl<T: Scalar> TrustRegion<T> {
	/// Creates the solver.
	pub const fn new(config: TrustRegionConfig<T>) -> Self {
		Self { config }
	}

	/// Creates the solver with [`TrustRegionConfig::default`].
	pub fn with_default_config() -> Self {
		Self::new(TrustRegionConfig::default())
	}
}

/// Buffers of the truncated CG.
struct TcgBuffers<TV> {
	eta: TV,
	h_eta: TV,
	r: TV,
	z: TV,
	delta: TV,
	h_delta: TV,
}

impl<T: Scalar> TrustRegion<T> {
	/// Truncated CG on the trust-region subproblem, in the P-norm, resuming
	/// from `cache.states[resume]` when given. Leaves η and Hess f\[η\] in
	/// `buf.eta` and `buf.h_eta`.
	#[expect(
		clippy::too_many_arguments,
		reason = "buffers are passed in, so that the hot path does not allocate"
	)]
	fn truncated_cg<M, P, Pre>(
		&self,
		problem: &P,
		manifold: &M,
		point: &M::Point,
		gradient: &M::TangentVector,
		grad_norm: T,
		radius: T,
		max_iter: usize,
		buf: &mut TcgBuffers<M::TangentVector>,
		cache: &mut TcgCache<M::TangentVector, T>,
		resume: Option<usize>,
		use_pre: bool,
		preconditioner: &Pre,
		pre_ws: &mut Pre::Workspace,
		prob_ws: &mut P::Workspace,
		man_ws: &mut M::Workspace,
	) -> TcgExit
	where
		M: Manifold<T>,
		P: Problem<T, M>,
		Pre: Preconditioner<T, M>,
	{
		let radius_sq = radius * radius;
		let target =
			grad_norm * Float::min(Float::powf(grad_norm, self.config.theta), self.config.kappa);
		let half = <T as Scalar>::from_f64(0.5);

		let (start, mut z_r, mut e_pe, mut e_pd, mut d_pd) = if let Some(k) = resume {
			let s = &cache.states[k];
			manifold.copy_tangent(&mut buf.eta, &s.eta);
			manifold.copy_tangent(&mut buf.h_eta, &s.h_eta);
			manifold.copy_tangent(&mut buf.r, &s.r);
			manifold.copy_tangent(&mut buf.delta, &s.delta);
			cache.len = k;
			(k, s.z_r, s.e_pe, s.e_pd, s.d_pd)
		} else {
			// η = 0, r = grad f, δ = −P⁻¹r.
			manifold.scale_tangent(T::zero(), &mut buf.eta);
			manifold.scale_tangent(T::zero(), &mut buf.h_eta);
			manifold.copy_tangent(&mut buf.r, gradient);
			let z_r = if use_pre {
				preconditioner.apply(manifold, point, &buf.r, &mut buf.z, pre_ws, man_ws);
				manifold.copy_tangent(&mut buf.delta, &buf.z);
				manifold.inner_product(point, &buf.r, &buf.z, man_ws)
			} else {
				manifold.copy_tangent(&mut buf.delta, &buf.r);
				grad_norm * grad_norm
			};
			manifold.scale_tangent(-T::one(), &mut buf.delta);
			cache.len = 0;
			(0, z_r, T::zero(), T::zero(), z_r)
		};
		// m(η) − f(x) = ⟨g, η⟩ + ½⟨η, Hη⟩
		let mut model = manifold.inner_product(point, gradient, &buf.eta, man_ws)
			+ half * manifold.inner_product(point, &buf.eta, &buf.h_eta, man_ws);

		for j in start..max_iter {
			if j < cache.states.len() {
				let s = &mut cache.states[j];
				manifold.copy_tangent(&mut s.eta, &buf.eta);
				manifold.copy_tangent(&mut s.h_eta, &buf.h_eta);
				manifold.copy_tangent(&mut s.r, &buf.r);
				manifold.copy_tangent(&mut s.delta, &buf.delta);
				(s.z_r, s.e_pe, s.e_pd, s.d_pd) = (z_r, e_pe, e_pd, d_pd);
				cache.len = j + 1;
			}

			problem.riemannian_hessian_vector_product(
				manifold,
				point,
				&buf.delta,
				&mut buf.h_delta,
				prob_ws,
				man_ws,
			);
			let d_hd = manifold.inner_product(point, &buf.delta, &buf.h_delta, man_ws);
			let alpha = z_r / d_hd;
			let e_pe_new = e_pe + (alpha + alpha) * e_pd + alpha * alpha * d_pd;

			if d_hd <= T::zero() || e_pe_new >= radius_sq {
				// Step to the boundary: τ ≥ 0 with ‖η + τδ‖²_P = Δ².
				let tau = (-e_pd + Float::sqrt(e_pd * e_pd + d_pd * (radius_sq - e_pe))) / d_pd;
				manifold.axpy_tangent(tau, &buf.delta, &mut buf.eta);
				manifold.axpy_tangent(tau, &buf.h_delta, &mut buf.h_eta);
				return TcgExit::Boundary;
			}

			manifold.axpy_tangent(alpha, &buf.delta, &mut buf.eta);
			manifold.axpy_tangent(alpha, &buf.h_delta, &mut buf.h_eta);
			let new_model = manifold.inner_product(point, gradient, &buf.eta, man_ws)
				+ half * manifold.inner_product(point, &buf.eta, &buf.h_eta, man_ws);
			if new_model >= model {
				// Rounding made the model increase: keep the previous iterate.
				manifold.axpy_tangent(-alpha, &buf.delta, &mut buf.eta);
				manifold.axpy_tangent(-alpha, &buf.h_delta, &mut buf.h_eta);
				return TcgExit::Interior;
			}
			model = new_model;
			e_pe = e_pe_new;

			manifold.axpy_tangent(alpha, &buf.h_delta, &mut buf.r);
			let r_norm = manifold.norm(point, &buf.r, man_ws);
			if r_norm <= target {
				return TcgExit::Interior;
			}
			let z_r_new = if use_pre {
				preconditioner.apply(manifold, point, &buf.r, &mut buf.z, pre_ws, man_ws);
				manifold.inner_product(point, &buf.r, &buf.z, man_ws)
			} else {
				r_norm * r_norm
			};
			let beta = z_r_new / z_r;
			z_r = z_r_new;
			// δ ← −z + βδ and the P-norm recurrences.
			manifold.scale_tangent(beta, &mut buf.delta);
			manifold.axpy_tangent(
				-T::one(),
				if use_pre { &buf.z } else { &buf.r },
				&mut buf.delta,
			);
			e_pd = beta * (e_pd + alpha * d_pd);
			d_pd = z_r + beta * beta * d_pd;
		}
		TcgExit::Interior
	}
}

impl<T: Scalar> Solver<T> for TrustRegion<T> {
	fn name(&self) -> &'static str {
		"Riemannian Trust Region"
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
		let config = &self.config;
		let dim = manifold.dimension();
		let max_radius = config
			.max_radius
			.unwrap_or_else(|| Float::sqrt(<T as crate::linalg::RealScalar>::from_usize(dim)));
		let mut radius = config
			.initial_radius
			.unwrap_or_else(|| max_radius / <T as Scalar>::from_f64(8.0))
			.min(max_radius);
		let max_cg = config.max_cg_iterations.unwrap_or(dim).max(1);
		let snapshots = config.max_tcg_snapshots.unwrap_or(max_cg).min(max_cg);

		// ── Allocation ──────────────────────────────────────────────────
		let mut point = initial_point.clone();
		let mut trial = manifold.allocate_point();
		let mut gradient = manifold.allocate_tangent();
		let mut previous_gradient = manifold.allocate_tangent();
		let mut buf = TcgBuffers {
			eta: manifold.allocate_tangent(),
			h_eta: manifold.allocate_tangent(),
			r: manifold.allocate_tangent(),
			z: manifold.allocate_tangent(),
			delta: manifold.allocate_tangent(),
			h_delta: manifold.allocate_tangent(),
		};
		let mut cache = TcgCache {
			states: (0..snapshots)
				.map(|_| TcgState {
					eta: manifold.allocate_tangent(),
					h_eta: manifold.allocate_tangent(),
					r: manifold.allocate_tangent(),
					delta: manifold.allocate_tangent(),
					z_r: T::zero(),
					e_pe: T::zero(),
					e_pd: T::zero(),
					d_pd: T::zero(),
				})
				.collect(),
			len: 0,
		};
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
		let half = <T as Scalar>::from_f64(0.5);

		while termination.is_none() {
			if radius < config.min_radius {
				termination = Some(TerminationReason::TrustRegionCollapsed);
				break;
			}

			// ── Subproblem, warm-started after a rejection ──────────────
			let resume = cache.states[..cache.len]
				.iter()
				.rposition(|s| s.e_pe < radius * radius);
			let exit = self.truncated_cg(
				problem,
				manifold,
				&point,
				&gradient,
				grad_norm,
				radius,
				max_cg,
				&mut buf,
				&mut cache,
				resume,
				use_pre,
				preconditioner,
				&mut pre_ws,
				&mut prob_ws,
				&mut man_ws,
			);

			// ── Ratio of actual to predicted decrease ───────────────────
			let predicted = -(manifold.inner_product(&point, &gradient, &buf.eta, &mut man_ws)
				+ half * manifold.inner_product(&point, &buf.eta, &buf.h_eta, &mut man_ws));
			manifold.retract(&point, &buf.eta, &mut trial, &mut man_ws);
			let trial_cost = problem.cost(&trial, &mut prob_ws, &mut man_ws);
			status.function_evaluations += 1;
			// Both sides are regularised as in Manopt so that ρ → 1 when the
			// decreases fall below the rounding error of f.
			let regularisation =
				T::one().max(Float::abs(cost)) * T::epsilon() * <T as Scalar>::from_f64(1e3);
			let rho = (cost - trial_cost + regularisation) / (predicted + regularisation);
			let accepted = predicted >= T::zero() && rho > config.acceptance_ratio;

			if rho < config.decrease_threshold || predicted < T::zero() {
				radius *= config.decrease_factor;
			} else if rho > config.increase_threshold && exit == TcgExit::Boundary {
				radius = (radius * config.increase_factor).min(max_radius);
			}

			let step_norm = if accepted {
				let step_norm = manifold.norm(&point, &buf.eta, &mut man_ws);
				std::mem::swap(&mut point, &mut trial);
				std::mem::swap(&mut previous_gradient, &mut gradient);
				problem.riemannian_gradient(
					manifold,
					&point,
					&mut gradient,
					&mut prob_ws,
					&mut man_ws,
				);
				gradient_evaluations += 1;
				grad_norm = manifold.norm(&point, &gradient, &mut man_ws);
				if use_pre {
					// `trial` now holds the previous iterate.
					preconditioner.update(
						manifold,
						&trial,
						&point,
						&buf.eta,
						&previous_gradient,
						&gradient,
						&mut pre_ws,
						&mut man_ws,
					);
				}
				// The base point moved: the cached Krylov states are stale.
				cache.len = 0;
				status.previous_cost = Some(cost);
				cost = trial_cost;
				Some(step_norm)
			} else {
				status.step_norm
			};

			status.iteration += 1;
			status.cost = cost;
			status.gradient_norm = grad_norm;
			status.step_norm = step_norm;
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
