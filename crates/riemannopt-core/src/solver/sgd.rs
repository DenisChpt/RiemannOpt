//! # Riemannian Stochastic Gradient Descent (SGD)
//!
//! This module implements the Stochastic Gradient Descent optimizer adapted for
//! Riemannian manifolds. SGD is the most fundamental optimization algorithm,
//! here extended to handle the non-Euclidean geometry of manifolds through
//! retraction operations and proper handling of the Riemannian metric.
//!
//! ## Mathematical Foundation
//!
//! Given a smooth cost function f: ℳ → ℝ on a Riemannian manifold (ℳ, g),
//! Riemannian SGD iteratively minimizes f by following steepest descent directions
//! adapted to the manifold geometry.
//!
//! ### Basic Algorithm
//! For k = 0, 1, 2, ...:
//! ```text
//! 1. Compute Riemannian gradient: ξ_k = grad f(x_k)
//! 2. Choose step size: α_k > 0
//! 3. Update: x_{k+1} = R_{x_k}(-α_k ξ_k)
//! ```
//! where R_{x_k} is a retraction at x_k.
//!
//! ### Momentum Variants
//!
//! #### Classical Momentum
//! ```text
//! v_0 = 0
//! v_{k+1} = β Γ(v_k) + grad f(x_{k+1})
//! x_{k+1} = R_{x_k}(-α_k v_{k+1})
//! ```
//! where β ∈ [0,1) is the momentum coefficient, and Γ is the parallel transport.

use std::fmt::Debug;
use std::time::Instant;

use crate::{
	manifold::Manifold,
	preconditioner::Preconditioner,
	problem::Problem,
	solver::{IterationStatus, Solver, SolverResult, StoppingCriterion, TerminationReason},
	types::Scalar,
};

// ════════════════════════════════════════════════════════════════════════════
//  Configuration
// ════════════════════════════════════════════════════════════════════════════

/// Step size schedules for SGD.
#[derive(Debug, Clone)]
pub enum StepSizeSchedule<T: Scalar> {
	/// Constant step size α_k = α
	Constant(T),
	/// Exponential decay α_k = α₀ r^k.
	ExponentialDecay {
		/// The initial step α₀.
		initial: T,
		/// The ratio r ∈ (0, 1).
		decay_rate: T,
	},
	/// Polynomial decay α_k = α₀ / (1 + r k)^p; p = 1 gives the 1/k of
	/// stochastic approximation, p = ½ the 1/√k of online learning.
	PolynomialDecay {
		/// The initial step α₀.
		initial: T,
		/// The rate r > 0.
		decay_rate: T,
		/// The power p > 0.
		power: T,
	},
}

impl<T: Scalar> StepSizeSchedule<T> {
	/// α_k at iteration k.
	#[inline]
	pub fn get_step_size(&self, iteration: usize) -> T {
		let k = <T as crate::linalg::RealScalar>::from_usize(iteration);
		match *self {
			Self::Constant(c) => c,
			Self::ExponentialDecay {
				initial,
				decay_rate,
			} => initial * decay_rate.powf(k),
			Self::PolynomialDecay {
				initial,
				decay_rate,
				power,
			} => initial / (T::one() + decay_rate * k).powf(power),
		}
	}
}

/// Momentum method for Riemannian SGD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MomentumMethod<T: Scalar> {
	/// No momentum - pure gradient descent.
	None,
	/// Classical momentum (Heavy Ball method).
	Classical {
		/// Momentum coefficient β ∈ [0,1). Higher values give more momentum.
		coefficient: T,
	},
	/// Nesterov Accelerated Gradient (NAG).
	Nesterov {
		/// Momentum coefficient β ∈ [0,1). Should be close to 1 for best acceleration.
		coefficient: T,
	},
}

/// Configuration for the Riemannian SGD optimizer.
#[derive(Debug, Clone)]
pub struct SGDConfig<T: Scalar> {
	/// Step size schedule controlling how α_k evolves over iterations.
	pub step_size: StepSizeSchedule<T>,
	/// Momentum method for acceleration.
	pub momentum: MomentumMethod<T>,
	/// Gradient clipping threshold to prevent exploding gradients.
	pub gradient_clip: Option<T>,
}

impl<T: Scalar> Default for SGDConfig<T> {
	fn default() -> Self {
		Self {
			step_size: StepSizeSchedule::Constant(<T as Scalar>::from_f64(0.01)),
			momentum: MomentumMethod::None,
			gradient_clip: None,
		}
	}
}

impl<T: Scalar> SGDConfig<T> {
	/// The default configuration: constant step 0.01, no momentum.
	pub fn new() -> Self {
		Self::default()
	}

	/// Sets the step size schedule.
	#[must_use]
	pub const fn with_step_size(mut self, schedule: StepSizeSchedule<T>) -> Self {
		self.step_size = schedule;
		self
	}

	/// Uses the constant step `step_size`.
	#[must_use]
	pub const fn with_constant_step_size(mut self, step_size: T) -> Self {
		self.step_size = StepSizeSchedule::Constant(step_size);
		self
	}

	/// Sets the momentum method.
	#[must_use]
	pub const fn with_momentum(mut self, momentum: MomentumMethod<T>) -> Self {
		self.momentum = momentum;
		self
	}

	/// Rescales the search direction to norm `threshold` when longer.
	#[must_use]
	pub const fn with_gradient_clip(mut self, threshold: T) -> Self {
		self.gradient_clip = Some(threshold);
		self
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Solver Implementation
// ════════════════════════════════════════════════════════════════════════════

/// Riemannian Stochastic Gradient Descent optimizer.
#[derive(Debug, Clone)]
pub struct SGD<T: Scalar> {
	config: SGDConfig<T>,
}

impl<T: Scalar> SGD<T> {
	/// Creates the solver.
	pub const fn new(config: SGDConfig<T>) -> Self {
		Self { config }
	}

	/// Creates the solver with [`SGDConfig::default`].
	pub fn with_default_config() -> Self {
		Self::new(SGDConfig::default())
	}
}

impl<T: Scalar> Solver<T> for SGD<T> {
	fn name(&self) -> &str {
		match self.config.momentum {
			MomentumMethod::None => "Riemannian SGD",
			MomentumMethod::Classical { .. } => "Riemannian SGD with Momentum",
			MomentumMethod::Nesterov { .. } => "Riemannian SGD with Nesterov Momentum",
		}
	}

	/// Iterates x_{k+1} = R_{x_k}(−α_k d_k) with d_k = P⁻¹g_k, or with the
	/// momentum combinations of [`MomentumMethod`]; the momentum is moved
	/// between tangent spaces by the vector transport.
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

		// ── Allocation ──────────────────────────────────────────────────
		let mut point = initial_point.clone();
		let mut previous_point = manifold.allocate_point();
		let mut gradient = manifold.allocate_tangent();
		let mut previous_gradient = manifold.allocate_tangent();
		let mut search = manifold.allocate_tangent();
		let mut momentum = manifold.allocate_tangent();
		let mut direction = manifold.allocate_tangent();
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
		let mut termination = stopping_criterion.check(&status);
		manifold.scale_tangent(T::zero(), &mut momentum);

		while termination.is_none() {
			// ── Search direction P⁻¹g, clipped ──────────────────────────
			if use_pre {
				preconditioner.apply(
					manifold,
					&point,
					&gradient,
					&mut search,
					&mut pre_ws,
					&mut man_ws,
				);
			} else {
				manifold.copy_tangent(&mut search, &gradient);
			}
			if let Some(threshold) = self.config.gradient_clip {
				let norm = manifold.norm(&point, &search, &mut man_ws);
				if norm > threshold {
					manifold.scale_tangent(threshold / norm, &mut search);
				}
			}

			// ── Momentum: v_k = β τ(v_{k−1}) + d_k ──────────────────────
			match self.config.momentum {
				MomentumMethod::None => manifold.copy_tangent(&mut direction, &search),
				MomentumMethod::Classical { coefficient }
				| MomentumMethod::Nesterov { coefficient } => {
					if status.iteration > 0 {
						manifold.vector_transport(
							&previous_point,
							&point,
							&momentum,
							&mut direction,
							&mut man_ws,
						);
						std::mem::swap(&mut momentum, &mut direction);
					}
					manifold.scale_tangent(coefficient, &mut momentum);
					manifold.add_tangents(&mut momentum, &search);
					manifold.copy_tangent(&mut direction, &momentum);
					if let MomentumMethod::Nesterov { .. } = self.config.momentum {
						// Look-ahead d_k + β v_k.
						manifold.scale_tangent(coefficient, &mut direction);
						manifold.add_tangents(&mut direction, &search);
					}
				}
			}

			// ── Step ────────────────────────────────────────────────────
			let step_size = self.config.step_size.get_step_size(status.iteration);
			manifold.scale_tangent(-step_size, &mut direction);
			let step_norm = manifold.norm(&point, &direction, &mut man_ws);
			std::mem::swap(&mut previous_point, &mut point);
			manifold.retract(&previous_point, &direction, &mut point, &mut man_ws);
			std::mem::swap(&mut previous_gradient, &mut gradient);
			status.previous_cost = Some(cost);
			cost = problem.cost_and_gradient(
				manifold,
				&point,
				&mut gradient,
				&mut prob_ws,
				&mut man_ws,
			);
			grad_norm = manifold.norm(&point, &gradient, &mut man_ws);
			if use_pre {
				preconditioner.update(
					manifold,
					&previous_point,
					&point,
					&direction,
					&previous_gradient,
					&gradient,
					&mut pre_ws,
					&mut man_ws,
				);
			}

			status.iteration += 1;
			status.function_evaluations += 1;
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
		.with_gradient_evaluations(status.function_evaluations)
		.with_gradient_norm(grad_norm)
	}
}
