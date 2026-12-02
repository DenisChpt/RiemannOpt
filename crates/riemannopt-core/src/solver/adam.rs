//! Riemannian Adam (Bécigneul & Ganea, "Riemannian adaptive optimization
//! methods", ICLR 2019).
//!
//! Coordinate-wise second moments have no meaning on a manifold, so the
//! adaptivity is per manifold: the second moment is the scalar running
//! average of ‖g‖², and only the first moment, a tangent vector, is moved
//! between tangent spaces by the vector transport τ:
//!
//! ```text
//! m_k = β₁ τ(m_{k−1}) + (1 − β₁) g_k,          v_k = β₂ v_{k−1} + (1 − β₂) ‖g_k‖²,
//! m̂_k = m_k / (1 − β₁ᵏ),   v̂_k = v_k / (1 − β₂ᵏ),   x_{k+1} = R_{x_k}(−α m̂_k / (√v̂_k + ε)).
//! ```
//!
//! With AMSGrad, v̂_k is replaced by its running maximum. For a product of
//! manifolds the paper keeps one scalar per factor; this solver treats the
//! product as a single manifold.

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

/// Configuration for the Adam optimizer.
#[derive(Debug, Clone)]
pub struct AdamConfig<T: Scalar> {
	/// Learning rate (α)
	pub learning_rate: T,
	/// First moment decay rate (β₁)
	pub beta1: T,
	/// Second moment decay rate (β₂)
	pub beta2: T,
	/// Small constant for numerical stability (ε)
	pub epsilon: T,
	/// Whether to use AMSGrad variant
	pub use_amsgrad: bool,
	/// Whether to apply gradient clipping
	pub gradient_clip: Option<T>,
}

impl<T: Scalar> Default for AdamConfig<T> {
	fn default() -> Self {
		Self {
			learning_rate: <T as Scalar>::from_f64(0.001),
			beta1: <T as Scalar>::from_f64(0.9),
			beta2: <T as Scalar>::from_f64(0.999),
			epsilon: <T as Scalar>::from_f64(1e-8),
			use_amsgrad: false,
			gradient_clip: None,
		}
	}
}

impl<T: Scalar> AdamConfig<T> {
	/// The default configuration of Kingma & Ba: α = 10⁻³, β₁ = 0.9,
	/// β₂ = 0.999, ε = 10⁻⁸.
	pub fn new() -> Self {
		Self::default()
	}

	/// Sets the learning rate α.
	#[must_use]
	pub const fn with_learning_rate(mut self, learning_rate: T) -> Self {
		self.learning_rate = learning_rate;
		self
	}

	/// Sets the decay β₁ ∈ [0, 1) of the first moment.
	#[must_use]
	pub const fn with_beta1(mut self, beta1: T) -> Self {
		self.beta1 = beta1;
		self
	}

	/// Sets the decay β₂ ∈ [0, 1) of the second moment.
	#[must_use]
	pub const fn with_beta2(mut self, beta2: T) -> Self {
		self.beta2 = beta2;
		self
	}

	/// Sets ε > 0.
	#[must_use]
	pub const fn with_epsilon(mut self, epsilon: T) -> Self {
		self.epsilon = epsilon;
		self
	}

	/// Uses AMSGrad's running maximum of the second moment (Reddi et al.,
	/// 2018).
	#[must_use]
	pub const fn with_amsgrad(mut self) -> Self {
		self.use_amsgrad = true;
		self
	}

	/// Rescales the gradient to norm `threshold` when longer.
	#[must_use]
	pub const fn with_gradient_clip(mut self, threshold: T) -> Self {
		self.gradient_clip = Some(threshold);
		self
	}
}

/// Riemannian Adam optimizer.
#[derive(Debug, Clone)]
pub struct Adam<T: Scalar> {
	config: AdamConfig<T>,
}

impl<T: Scalar> Adam<T> {
	/// Creates a new Adam optimizer with the given configuration.
	pub const fn new(config: AdamConfig<T>) -> Self {
		Self { config }
	}

	/// Creates a new Adam optimizer with default configuration.
	pub fn with_default_config() -> Self {
		Self::new(AdamConfig::default())
	}

	/// The configuration.
	pub const fn config(&self) -> &AdamConfig<T> {
		&self.config
	}
}

impl<T: Scalar> Solver<T> for Adam<T> {
	fn name(&self) -> &str {
		if self.config.use_amsgrad {
			"Riemannian AMSGrad"
		} else {
			"Riemannian Adam"
		}
	}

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
		let AdamConfig {
			learning_rate,
			beta1,
			beta2,
			epsilon,
			use_amsgrad,
			gradient_clip,
		} = self.config.clone();

		// ── Allocation ──────────────────────────────────────────────────
		let mut point = initial_point.clone();
		let mut previous_point = manifold.allocate_point();
		let mut gradient = manifold.allocate_tangent();
		let mut first_moment = manifold.allocate_tangent();
		let mut direction = manifold.allocate_tangent();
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
		let mut termination = stopping_criterion.check(&status);
		manifold.scale_tangent(T::zero(), &mut first_moment);
		let mut second_moment = T::zero();
		let mut max_second_moment = T::zero();
		// β₁ᵏ and β₂ᵏ, updated multiplicatively.
		let (mut beta1_pow, mut beta2_pow) = (T::one(), T::one());

		while termination.is_none() {
			if let Some(threshold) = gradient_clip
				&& grad_norm > threshold
			{
				manifold.scale_tangent(threshold / grad_norm, &mut gradient);
				grad_norm = threshold;
			}

			// ── Moments ─────────────────────────────────────────────────
			if status.iteration > 0 {
				manifold.vector_transport(
					&previous_point,
					&point,
					&first_moment,
					&mut direction,
					&mut man_ws,
				);
				std::mem::swap(&mut first_moment, &mut direction);
			}
			manifold.scale_tangent(beta1, &mut first_moment);
			manifold.axpy_tangent(T::one() - beta1, &gradient, &mut first_moment);
			second_moment = beta2 * second_moment + (T::one() - beta2) * grad_norm * grad_norm;
			beta1_pow *= beta1;
			beta2_pow *= beta2;
			let mut v_hat = second_moment / (T::one() - beta2_pow);
			if use_amsgrad {
				max_second_moment = max_second_moment.max(v_hat);
				v_hat = max_second_moment;
			}

			// ── Step −α m̂ / (√v̂ + ε) ────────────────────────────────────
			manifold.copy_tangent(&mut direction, &first_moment);
			manifold.scale_tangent(
				-learning_rate / ((T::one() - beta1_pow) * (Float::sqrt(v_hat) + epsilon)),
				&mut direction,
			);
			let step_norm = manifold.norm(&point, &direction, &mut man_ws);
			std::mem::swap(&mut previous_point, &mut point);
			manifold.retract(&previous_point, &direction, &mut point, &mut man_ws);

			status.previous_cost = Some(cost);
			cost = problem.cost_and_gradient(
				manifold,
				&point,
				&mut gradient,
				&mut prob_ws,
				&mut man_ws,
			);
			grad_norm = manifold.norm(&point, &gradient, &mut man_ws);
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
