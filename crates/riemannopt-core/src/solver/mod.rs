//! Solvers for optimization problems on Riemannian manifolds.
//!
//! Every solver minimises a [`Problem`] f: ℳ → ℝ from an initial point,
//! using the manifold's retraction to move along tangent directions and its
//! vector transport to combine tangent vectors from successive iterates.
//!
//! | Solver | Order | Globalisation |
//! |---|---|---|
//! | [`SGD`] | 1 | fixed step schedule, optional momentum |
//! | [`Adam`] | 1 | adaptive step (Bécigneul & Ganea, 2019) |
//! | [`ConjugateGradient`] | 1 | Hager–Zhang line search (approximate Wolfe) |
//! | [`LBFGS`] | quasi-Newton | strong Wolfe line search |
//! | [`Newton`] | 2 | truncated CG + Armijo backtracking |
//! | [`TrustRegion`] | 2 | Steihaug–Toint truncated CG |
//!
//! # Preconditioning
//!
//! Every solver accepts a preconditioner P⁻¹ ≈ Hess f⁻¹ through
//! [`Solver::solve`]. The second-order solvers and conjugate gradient use it
//! in their inner recurrences, SGD applies it to the gradient; Adam and
//! L-BFGS, which build their own scaling, ignore it. Pass
//! [`IdentityPreconditioner`] for none: it is a zero-sized type that the
//! compiler removes.
//!
//! ```
//! use riemannopt_core::linalg::{DefaultBackend, LinAlgBackend, MatrixOps, VectorOps};
//! use riemannopt_core::manifold::Sphere;
//! use riemannopt_core::preconditioner::IdentityPreconditioner;
//! use riemannopt_core::problem::sphere::RayleighQuotient;
//! use riemannopt_core::solver::{LBFGS, LBFGSConfig, Solver, StoppingCriterion};
//!
//! /// The smallest eigenvalue of diag(1, 2, 3), the minimum of xᵀAx on S².
//! fn smallest_eigenvalue<B: LinAlgBackend<f64>>() -> f64 {
//!     let a = B::Matrix::from_fn(3, 3, |i, j| if i == j { (i + 1) as f64 } else { 0.0 });
//!     let problem = RayleighQuotient::<f64, B>::new(a);
//!     let sphere = Sphere::<f64, B>::new(3);
//!     let x0 = B::Vector::from_fn(3, |_| 3f64.sqrt().recip());
//!     let stop = StoppingCriterion::new().with_gradient_tolerance(1e-10);
//!
//!     let mut solver = LBFGS::new(LBFGSConfig::default());
//!     let result = solver.solve(&problem, &sphere, &x0, &mut IdentityPreconditioner, &stop);
//!     assert!(result.termination_reason.is_success());
//!     result.value
//! }
//!
//! assert!((smallest_eigenvalue::<DefaultBackend>() - 1.0).abs() < 1e-12);
//! ```
//!
//! [`IdentityPreconditioner`]: crate::preconditioner::IdentityPreconditioner

pub mod adam;
pub mod conjugate_gradient;
pub mod lbfgs;
pub(crate) mod line_search;
pub mod newton;
pub mod sgd;
pub mod trust_region;

pub use adam::{Adam, AdamConfig};
pub use conjugate_gradient::{CGConfig, ConjugateGradient};
pub use lbfgs::{LBFGS, LBFGSConfig};
pub use line_search::HagerZhangLineSearch;
pub use newton::{Newton, NewtonConfig};
pub use sgd::{MomentumMethod, SGD, SGDConfig};
pub use trust_region::{TrustRegion, TrustRegionConfig};

use crate::{manifold::Manifold, preconditioner::Preconditioner, problem::Problem, types::Scalar};
use num_traits::Float;
use std::fmt::Debug;
use std::time::Duration;

// ════════════════════════════════════════════════════════════════════════════
//  Solver trait
// ════════════════════════════════════════════════════════════════════════════

/// A solver minimising a [`Problem`] on a [`Manifold`].
pub trait Solver<T>: Debug
where
	T: Scalar,
{
	/// Human-readable name of the algorithm.
	fn name(&self) -> &str;

	/// Minimises f: ℳ → ℝ from `initial_point`.
	///
	/// # Arguments
	///
	/// * `problem`            — the objective function and its derivatives
	/// * `manifold`           — the Riemannian manifold ℳ
	/// * `initial_point`      — starting point x₀ ∈ ℳ
	/// * `preconditioner`     — P⁻¹ ≈ Hess f⁻¹; pass
	///   `&mut IdentityPreconditioner` for none
	/// * `stopping_criterion` — tolerances and budgets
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
		Pre: Preconditioner<T, M>;
}

// ════════════════════════════════════════════════════════════════════════════
//  Result
// ════════════════════════════════════════════════════════════════════════════

/// Outcome of a solver run.
#[derive(Debug, Clone)]
pub struct SolverResult<T, P>
where
	T: Scalar,
{
	/// The final iterate.
	pub point: P,
	/// f at the final iterate.
	pub value: T,
	/// ‖grad f‖ at the final iterate.
	pub gradient_norm: Option<T>,
	/// Number of outer iterations.
	pub iterations: usize,
	/// Number of cost evaluations (including line-search trials).
	pub function_evaluations: usize,
	/// Number of gradient evaluations.
	pub gradient_evaluations: usize,
	/// Wall-clock time of the run.
	pub duration: Duration,
	/// Why the solver stopped.
	pub termination_reason: TerminationReason,
	/// Whether the run stopped because a requested tolerance or target
	/// was met (see [`TerminationReason::is_success`]).
	pub converged: bool,
}

impl<T, P> SolverResult<T, P>
where
	T: Scalar,
{
	/// Creates a result; `converged` follows from the termination reason.
	pub const fn new(
		point: P,
		value: T,
		iterations: usize,
		duration: Duration,
		termination_reason: TerminationReason,
	) -> Self {
		Self {
			point,
			value,
			gradient_norm: None,
			iterations,
			function_evaluations: 0,
			gradient_evaluations: 0,
			duration,
			termination_reason,
			converged: termination_reason.is_success(),
		}
	}

	/// Sets the final gradient norm.
	#[must_use]
	pub const fn with_gradient_norm(mut self, norm: T) -> Self {
		self.gradient_norm = Some(norm);
		self
	}

	/// Sets the number of cost evaluations.
	#[must_use]
	pub const fn with_function_evaluations(mut self, count: usize) -> Self {
		self.function_evaluations = count;
		self
	}

	/// Sets the number of gradient evaluations.
	#[must_use]
	pub const fn with_gradient_evaluations(mut self, count: usize) -> Self {
		self.gradient_evaluations = count;
		self
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Termination & stopping criteria
// ════════════════════════════════════════════════════════════════════════════

/// Why a solver stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminationReason {
	/// ‖grad f‖ fell below the gradient tolerance.
	Converged,
	/// f fell below the target value.
	TargetReached,
	/// |f_k − f_{k−1}| fell below the function tolerance.
	FunctionTolerance,
	/// The norm of the accepted step fell below the step tolerance.
	StepTolerance,
	/// The iteration budget was exhausted.
	MaxIterations,
	/// The time budget was exhausted.
	MaxTime,
	/// The cost-evaluation budget was exhausted.
	MaxFunctionEvaluations,
	/// The line search found no acceptable step along a descent direction.
	LineSearchFailed,
	/// The trust-region radius fell below its minimum without an accepted
	/// step.
	TrustRegionCollapsed,
	/// The cost or the gradient norm is not finite.
	NumericalError,
}

impl TerminationReason {
	/// Whether the reason is a requested tolerance or target being met.
	pub const fn is_success(self) -> bool {
		matches!(
			self,
			Self::Converged | Self::TargetReached | Self::FunctionTolerance | Self::StepTolerance
		)
	}
}

/// State of a solver after an iteration, as seen by
/// [`StoppingCriterion::check`].
#[derive(Debug, Clone, Copy)]
pub struct IterationStatus<T> {
	/// Number of completed iterations.
	pub iteration: usize,
	/// Number of cost evaluations so far.
	pub function_evaluations: usize,
	/// Current cost.
	pub cost: T,
	/// Cost before the last iteration, if any.
	pub previous_cost: Option<T>,
	/// Norm of the current Riemannian gradient.
	pub gradient_norm: T,
	/// Riemannian norm of the last accepted step, if any.
	pub step_norm: Option<T>,
	/// Time elapsed since the start of the run.
	pub elapsed: Duration,
}

/// Tolerances and budgets that stop a solver. Unset fields are ignored.
#[derive(Debug, Clone)]
pub struct StoppingCriterion<T>
where
	T: Scalar,
{
	/// Maximum number of iterations.
	pub max_iterations: Option<usize>,
	/// Maximum wall-clock time.
	pub max_time: Option<Duration>,
	/// Maximum number of cost evaluations.
	pub max_function_evaluations: Option<usize>,
	/// Stop when ‖grad f‖ ≤ this tolerance.
	pub gradient_tolerance: Option<T>,
	/// Stop when |f_k − f_{k−1}| ≤ this tolerance.
	pub function_tolerance: Option<T>,
	/// Stop when the Riemannian norm of the accepted step is ≤ this tolerance.
	pub step_tolerance: Option<T>,
	/// Stop when f ≤ this value.
	pub target_value: Option<T>,
}

impl<T> Default for StoppingCriterion<T>
where
	T: Scalar,
{
	/// 1000 iterations and ‖grad f‖ ≤ 10⁻⁶.
	fn default() -> Self {
		Self {
			max_iterations: Some(1000),
			max_time: None,
			max_function_evaluations: None,
			gradient_tolerance: Some(<T as Scalar>::from_f64(1e-6)),
			function_tolerance: None,
			step_tolerance: None,
			target_value: None,
		}
	}
}

impl<T> StoppingCriterion<T>
where
	T: Scalar,
{
	/// The default criterion: 1000 iterations and ‖grad f‖ ≤ 10⁻⁶.
	pub fn new() -> Self {
		Self::default()
	}

	/// Sets the iteration budget.
	#[must_use]
	pub const fn with_max_iterations(mut self, max_iter: usize) -> Self {
		self.max_iterations = Some(max_iter);
		self
	}

	/// Sets the time budget.
	#[must_use]
	pub const fn with_max_time(mut self, max_time: Duration) -> Self {
		self.max_time = Some(max_time);
		self
	}

	/// Sets the cost-evaluation budget.
	#[must_use]
	pub const fn with_max_function_evaluations(mut self, max_evaluations: usize) -> Self {
		self.max_function_evaluations = Some(max_evaluations);
		self
	}

	/// Sets the gradient-norm tolerance.
	#[must_use]
	pub const fn with_gradient_tolerance(mut self, tol: T) -> Self {
		self.gradient_tolerance = Some(tol);
		self
	}

	/// Sets the tolerance on the decrease of f between iterations.
	#[must_use]
	pub const fn with_function_tolerance(mut self, tol: T) -> Self {
		self.function_tolerance = Some(tol);
		self
	}

	/// Sets the tolerance on the norm of the accepted step.
	#[must_use]
	pub const fn with_step_tolerance(mut self, tol: T) -> Self {
		self.step_tolerance = Some(tol);
		self
	}

	/// Sets the target value of f.
	#[must_use]
	pub const fn with_target_value(mut self, target: T) -> Self {
		self.target_value = Some(target);
		self
	}

	/// The first criterion met by `status`, if any, checked in this order:
	/// non-finite values, gradient tolerance, target value, function and
	/// step tolerances, then the iteration, evaluation and time budgets.
	pub fn check(&self, status: &IterationStatus<T>) -> Option<TerminationReason> {
		if !Float::is_finite(status.cost) || !Float::is_finite(status.gradient_norm) {
			return Some(TerminationReason::NumericalError);
		}
		if self
			.gradient_tolerance
			.is_some_and(|tol| status.gradient_norm <= tol)
		{
			return Some(TerminationReason::Converged);
		}
		if self
			.target_value
			.is_some_and(|target| status.cost <= target)
		{
			return Some(TerminationReason::TargetReached);
		}
		if let (Some(tol), Some(previous)) = (self.function_tolerance, status.previous_cost)
			&& Float::abs(previous - status.cost) <= tol
		{
			return Some(TerminationReason::FunctionTolerance);
		}
		if let (Some(tol), Some(step)) = (self.step_tolerance, status.step_norm)
			&& step <= tol
		{
			return Some(TerminationReason::StepTolerance);
		}
		if self
			.max_iterations
			.is_some_and(|max| status.iteration >= max)
		{
			return Some(TerminationReason::MaxIterations);
		}
		if self
			.max_function_evaluations
			.is_some_and(|max| status.function_evaluations >= max)
		{
			return Some(TerminationReason::MaxFunctionEvaluations);
		}
		if self.max_time.is_some_and(|max| status.elapsed >= max) {
			return Some(TerminationReason::MaxTime);
		}
		None
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn status() -> IterationStatus<f64> {
		IterationStatus {
			iteration: 3,
			function_evaluations: 10,
			cost: 1.0,
			previous_cost: Some(1.5),
			gradient_norm: 0.1,
			step_norm: Some(0.2),
			elapsed: Duration::from_millis(5),
		}
	}

	#[test]
	fn every_criterion_is_checked_independently() {
		// Setting one criterion must not disable the ones after it.
		let base = StoppingCriterion::<f64> {
			max_iterations: None,
			gradient_tolerance: None,
			..StoppingCriterion::new()
		};
		assert_eq!(base.check(&status()), None);
		let with = |c: StoppingCriterion<f64>| c.check(&status());
		assert_eq!(
			with(
				base.clone()
					.with_function_tolerance(1e-9)
					.with_max_time(Duration::ZERO)
			),
			Some(TerminationReason::MaxTime)
		);
		assert_eq!(
			with(
				base.clone()
					.with_target_value(-1.0)
					.with_max_function_evaluations(10)
			),
			Some(TerminationReason::MaxFunctionEvaluations)
		);
		assert_eq!(
			with(base.clone().with_gradient_tolerance(0.5)),
			Some(TerminationReason::Converged)
		);
		assert_eq!(
			with(base.clone().with_target_value(2.0)),
			Some(TerminationReason::TargetReached)
		);
		assert_eq!(
			with(base.clone().with_function_tolerance(0.6)),
			Some(TerminationReason::FunctionTolerance)
		);
		assert_eq!(
			with(base.clone().with_step_tolerance(0.3)),
			Some(TerminationReason::StepTolerance)
		);
		assert_eq!(
			with(base.with_max_iterations(3)),
			Some(TerminationReason::MaxIterations)
		);
	}

	#[test]
	fn non_finite_values_stop_the_solver() {
		let mut s = status();
		s.cost = f64::NAN;
		assert_eq!(
			StoppingCriterion::new().check(&s),
			Some(TerminationReason::NumericalError)
		);
	}
}
