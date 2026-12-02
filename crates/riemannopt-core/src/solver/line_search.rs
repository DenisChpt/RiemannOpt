//! Line searches along the retraction curve φ(α) = f(R_x(α d)).
//!
//! Both searches accept a step whose decrease is within the rounding error
//! of f: φ(α) ≤ φ(0) + c₁αφ'(0) + ε_f with ε_f = 4ε|φ(0)|. Close to a
//! minimiser the predicted decrease c₁αφ'(0) becomes smaller than the error
//! with which φ can be evaluated, and an exact Armijo test then rejects every
//! step even though the direction is good; Hager & Zhang (SIAM J. Optim.
//! 2005, §4) relax the test by such an ε_f for the same reason.

use num_traits::Float;

use crate::{manifold::Manifold, problem::Problem, types::Scalar};

/// Allowed increase of f due to rounding, ε_f = 4ε|f|.
#[inline]
fn rounding_allowance<T: Scalar + Float>(cost: T) -> T {
	<T as Scalar>::from_f64(4.0) * T::EPSILON * Float::abs(cost)
}

/// Result of a line search.
#[derive(Debug, Clone, Copy)]
pub struct LineSearchOutcome<T> {
	/// Accepted (or last tried) step length α.
	pub alpha: T,
	/// φ(α).
	pub cost: T,
	/// Number of cost evaluations performed.
	pub evaluations: usize,
	/// Whether α satisfies the conditions of the search.
	pub accepted: bool,
}

/// Armijo backtracking: α ← ρα from `initial` until
/// φ(α) ≤ φ(0) + c₁αφ'(0) + ε_f.
#[derive(Debug, Clone, Copy)]
pub struct Armijo<T> {
	/// Sufficient decrease constant c₁ ∈ (0, 1).
	pub sufficient_decrease: T,
	/// Contraction factor ρ ∈ (0, 1).
	pub contraction: T,
	/// Maximum number of cost evaluations.
	pub max_evaluations: usize,
}

impl<T: Scalar + Float> Armijo<T> {
	/// Searches along `direction` from `point`, where `cost` = φ(0) and
	/// `slope` = φ'(0) < 0. On return, `step` = α·direction and
	/// `trial` = R_x(α·direction) for the returned α.
	#[expect(
		clippy::too_many_arguments,
		reason = "buffers are passed in, so that the hot path does not allocate"
	)]
	pub fn search<M, P>(
		&self,
		manifold: &M,
		problem: &P,
		point: &M::Point,
		cost: T,
		slope: T,
		direction: &M::TangentVector,
		initial: T,
		step: &mut M::TangentVector,
		trial: &mut M::Point,
		prob_ws: &mut P::Workspace,
		man_ws: &mut M::Workspace,
	) -> LineSearchOutcome<T>
	where
		M: Manifold<T>,
		P: Problem<T, M>,
	{
		debug_assert!(
			slope < T::zero(),
			"Armijo search along a non-descent direction"
		);
		let allowance = rounding_allowance(cost);
		let mut alpha = initial;
		manifold.copy_tangent(step, direction);
		manifold.scale_tangent(alpha, step);
		let mut outcome = LineSearchOutcome {
			alpha,
			cost,
			evaluations: 0,
			accepted: false,
		};
		while outcome.evaluations < self.max_evaluations {
			manifold.retract(point, step, trial, man_ws);
			let trial_cost = problem.cost(trial, prob_ws, man_ws);
			outcome.evaluations += 1;
			outcome.alpha = alpha;
			outcome.cost = trial_cost;
			if trial_cost <= cost + self.sufficient_decrease * alpha * slope + allowance {
				outcome.accepted = true;
				return outcome;
			}
			alpha *= self.contraction;
			manifold.scale_tangent(self.contraction, step);
		}
		// `step` was contracted once more than the last trial: undo it so that
		// step and trial stay consistent.
		manifold.scale_tangent(self.contraction.recip(), step);
		outcome
	}
}

/// Strong Wolfe line search (Nocedal & Wright, *Numerical Optimization*,
/// 2nd ed., Algorithms 3.5 and 3.6) on φ(α) = f(R_x(αd)) with
/// φ'(α) = ⟨grad f(R_x(αd)), T(d)⟩, T the vector transport from x to
/// R_x(αd) (Ring & Wirth, SIAM J. Optim. 2012): finds α with
///
/// ```text
/// φ(α) ≤ φ(0) + c₁αφ'(0) + ε_f   and   |φ'(α)| ≤ c₂|φ'(0)|.
/// ```
///
/// The curvature condition is what makes the quasi-Newton pairs (s, y)
/// satisfy ⟨s, y⟩ > 0 when the transport is isometric.
#[derive(Debug, Clone, Copy)]
pub struct StrongWolfe<T> {
	/// Sufficient decrease constant c₁ ∈ (0, c₂).
	pub sufficient_decrease: T,
	/// Curvature constant c₂ ∈ (c₁, 1).
	pub curvature: T,
	/// Maximum number of evaluations of f and grad f.
	pub max_evaluations: usize,
	/// Largest step length tried.
	pub max_step: T,
}

/// One evaluated point of φ.
#[derive(Debug, Clone, Copy)]
struct Sample<T> {
	alpha: T,
	value: T,
	slope: T,
}

/// Minimiser of the cubic interpolating φ and φ' at a and b, if it is
/// well defined (Nocedal & Wright, eq. (3.59)).
fn cubic_minimizer<T: Scalar + Float>(a: Sample<T>, b: Sample<T>) -> Option<T> {
	let three = <T as Scalar>::from_f64(3.0);
	let two = <T as Scalar>::from_f64(2.0);
	let d1 = a.slope + b.slope - three * (a.value - b.value) / (a.alpha - b.alpha);
	let disc = d1.powi(2) - a.slope * b.slope;
	if disc < T::zero() {
		return None;
	}
	let d2 = Float::signum(b.alpha - a.alpha) * Float::sqrt(disc);
	let alpha =
		b.alpha - (b.alpha - a.alpha) * (b.slope + d2 - d1) / (b.slope - a.slope + two * d2);
	Float::is_finite(alpha).then_some(alpha)
}

/// Evaluates φ(α) and φ'(α), leaving step = α·d, trial = R_x(αd) and
/// trial_gradient = grad f(trial).
#[expect(
	clippy::too_many_arguments,
	reason = "buffers are passed in, so that the hot path does not allocate"
)]
fn sample<T, M, P>(
	manifold: &M,
	problem: &P,
	point: &M::Point,
	direction: &M::TangentVector,
	alpha: T,
	step: &mut M::TangentVector,
	trial: &mut M::Point,
	trial_gradient: &mut M::TangentVector,
	transported: &mut M::TangentVector,
	prob_ws: &mut P::Workspace,
	man_ws: &mut M::Workspace,
) -> Sample<T>
where
	T: Scalar + Float,
	M: Manifold<T>,
	P: Problem<T, M>,
{
	manifold.copy_tangent(step, direction);
	manifold.scale_tangent(alpha, step);
	manifold.retract(point, step, trial, man_ws);
	let value = problem.cost_and_gradient(manifold, trial, trial_gradient, prob_ws, man_ws);
	manifold.vector_transport(point, trial, direction, transported, man_ws);
	Sample {
		alpha,
		value,
		slope: manifold.inner_product(trial, trial_gradient, transported, man_ws),
	}
}

impl<T: Scalar + Float> StrongWolfe<T> {
	/// Searches along `direction` from `point`, where `cost` = φ(0) and
	/// `slope` = φ'(0) < 0. When the outcome is accepted, `trial` =
	/// R_x(α·direction), `trial_gradient` = grad f(trial) and `step` =
	/// α·direction; `transported` is scratch.
	#[expect(
		clippy::too_many_arguments,
		reason = "buffers are passed in, so that the hot path does not allocate"
	)]
	#[expect(
		clippy::too_many_lines,
		reason = "the iteration follows the reference algorithm step by step"
	)]
	pub fn search<M, P>(
		&self,
		manifold: &M,
		problem: &P,
		point: &M::Point,
		cost: T,
		slope: T,
		direction: &M::TangentVector,
		initial: T,
		step: &mut M::TangentVector,
		trial: &mut M::Point,
		trial_gradient: &mut M::TangentVector,
		transported: &mut M::TangentVector,
		prob_ws: &mut P::Workspace,
		man_ws: &mut M::Workspace,
	) -> LineSearchOutcome<T>
	where
		M: Manifold<T>,
		P: Problem<T, M>,
	{
		debug_assert!(
			slope < T::zero(),
			"Wolfe search along a non-descent direction"
		);
		let allowance = rounding_allowance(cost);
		let c1 = self.sufficient_decrease;
		let c2 = self.curvature;
		let mut evaluations = 0;
		let evaluate = |alpha: T,
		                step: &mut M::TangentVector,
		                trial: &mut M::Point,
		                trial_gradient: &mut M::TangentVector,
		                transported: &mut M::TangentVector,
		                prob_ws: &mut P::Workspace,
		                man_ws: &mut M::Workspace,
		                evaluations: &mut usize| {
			*evaluations += 1;
			sample(
				manifold,
				problem,
				point,
				direction,
				alpha,
				step,
				trial,
				trial_gradient,
				transported,
				prob_ws,
				man_ws,
			)
		};
		let armijo = |s: Sample<T>| s.value <= cost + c1 * s.alpha * slope + allowance;
		let curvature = |s: Sample<T>| Float::abs(s.slope) <= -c2 * slope;
		let done = |s: Sample<T>, evaluations: usize| LineSearchOutcome {
			alpha: s.alpha,
			cost: s.value,
			evaluations,
			accepted: true,
		};

		let origin = Sample {
			alpha: T::zero(),
			value: cost,
			slope,
		};
		let mut previous = origin;
		let mut alpha = initial.min(self.max_step);
		// Bracketing phase (Algorithm 3.5): (lo, hi) once a bracket is found.
		let (mut lo, mut hi) = loop {
			let s = evaluate(
				alpha,
				step,
				trial,
				trial_gradient,
				transported,
				prob_ws,
				man_ws,
				&mut evaluations,
			);
			if !armijo(s) || (evaluations > 1 && s.value >= previous.value) {
				break (previous, s);
			}
			if curvature(s) {
				return done(s, evaluations);
			}
			if s.slope >= T::zero() {
				break (s, previous);
			}
			if evaluations >= self.max_evaluations || alpha >= self.max_step {
				// Sufficient decrease holds, the curvature condition does not.
				return LineSearchOutcome {
					accepted: true,
					..done(s, evaluations)
				};
			}
			previous = s;
			alpha = (alpha + alpha).min(self.max_step);
		};

		// Zoom phase (Algorithm 3.6): lo satisfies sufficient decrease and
		// has the lowest value seen; φ'(lo)(hi − lo) < 0.
		let tenth = <T as Scalar>::from_f64(0.1);
		while evaluations < self.max_evaluations {
			let (left, right) = if lo.alpha < hi.alpha {
				(lo.alpha, hi.alpha)
			} else {
				(hi.alpha, lo.alpha)
			};
			let margin = tenth * (right - left);
			let alpha = cubic_minimizer(lo, hi)
				.filter(|&a| a > left + margin && a < right - margin)
				.unwrap_or_else(|| <T as Scalar>::from_f64(0.5) * (left + right));
			let s = evaluate(
				alpha,
				step,
				trial,
				trial_gradient,
				transported,
				prob_ws,
				man_ws,
				&mut evaluations,
			);
			if !armijo(s) || s.value >= lo.value {
				hi = s;
			} else {
				if curvature(s) {
					return done(s, evaluations);
				}
				if s.slope * (hi.alpha - lo.alpha) >= T::zero() {
					hi = lo;
				}
				lo = s;
			}
			if right - left <= T::EPSILON * right {
				break;
			}
		}

		// No Wolfe point within the budget: fall back on the best point
		// with sufficient decrease, if it is not the origin.
		if lo.alpha > T::zero() {
			let s = evaluate(
				lo.alpha,
				step,
				trial,
				trial_gradient,
				transported,
				prob_ws,
				man_ws,
				&mut evaluations,
			);
			return done(s, evaluations);
		}
		LineSearchOutcome {
			alpha: T::zero(),
			cost,
			evaluations,
			accepted: false,
		}
	}
}
