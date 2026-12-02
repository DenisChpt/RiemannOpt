//! Line searches along the retraction curve φ(α) = f(R_x(α d)).
//!
//! Close to a minimiser, the decrease c₁αφ'(0) that a sufficient decrease
//! test predicts becomes smaller than the error with which φ is evaluated,
//! and an exact test rejects every step even though the direction is good.
//! [`Armijo`] and [`StrongWolfe`] relax their test by the rounding error of
//! f, ε_f = 4ε|φ(0)|, as Hager & Zhang (SIAM J. Optim. 2005, §4) do; the
//! iterates then reach gradient norms of the order of √ε.
//! [`HagerZhangLineSearch`] replaces the test by one on derivatives near a
//! minimiser, and reaches gradient norms of the order of ε.

use std::convert::Infallible;
use std::ops::ControlFlow;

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
pub struct Sample<T> {
	/// The step α.
	pub alpha: T,
	/// φ(α).
	pub value: T,
	/// φ'(α).
	pub slope: T,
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

// ════════════════════════════════════════════════════════════════════════════
//  Hager–Zhang
// ════════════════════════════════════════════════════════════════════════════

/// The line search of Hager & Zhang, as in their code CG_DESCENT.
///
/// It searches along φ(α) = f(R_x(αd)) with φ'(α) = ⟨grad f(R_x(αd)),
/// T(d)⟩ for the vector transport T of the manifold, which agrees with the
/// derivative of the retraction curve to first order in αd.
///
/// It stops at the first point satisfying
///
/// ```text
/// T1 (Wolfe):              φ(α) − φ(0) ≤ δαφ'(0)    and   φ'(α) ≥ σφ'(0),
/// T2 (approximate Wolfe):  (2δ − 1)φ'(0) ≥ φ'(α) ≥ σφ'(0)
///                          and φ(α) ≤ φ(0) + ε_k,
/// ```
///
/// T2 only once enabled. Near a minimiser, φ(α) − φ(0) is computed with an
/// error of the order of ε|f| and the sufficient decrease of T1 cannot be
/// certified: the iterates stall at a gradient norm of the order of √ε.
/// The first inequality of T2 is the sufficient decrease of a quadratic,
/// written with derivatives instead of a difference of values, so it stays
/// accurate down to gradients of the order of ε (Hager & Zhang 2005, §4;
/// on manifolds, Sutti & Vandereycken, SIAM J. Sci. Comput. 2021).
///
/// The conditions follow the strategy V3 of CG_DESCENT (Hager & Zhang, ACM
/// TOMS 2006, §3): T1 alone until an iteration decreases f by at most ωC_k,
/// then T1 or T2 for the rest of the solve. As in the code (version 3.0),
/// a search that fails under T1 alone is repeated accepting T2 from then
/// on.
///
/// The search brackets a zero of the slope, then shrinks the bracket by
/// double secant steps and bisections (Hager & Zhang 2006, §3: rules
/// U0–U3, S1–S4, B0–B3, L0–L3). Under T1 alone it does so on ψ(α) = φ(α) −
/// δαφ'(0), whose minimisers satisfy T1; otherwise on φ itself. Two
/// details depart from the published rules: rule B2 bisects from the last
/// point found below φ(0) + ε_k instead of from 0, which satisfies the same
/// invariant on a smaller interval; and a point where φ or φ' is not finite
/// is treated as a point too far, where φ exceeds φ(0) + ε_k.
///
/// The default parameters are those of CG_DESCENT.
#[derive(Debug, Clone, Copy)]
pub struct HagerZhangLineSearch<T> {
	/// δ ∈ (0, ½), the sufficient decrease of T1 and T2.
	pub sufficient_decrease: T,
	/// σ ∈ [δ, 1), the curvature condition φ'(α) ≥ σφ'(0).
	pub curvature: T,
	/// ε ≥ 0: the error in f at iteration k is estimated as ε_k = εC_k,
	/// C_k a running average of |f| that tends to 0 more slowly than f
	/// when the minimum is 0 (Hager & Zhang 2006, §4).
	pub error_factor: T,
	/// ω ∈ [0, 1]: T2 is accepted, for the rest of the solve, once an
	/// iteration decreases f by at most ωC_k.
	pub switch_threshold: T,
	/// Δ ∈ [0, 1], the weight of the past in C_k = C_{k−1} + (|f_k| −
	/// C_{k−1})/Q_k, Q_k = 1 + ΔQ_{k−1}.
	pub averaging: T,
	/// θ ∈ (0, 1), the position of the trial point in the bisections that
	/// restore the bracket (rule U3).
	pub bisection: T,
	/// γ ∈ (0, 1): when a double secant step shrinks the bracket by less
	/// than this factor, a bisection follows.
	pub shrinkage: T,
	/// ρ > 1, the factor by which the bracketing expands the step.
	pub expansion: T,
	/// s > 0, the length ‖α₀d₀‖ of the first step tried in a solve.
	pub initial_step: T,
	/// ψ₁ ∈ (0, 1), if any: later searches start at the minimiser of the
	/// quadratic interpolating φ(0), φ'(0) and φ(ψ₁α_{k−1}) (rule I1), at the
	/// cost of one evaluation of f; `None` skips this interpolation.
	pub quad_step: Option<T>,
	/// ψ₂ > 1: without interpolation, the search starts at ψ₂α_{k−1} (rule
	/// I2).
	pub step_growth: T,
	/// The maximum number of evaluations of f and its gradient in a search.
	pub max_evaluations: usize,
}

impl<T: Scalar> Default for HagerZhangLineSearch<T> {
	fn default() -> Self {
		let c = <T as Scalar>::from_f64;
		Self {
			sufficient_decrease: c(0.1),
			curvature: c(0.9),
			error_factor: c(1e-6),
			switch_threshold: c(1e-3),
			averaging: c(0.7),
			bisection: c(0.5),
			shrinkage: c(0.66),
			expansion: c(5.0),
			initial_step: T::one(),
			quad_step: Some(c(0.1)),
			step_growth: c(2.0),
			max_evaluations: 50,
		}
	}
}

/// What a sequence of Hager–Zhang line searches carries from one iteration
/// to the next.
#[derive(Debug, Clone, Copy)]
pub struct HagerZhangState<T> {
	/// Q_k and C_k.
	q: T,
	c: T,
	/// Whether T2 is accepted.
	approximate: bool,
	/// α_{k−1}, before the first step none.
	previous_step: Option<T>,
	/// Whether the last iteration changed f by enough for rule I1.
	interpolate: bool,
}

impl<T: Scalar + Float> HagerZhangState<T> {
	/// The state at the initial point, where f = `cost`: Q_0 = 1, C_0 = |f|.
	pub fn new(cost: T) -> Self {
		Self {
			q: T::one(),
			c: Float::abs(cost),
			approximate: false,
			previous_step: None,
			interpolate: true,
		}
	}

	/// Records a step α from f = `previous` to f = `cost`.
	fn record(&mut self, search: &HagerZhangLineSearch<T>, alpha: T, previous: T, cost: T) {
		let change = Float::abs(cost - previous);
		self.approximate |= change <= search.switch_threshold * self.c;
		// Rule I1 reads the curvature of φ in φ(ψ₁α) − φ(0) − ψ₁αφ'(0),
		// about ψ₁² times the last change in f: once this change is a small
		// multiple of the rounding error of f, the interpolation fits noise.
		// CG_DESCENT skips it once |Δf| ≤ 10⁻¹²|f| in double precision (its
		// parameter QuadCutOff), about 4500ε; written as a multiple of ε,
		// the margin is the same in every precision.
		let cutoff = <T as Scalar>::from_f64(1e-12 / f64::EPSILON) * T::epsilon();
		self.interpolate = change > cutoff * Float::abs(cost);
		self.previous_step = Some(alpha);
		self.q = T::one() + search.averaging * self.q;
		self.c = self.c + (Float::abs(cost) - self.c) / self.q;
	}
}

/// The evaluations of a line search along `direction` from `point`, with
/// the buffers they write: after an evaluation of φ and φ' at α, `step` =
/// αd, `trial` = R_x(αd) and `gradient` = grad f(trial).
pub struct Probe<'a, T, M, P>
where
	T: Scalar,
	M: Manifold<T>,
	P: Problem<T, M>,
{
	pub manifold: &'a M,
	pub problem: &'a P,
	pub point: &'a M::Point,
	pub direction: &'a M::TangentVector,
	pub step: &'a mut M::TangentVector,
	pub trial: &'a mut M::Point,
	pub gradient: &'a mut M::TangentVector,
	/// Scratch for T(d).
	pub transported: &'a mut M::TangentVector,
	pub prob_ws: &'a mut P::Workspace,
	pub man_ws: &'a mut M::Workspace,
	/// The number of evaluations of f.
	pub function_evaluations: usize,
	/// The number of evaluations of its gradient.
	pub gradient_evaluations: usize,
}

impl<T, M, P> Probe<'_, T, M, P>
where
	T: Scalar + Float,
	M: Manifold<T>,
	P: Problem<T, M>,
{
	/// φ(α) and φ'(α).
	fn sample(&mut self, alpha: T) -> Sample<T> {
		self.function_evaluations += 1;
		self.gradient_evaluations += 1;
		sample(
			self.manifold,
			self.problem,
			self.point,
			self.direction,
			alpha,
			self.step,
			self.trial,
			self.gradient,
			self.transported,
			self.prob_ws,
			self.man_ws,
		)
	}

	/// φ(α) alone.
	fn value(&mut self, alpha: T) -> T {
		self.function_evaluations += 1;
		self.manifold.copy_tangent(self.step, self.direction);
		self.manifold.scale_tangent(alpha, self.step);
		self.manifold
			.retract(self.point, self.step, self.trial, self.man_ws);
		self.problem.cost(self.trial, self.prob_ws, self.man_ws)
	}
}

/// A search with given conditions, from φ(0) and φ'(0), on the function h
/// whose minimisers it brackets: φ, or ψ(α) = φ(α) − δαφ'(0) under T1
/// alone. It breaks out of its rules with `Some` accepted point, or `None`
/// when it fails.
struct Search<'s, 'a, T, M, P>
where
	T: Scalar,
	M: Manifold<T>,
	P: Problem<T, M>,
{
	parameters: &'s HagerZhangLineSearch<T>,
	probe: &'s mut Probe<'a, T, M, P>,
	origin: Sample<T>,
	/// ε_k.
	error: T,
	/// Whether T2 is accepted.
	approximate: bool,
	/// h(α) = φ(α) − shift·α and h'(α) = φ'(α) − shift.
	shift: T,
	/// The evaluations left.
	budget: usize,
}

type Flow<T, C> = ControlFlow<Option<Sample<T>>, C>;

impl<T, M, P> Search<'_, '_, T, M, P>
where
	T: Scalar + Float,
	M: Manifold<T>,
	P: Problem<T, M>,
{
	/// h'(α).
	fn slope(&self, s: Sample<T>) -> T {
		s.slope - self.shift
	}

	/// h'(α) ≥ 0: a right end of a bracket.
	fn ascending(&self, s: Sample<T>) -> bool {
		self.slope(s) >= T::zero()
	}

	/// h'(α) < 0 and h(α) ≤ h(0) + ε_k: a left end of a bracket.
	fn low(&self, s: Sample<T>) -> bool {
		self.slope(s) < T::zero()
			&& s.value - self.shift * s.alpha <= self.origin.value + self.error
	}

	/// T1, or T2 if accepted.
	fn accepts(&self, s: Sample<T>) -> bool {
		let p = self.parameters;
		let (value, slope) = (self.origin.value, self.origin.slope);
		let curvature = s.slope >= p.curvature * slope;
		let wolfe = s.value - value <= p.sufficient_decrease * s.alpha * slope;
		let approximate = self.approximate
			&& s.slope <= (p.sufficient_decrease + p.sufficient_decrease - T::one()) * slope
			&& s.value <= value + self.error;
		curvature && (wolfe || approximate)
	}

	/// Evaluates φ and φ' at α, and stops there if they are accepted.
	fn evaluate(&mut self, alpha: T) -> Flow<T, Sample<T>> {
		if self.budget == 0 {
			return ControlFlow::Break(None);
		}
		self.budget -= 1;
		let s = self.probe.sample(alpha);
		if self.accepts(s) {
			ControlFlow::Break(Some(s))
		} else {
			ControlFlow::Continue(s)
		}
	}

	/// Rules U0–U3: the bracket [a, b] updated with a point at α = c.
	fn update(&mut self, a: Sample<T>, b: Sample<T>, c: T) -> Flow<T, (Sample<T>, Sample<T>)> {
		if !(a.alpha < c && c < b.alpha) {
			return ControlFlow::Continue((a, b));
		}
		let s = self.evaluate(c)?;
		if self.ascending(s) {
			ControlFlow::Continue((a, s))
		} else if self.low(s) {
			ControlFlow::Continue((s, b))
		} else {
			self.restore(a, s)
		}
	}

	/// Rule U3: a bracket inside [a, b], where h' < 0 at both ends and
	/// h(b) > h(0) + ε_k, found by bisections.
	fn restore(&mut self, mut a: Sample<T>, mut b: Sample<T>) -> Flow<T, (Sample<T>, Sample<T>)> {
		let theta = self.parameters.bisection;
		loop {
			let d = (T::one() - theta) * a.alpha + theta * b.alpha;
			if !(a.alpha < d && d < b.alpha) {
				// The interval is exhausted in floating point.
				return ControlFlow::Break(None);
			}
			let s = self.evaluate(d)?;
			if self.ascending(s) {
				return ControlFlow::Continue((a, s));
			}
			if self.low(s) {
				a = s;
			} else {
				b = s;
			}
		}
	}

	/// The zero of the secant of h' through a and b.
	fn secant(&self, a: Sample<T>, b: Sample<T>) -> T {
		let (da, db) = (self.slope(a), self.slope(b));
		(a.alpha * db - b.alpha * da) / (db - da)
	}

	/// Rules S1–S4: a double secant step.
	fn secant2(&mut self, a: Sample<T>, b: Sample<T>) -> Flow<T, (Sample<T>, Sample<T>)> {
		let c = self.secant(a, b);
		let (new_a, new_b) = self.update(a, b, c)?;
		let c_bar = if c == new_b.alpha {
			self.secant(b, new_b)
		} else if c == new_a.alpha {
			self.secant(a, new_a)
		} else {
			return ControlFlow::Continue((new_a, new_b));
		};
		self.update(new_a, new_b, c_bar)
	}

	/// Rules B0–B3: a bracket from the initial step c.
	fn bracket(&mut self, mut c: T) -> Flow<T, (Sample<T>, Sample<T>)> {
		let mut low = self.origin;
		loop {
			let s = self.evaluate(c)?;
			if self.ascending(s) {
				return ControlFlow::Continue((low, s));
			}
			if !self.low(s) {
				return self.restore(low, s);
			}
			low = s;
			c *= self.parameters.expansion;
		}
	}

	/// Rules L0–L3, which only end by breaking out.
	fn run(&mut self, initial: T) -> Flow<T, Infallible> {
		let (mut a, mut b) = self.bracket(initial)?;
		let half = <T as Scalar>::from_f64(0.5);
		loop {
			let width = b.alpha - a.alpha;
			let (mut new_a, mut new_b) = self.secant2(a, b)?;
			if new_b.alpha - new_a.alpha > self.parameters.shrinkage * width {
				(new_a, new_b) = self.update(new_a, new_b, half * (new_a.alpha + new_b.alpha))?;
			}
			if new_b.alpha - new_a.alpha >= width {
				// The bracket no longer shrinks in floating point.
				return ControlFlow::Break(None);
			}
			(a, b) = (new_a, new_b);
		}
	}
}

impl<T: Scalar + Float> HagerZhangLineSearch<T> {
	/// The initial step (rules I1–I2, I0 being replaced by
	/// [`initial_step`](Self::initial_step)).
	fn initial<M, P>(
		&self,
		state: &HagerZhangState<T>,
		probe: &mut Probe<'_, T, M, P>,
		cost: T,
		slope: T,
	) -> T
	where
		M: Manifold<T>,
		P: Problem<T, M>,
	{
		let Some(previous) = state.previous_step else {
			let norm = probe
				.manifold
				.norm(probe.point, probe.direction, probe.man_ws);
			return self.initial_step / norm;
		};
		if let Some(psi) = self.quad_step.filter(|_| state.interpolate) {
			let r = psi * previous;
			let value = probe.value(r);
			if value <= cost {
				// q(α) = φ(0) + φ'(0)α + cα², through (r, φ(r)).
				let rise = value - cost;
				let c = (rise - slope * r) / (r * r);
				let alpha = -slope / (c + c);
				if c > T::zero() && Float::is_finite(alpha) {
					return alpha;
				}
			}
		}
		self.step_growth * previous
	}

	/// One search along the direction of `probe`, from φ(0) = `cost` and
	/// φ'(0) = `slope` < 0, as in CG_DESCENT: from the initial step of rules
	/// I0–I2, a search with the conditions accepted so far; if it fails
	/// under T1 alone, a second one accepting T2 from now on. Returns the
	/// accepted point, whose step, retraction and gradient `probe` holds,
	/// or `None` if no point satisfies the conditions within the budget.
	pub fn search<M, P>(
		&self,
		state: &mut HagerZhangState<T>,
		probe: &mut Probe<'_, T, M, P>,
		cost: T,
		slope: T,
	) -> Option<Sample<T>>
	where
		M: Manifold<T>,
		P: Problem<T, M>,
	{
		debug_assert!(
			slope < T::zero(),
			"line search along a non-descent direction"
		);
		// Q_k and C_k already include f_k: ε_k = εC_k.
		let error = self.error_factor * state.c;
		let initial = self.initial(state, probe, cost, slope);
		let attempt = |probe: &mut Probe<'_, T, M, P>, approximate: bool| {
			let mut search = Search {
				parameters: self,
				probe,
				origin: Sample {
					alpha: T::zero(),
					value: cost,
					slope,
				},
				error,
				approximate,
				shift: if approximate {
					T::zero()
				} else {
					self.sufficient_decrease * slope
				},
				budget: self.max_evaluations,
			};
			match search.run(initial) {
				ControlFlow::Break(accepted) => accepted,
				ControlFlow::Continue(never) => match never {},
			}
		};
		let mut accepted = attempt(probe, state.approximate);
		if accepted.is_none() && !state.approximate {
			// T1 cannot be met: f is flat to its rounding error along d.
			state.approximate = true;
			accepted = attempt(probe, true);
		}
		if let Some(s) = accepted {
			state.record(self, s.alpha, cost, s.value);
		}
		accepted
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::linalg::{DefaultBackend, LinAlgBackend, MatrixOps, VectorOps, VectorView};
	use crate::manifold::Euclidean;
	use crate::problem::QuadraticCost;

	type E = Euclidean<f64>;
	type Vec = <DefaultBackend as LinAlgBackend<f64>>::Vector;
	type Mat = <DefaultBackend as LinAlgBackend<f64>>::Matrix;

	// Through the traits: the backends name their own constructors alike
	// with other signatures.
	fn vector(n: usize, f: impl FnMut(usize) -> f64) -> Vec {
		VectorOps::from_fn(n, f)
	}

	fn diagonal(entries: &[f64]) -> Mat {
		MatrixOps::from_fn(entries.len(), entries.len(), |i, j| {
			if i == j { entries[i] } else { 0.0 }
		})
	}

	/// The result of one search, with the point and gradient it left in
	/// the buffers.
	struct Outcome {
		accepted: Option<Sample<f64>>,
		trial: Vec,
		gradient: Vec,
		function_evaluations: usize,
		gradient_evaluations: usize,
	}

	fn search<P: Problem<f64, E>>(
		line_search: &HagerZhangLineSearch<f64>,
		state: &mut HagerZhangState<f64>,
		problem: &P,
		point: &Vec,
		direction: &Vec,
	) -> Outcome {
		let manifold = E::new(point.len());
		let mut prob_ws = problem.create_workspace(&manifold, point);
		let mut man_ws = manifold.create_workspace(point);
		let mut gradient = manifold.allocate_tangent();
		let cost =
			problem.cost_and_gradient(&manifold, point, &mut gradient, &mut prob_ws, &mut man_ws);
		let slope = gradient.dot(direction);
		let mut step = manifold.allocate_tangent();
		let mut trial = manifold.allocate_point();
		let mut transported = manifold.allocate_tangent();
		let mut probe = Probe {
			manifold: &manifold,
			problem,
			point,
			direction,
			step: &mut step,
			trial: &mut trial,
			gradient: &mut gradient,
			transported: &mut transported,
			prob_ws: &mut prob_ws,
			man_ws: &mut man_ws,
			function_evaluations: 0,
			gradient_evaluations: 0,
		};
		let accepted = line_search.search(state, &mut probe, cost, slope);
		let (function_evaluations, gradient_evaluations) =
			(probe.function_evaluations, probe.gradient_evaluations);
		Outcome {
			accepted,
			trial,
			gradient,
			function_evaluations,
			gradient_evaluations,
		}
	}

	/// f(x) = ½xᵀAx + bᵀx with A = diag(`DIAGONAL`), and φ along d in closed
	/// form: φ(α) − φ(0) = αφ'(0) + ½α²dᵀAd, φ'(α) = φ'(0) + αdᵀAd.
	const DIAGONAL: [f64; 4] = [1.0, 2.0, 5.0, 10.0];
	const LINEAR: [f64; 4] = [1.0, -1.0, 2.0, 0.5];

	fn quadratic() -> QuadraticCost<f64, DefaultBackend> {
		QuadraticCost::new(diagonal(&DIAGONAL), vector(4, |i| LINEAR[i]), 0.0)
	}

	fn gradient(x: &Vec) -> Vec {
		vector(4, |i| DIAGONAL[i] * x[i] + LINEAR[i])
	}

	fn value(x: &Vec) -> f64 {
		(0..4)
			.map(|i| 0.5 * DIAGONAL[i] * x[i] * x[i] + LINEAR[i] * x[i])
			.sum()
	}

	fn curvature(d: &Vec) -> f64 {
		(0..4).map(|i| DIAGONAL[i] * d[i] * d[i]).sum()
	}

	fn negated(v: &Vec) -> Vec {
		vector(v.len(), |i| -v[i])
	}

	/// Steepest descent steps on the quadratic, starting far beyond the
	/// minimiser along d, far below it, or at the default steps: every
	/// accepted step satisfies the Wolfe conditions T1, and the buffers hold
	/// the accepted point and its gradient.
	#[test]
	fn accepted_steps_satisfy_the_wolfe_conditions() {
		let default = HagerZhangLineSearch::default();
		// Without rule I1, the first step of every search is ψ₂α_{k−1}.
		let beyond = HagerZhangLineSearch {
			initial_step: 100.0,
			quad_step: None,
			step_growth: 10.0,
			..default
		};
		let below = HagerZhangLineSearch {
			initial_step: 1e-4,
			quad_step: None,
			step_growth: 1.01,
			..default
		};
		let problem = quadratic();
		for line_search in [default, beyond, below] {
			let mut x = vector(4, |i| 3.0 - i as f64);
			let mut state = HagerZhangState::new(value(&x));
			for k in 0..6 {
				let d = negated(&gradient(&x));
				let outcome = search(&line_search, &mut state, &problem, &x, &d);
				let s = outcome.accepted.expect("a Wolfe point exists");
				let slope = gradient(&x).dot(&d);
				let rise = s.alpha * slope + 0.5 * s.alpha * s.alpha * curvature(&d);
				let end_slope = slope + s.alpha * curvature(&d);
				// The search compares values of f computed in floating
				// point, each within a few ε|f| of the closed form.
				let rounding = 8.0 * f64::EPSILON * value(&x).abs();
				assert!(
					rise <= line_search.sufficient_decrease * s.alpha * slope + rounding,
					"{line_search:?}, step {k}: no sufficient decrease"
				);
				assert!(
					end_slope >= line_search.curvature * slope,
					"{line_search:?}, step {k}: curvature condition fails"
				);
				let expected = vector(4, |i| x[i] + s.alpha * d[i]);
				for i in 0..4 {
					// x + αd and Ax + b, each rounded once per entry.
					let error = (outcome.trial[i] - expected[i]).abs();
					assert!(error <= 2.0 * f64::EPSILON * x.norm());
					let g = gradient(&expected)[i];
					assert!((outcome.gradient[i] - g).abs() <= 1e-13 * (1.0 + g.abs()));
				}
				x = outcome.trial;
			}
		}
	}

	/// Rule I1: on a quadratic, the quadratic interpolating φ(0), φ'(0) and
	/// φ(ψ₁α_{k−1}) is φ itself, so the second search starts at the minimiser
	/// of φ, which satisfies T1, and evaluates the gradient once.
	#[test]
	fn quad_step_starts_at_the_minimiser_of_a_quadratic() {
		let line_search = HagerZhangLineSearch::default();
		let problem = quadratic();
		let x0 = vector(4, |i| 3.0 - i as f64);
		let mut state = HagerZhangState::new(value(&x0));
		let first = search(
			&line_search,
			&mut state,
			&problem,
			&x0,
			&negated(&gradient(&x0)),
		);
		assert!(first.accepted.is_some());
		let x1 = first.trial;
		let d = negated(&gradient(&x1));
		let second = search(&line_search, &mut state, &problem, &x1, &d);
		let s = second.accepted.expect("the minimiser satisfies T1");
		assert_eq!(second.function_evaluations, 2, "φ(ψ₁α) and φ(α)");
		assert_eq!(second.gradient_evaluations, 1);
		let minimiser = -gradient(&x1).dot(&d) / curvature(&d);
		// The interpolation reads the curvature in φ(r) − φ(0) − rφ'(0), a
		// difference that cancels about two digits for r = α/10: α is
		// accurate to about 10³ε.
		assert!(
			(s.alpha - minimiser).abs() <= 1e-10 * minimiser,
			"α = {}, minimiser {minimiser}",
			s.alpha
		);
	}

	/// f = ½‖x‖² + 10⁶ near its minimiser: ½‖x‖² is below half an ulp of
	/// 10⁶, so f is constant in floating point and no step can show the
	/// decrease T1 requires. The search falls back on the approximate Wolfe
	/// conditions, which only read φ', and moves towards the minimiser.
	#[test]
	fn flat_cost_switches_to_the_approximate_wolfe_conditions() {
		let line_search = HagerZhangLineSearch::default();
		let problem = QuadraticCost::<f64, DefaultBackend>::new(
			diagonal(&[1.0; 3]),
			VectorOps::zeros(3),
			1e6,
		);
		let x0 = vector(3, |i| [1e-6, -2e-6, 5e-7][i]);
		let mut state = HagerZhangState::new(1e6);
		let d = negated(&x0);
		let outcome = search(&line_search, &mut state, &problem, &x0, &d);
		let s = outcome.accepted.expect("an approximate Wolfe point exists");
		assert!(state.approximate);
		assert_eq!(s.value, 1e6, "f must look constant for this test");
		// φ'(α) = −(1 − α)‖x₀‖² along d = −x₀.
		let slope = -x0.dot(&x0);
		let end_slope = -(1.0 - s.alpha) * x0.dot(&x0);
		let delta = line_search.sufficient_decrease;
		assert!(end_slope <= (2.0 * delta - 1.0) * slope);
		assert!(end_slope >= line_search.curvature * slope);
		assert!(outcome.trial.norm() < x0.norm());
	}

	/// f(x) = ½(x₀ − 2)² where x₀ ≤ 1, not a number beyond.
	#[derive(Debug)]
	struct Truncated;

	impl Problem<f64, E> for Truncated {
		type Workspace = ();

		fn create_workspace(&self, _: &E, _: &Vec) {}

		fn cost(&self, x: &Vec, (): &mut (), (): &mut ()) -> f64 {
			if x[0] <= 1.0 {
				0.5 * (x[0] - 2.0).powi(2)
			} else {
				f64::NAN
			}
		}

		fn riemannian_gradient(&self, _: &E, x: &Vec, g: &mut Vec, (): &mut (), (): &mut ()) {
			g[0] = if x[0] <= 1.0 { x[0] - 2.0 } else { f64::NAN };
		}

		fn riemannian_hessian_vector_product(
			&self,
			_: &E,
			_: &Vec,
			_: &Vec,
			_: &mut Vec,
			(): &mut (),
			(): &mut (),
		) {
			unreachable!("line searches use no Hessian");
		}
	}

	/// A first step into the region where f is not a number is shortened
	/// until it reaches a Wolfe point, here any α ∈ [0.2, 1].
	#[test]
	fn steps_where_the_cost_is_not_a_number_are_shortened() {
		let line_search = HagerZhangLineSearch {
			initial_step: 5.0,
			..HagerZhangLineSearch::default()
		};
		let x0: Vec = VectorOps::zeros(1);
		let mut state = HagerZhangState::new(2.0);
		let outcome = search(
			&line_search,
			&mut state,
			&Truncated,
			&x0,
			&vector(1, |_| 1.0),
		);
		let s = outcome.accepted.expect("[0.2, 1] satisfies T1");
		// φ(α) − φ(0) = ½α² − 2α and φ'(α) = α − 2.
		assert!(s.alpha <= 1.0);
		assert!(
			0.5 * s.alpha * s.alpha - 2.0 * s.alpha
				<= -2.0 * line_search.sufficient_decrease * s.alpha
		);
		assert!(s.alpha - 2.0 >= -2.0 * line_search.curvature);
	}

	/// Where no point is acceptable, both searches stop within their budget,
	/// and nothing is recorded but the switch to approximate Wolfe.
	#[test]
	fn search_fails_within_its_budget() {
		let line_search = HagerZhangLineSearch::default();
		// From x₀ = 1 along d = 1, f is not a number at every step.
		let x0 = vector(1, |_| 1.0);
		let mut state = HagerZhangState::new(0.5);
		let outcome = search(
			&line_search,
			&mut state,
			&Truncated,
			&x0,
			&vector(1, |_| 1.0),
		);
		assert!(outcome.accepted.is_none());
		assert_eq!(
			outcome.gradient_evaluations,
			2 * line_search.max_evaluations
		);
		assert!(state.approximate);
		assert!(state.previous_step.is_none());
	}
}
