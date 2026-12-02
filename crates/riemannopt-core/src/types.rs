//! The [`Scalar`] trait: the floating-point types the library computes in.

use std::fmt::{Debug, Display};

use crate::linalg::RealScalar;

/// A floating-point type for optimisation, `f32` or `f64`.
///
/// Extends [`RealScalar`] with the constants that depend on the precision.
pub trait Scalar: RealScalar + Display + Debug + 'static {
	/// Machine epsilon ε, the distance from 1 to the next representable
	/// number.
	const EPSILON: Self;

	/// Step h = ε^(1/3) of central finite differences
	/// (f(x + h) − f(x − h)) / 2h, which balances their O(h²) truncation
	/// error against their O(ε/h) rounding error.
	const FD_CENTRAL_STEP: Self;

	/// π
	const PI: Self;

	/// √2
	const SQRT_2: Self;

	/// Below this argument, functions with a removable singularity at 0,
	/// such as sin(t)/t, t/sin(t), tanh(t)/t or artanh(t)/t, are evaluated
	/// by their expansion to second order, 1 + a t². The truncation error,
	/// O(t⁴) with a coefficient of at most 1/5, is then under ε/2: the expansion
	/// is as accurate as the closed form, which is 0/0 at t = 0.
	const SMALL_ANGLE_THRESHOLD: Self;

	/// Converts from `f64`, rounding to the nearest value for `f32`.
	#[inline]
	fn from_f64(v: f64) -> Self {
		Self::from_f64_const(v)
	}
}

impl Scalar for f32 {
	const EPSILON: Self = Self::EPSILON;
	/// ε^(1/3) for ε = 2⁻²³.
	const FD_CENTRAL_STEP: Self = 4.921_566_7e-3;
	const PI: Self = std::f32::consts::PI;
	const SQRT_2: Self = std::f32::consts::SQRT_2;
	/// t⁴/5 < 2⁻²⁴ holds up to t = 2.3·10⁻².
	const SMALL_ANGLE_THRESHOLD: Self = 1.726_335e-2;
}

impl Scalar for f64 {
	const EPSILON: Self = Self::EPSILON;
	/// ε^(1/3) for ε = 2⁻⁵².
	const FD_CENTRAL_STEP: Self = 6.055_454_452_393_339_5e-6;
	const PI: Self = std::f64::consts::PI;
	const SQRT_2: Self = std::f64::consts::SQRT_2;
	/// t⁴/5 < 2⁻⁵³ holds up to t = 1.5·10⁻⁴.
	const SMALL_ANGLE_THRESHOLD: Self = 1e-5;
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn central_steps_are_cube_roots_of_epsilon() {
		let f64_step = f64::EPSILON.cbrt();
		assert!((<f64 as Scalar>::FD_CENTRAL_STEP - f64_step).abs() <= f64::EPSILON * f64_step);
		let f32_step = f32::EPSILON.cbrt();
		assert!((<f32 as Scalar>::FD_CENTRAL_STEP - f32_step).abs() <= f32::EPSILON * f32_step);
	}

	/// The second-order expansions used below the threshold are accurate to
	/// rounding: compared in f64 for f32 arguments, and against the
	/// fourth-order expansions for f64.
	#[test]
	fn small_angle_expansions_are_accurate_to_rounding() {
		let t = f64::from(<f32 as Scalar>::SMALL_ANGLE_THRESHOLD);
		let cases: [(f64, f64); 4] = [
			(t.sin() / t, 1.0 - t * t / 6.0),
			(t / t.sin(), 1.0 + t * t / 6.0),
			(t.tanh() / t, 1.0 - t * t / 3.0),
			(t.atanh() / t, 1.0 + t * t / 3.0),
		];
		for (exact, expansion) in cases {
			assert!((exact - expansion).abs() < f64::from(f32::EPSILON) / 2.0);
		}
		let t = <f64 as Scalar>::SMALL_ANGLE_THRESHOLD;
		let t4 = t.powi(4);
		for remainder in [t4 / 120.0, 7.0 * t4 / 360.0, 2.0 * t4 / 15.0, t4 / 5.0] {
			assert!(remainder < f64::EPSILON / 2.0);
		}
	}
}
