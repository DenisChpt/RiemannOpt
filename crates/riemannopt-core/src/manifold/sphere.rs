//! # Unit sphere S^{n-1}
//!
//! S^{n-1} = {x ∈ ℝⁿ : ‖x‖₂ = 1}, a Riemannian submanifold of ℝⁿ.
//!
//! | Object | Formula |
//! |---|---|
//! | Tangent space | T_x S^{n-1} = {v : xᵀv = 0} |
//! | Projection | P_x(v) = v − (xᵀv) x |
//! | Metric | ⟨u, v⟩_x = uᵀv |
//! | Retraction (metric projection) | R_x(v) = (x + v) / ‖x + v‖ |
//! | Inverse retraction | R⁻¹_x(y) = y / (xᵀy) − x, for xᵀy > 0 |
//! | Exponential map | Exp_x(v) = cos(‖v‖) x + sin(‖v‖) v/‖v‖ |
//! | Logarithm | Log_x(y) = θ/sin θ · (y − (xᵀy) x), θ = d(x, y) |
//! | Parallel transport (along the geodesic) | Γ_{x→y}(v) = v − (yᵀv)/(1 + xᵀy) · (x + y) |
//! | Distance | d(x, y) = 2·atan2(‖x − y‖, ‖x + y‖) |
//! | Hessian | Hess f(x)\[ξ\] = P_x(∇²f(x)\[ξ\]) − (xᵀ∇f(x)) ξ |
//!
//! The distance uses `atan2` rather than `arccos(xᵀy)`, whose derivative is
//! unbounded at 0 and π, so that it stays accurate for close and for nearly
//! antipodal points.

use num_traits::Float;
use std::fmt::{self, Debug};
use std::marker::PhantomData;

use crate::{
	linalg::{self, LinAlgBackend, VectorOps, VectorView},
	manifold::{Manifold, utils},
	types::Scalar,
};

/// The unit sphere S^{n-1} = {x ∈ ℝⁿ : ‖x‖₂ = 1}.
///
/// Generic over the scalar type `T` and the linear algebra backend `B`.
#[derive(Clone)]
pub struct Sphere<T: Scalar = f64, B: LinAlgBackend<T> = linalg::DefaultBackend> {
	/// Ambient dimension n.
	ambient_dim: usize,
	_phantom: PhantomData<(T, B)>,
}

impl<T: Scalar, B: LinAlgBackend<T>> Debug for Sphere<T, B> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Sphere(S^{})", self.ambient_dim - 1)
	}
}

impl<T: Scalar, B: LinAlgBackend<T>> Sphere<T, B> {
	/// Creates the sphere S^{n-1} ⊂ ℝⁿ.
	///
	/// # Panics
	///
	/// Panics if `ambient_dim < 2`.
	pub fn new(ambient_dim: usize) -> Self {
		assert!(ambient_dim >= 2, "Sphere requires ambient dimension ≥ 2");
		Self {
			ambient_dim,
			_phantom: PhantomData,
		}
	}

	/// Returns the ambient dimension n.
	pub const fn ambient_dimension(&self) -> usize {
		self.ambient_dim
	}
}

impl<T, B> Sphere<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// Exponential map: `result ← Exp_x(v)`.
	///
	/// Below `SMALL_ANGLE_THRESHOLD` the expansions cos t ≈ 1 − t²/2 and
	/// sin t / t ≈ 1 − t²/6 are exact to rounding and define sin(t)/t at
	/// t = 0.
	pub fn exp_map(&self, x: &B::Vector, v: &B::Vector, result: &mut B::Vector) {
		let t = v.norm();
		let (cos_t, sinc_t) = if t < T::SMALL_ANGLE_THRESHOLD {
			let t2 = t * t;
			(
				T::one() - <T as Scalar>::from_f64(0.5) * t2,
				T::one() - t2 / <T as Scalar>::from_f64(6.0),
			)
		} else {
			(Float::cos(t), Float::sin(t) / t)
		};
		result.copy_from(x);
		result.scale_mut(cos_t);
		result.axpy(sinc_t, v, T::one());
	}

	/// Logarithmic map: `result ← Log_x(y)`.
	///
	/// Defined for y ≠ −x. The direction y − (xᵀy) x is tangent by
	/// construction, and θ/sin θ is evaluated by its Taylor expansion
	/// 1 + θ²/6 for small θ.
	pub fn log_map(&self, x: &B::Vector, y: &B::Vector, result: &mut B::Vector) {
		let theta = self.geodesic_distance(x, y);
		debug_assert!(
			Float::abs(theta - T::PI) > T::SMALL_ANGLE_THRESHOLD,
			"log_map: antipodal points have no unique logarithm"
		);
		let scale = if theta < T::SMALL_ANGLE_THRESHOLD {
			T::one() + theta * theta / <T as Scalar>::from_f64(6.0)
		} else {
			theta / Float::sin(theta)
		};
		result.copy_from(y);
		result.axpy(-x.dot(y), x, T::one());
		result.scale_mut(scale);
	}

	/// Geodesic distance d(x, y) = 2·atan2(‖x − y‖, ‖x + y‖) ∈ \[0, π\].
	///
	/// ‖x ∓ y‖² = 2(1 ∓ xᵀy) for unit vectors, so a single dot product suffices.
	pub fn geodesic_distance(&self, x: &B::Vector, y: &B::Vector) -> T {
		let two = <T as Scalar>::from_f64(2.0);
		let dot = x.dot(y);
		let norm_diff = Float::sqrt(Float::max(T::zero(), two * (T::one() - dot)));
		let norm_sum = Float::sqrt(Float::max(T::zero(), two * (T::one() + dot)));
		two * Float::atan2(norm_diff, norm_sum)
	}
}

impl<T, B> Manifold<T> for Sphere<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Point = B::Vector;
	type TangentVector = B::Vector;
	type Workspace = ();

	#[inline]
	fn create_workspace(&self, _proto_point: &Self::Point) -> Self::Workspace {}

	fn name(&self) -> &'static str {
		"Sphere"
	}

	fn dimension(&self) -> usize {
		self.ambient_dim - 1
	}

	fn is_point_on_manifold(&self, point: &Self::Point, tol: T) -> bool {
		VectorView::len(point) == self.ambient_dim
			&& Float::abs(point.norm_squared() - T::one()) <= tol
	}

	fn is_vector_in_tangent_space(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		tol: T,
	) -> bool {
		VectorView::len(vector) == self.ambient_dim && Float::abs(point.dot(vector)) <= tol
	}

	/// Closest point x / ‖x‖; the (non-unique) projection of 0 is e₁.
	fn project_point(&self, point: &Self::Point, result: &mut Self::Point) {
		let norm = point.norm();
		if norm > T::EPSILON {
			result.copy_from(point);
			result.div_scalar_mut(norm);
		} else {
			result.fill(T::zero());
			*result.get_mut(0) = T::one();
		}
	}

	#[inline]
	fn project_tangent(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut (),
	) {
		result.copy_from(vector);
		result.axpy(-point.dot(vector), point, T::one());
	}

	#[inline]
	fn inner_product(
		&self,
		_point: &Self::Point,
		u: &Self::TangentVector,
		v: &Self::TangentVector,
		_ws: &mut (),
	) -> T {
		u.dot(v)
	}

	#[inline]
	fn norm(&self, _point: &Self::Point, vector: &Self::TangentVector, _ws: &mut ()) -> T {
		vector.norm()
	}

	/// Metric projection retraction R_x(v) = (x + v) / ‖x + v‖ (second order).
	///
	/// ‖x + v‖ ≥ xᵀ(x + v) = 1 for tangent v, so the division is safe.
	#[inline]
	fn retract(
		&self,
		point: &Self::Point,
		tangent: &Self::TangentVector,
		result: &mut Self::Point,
		_ws: &mut (),
	) {
		result.copy_from(point);
		result.add_assign(tangent);
		let norm = result.norm();
		result.div_scalar_mut(norm);
	}

	/// Exact inverse of [`retract`](Self::retract): y = (x + v)/‖x + v‖ with
	/// xᵀv = 0 gives xᵀy = 1/‖x + v‖, hence v = y / (xᵀy) − x.
	///
	/// Defined on the open hemisphere xᵀy > 0, the image of the retraction.
	#[inline]
	fn inverse_retract(
		&self,
		point: &Self::Point,
		other: &Self::Point,
		result: &mut Self::TangentVector,
		_ws: &mut (),
	) {
		let cos = point.dot(other);
		debug_assert!(
			cos > T::zero(),
			"inverse_retract: xᵀy ≤ 0 is outside the image of R_x"
		);
		result.copy_from(other);
		result.div_scalar_mut(cos);
		result.sub_assign(point);
	}

	#[inline]
	fn euclidean_to_riemannian_gradient(
		&self,
		point: &Self::Point,
		euclidean_grad: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut (),
	) {
		self.project_tangent(point, euclidean_grad, result, ws);
	}

	/// Hess f(x)\[ξ\] = P_x(∇²f(x)\[ξ\]) − (xᵀ∇f(x)) ξ: the second term is the
	/// Weingarten map of the sphere applied to the normal part of ∇f.
	#[inline]
	fn euclidean_to_riemannian_hessian(
		&self,
		point: &Self::Point,
		euclidean_grad: &Self::TangentVector,
		euclidean_hvp: &Self::TangentVector,
		tangent_vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut (),
	) {
		self.project_tangent(point, euclidean_hvp, result, ws);
		result.axpy(-point.dot(euclidean_grad), tangent_vector, T::one());
	}

	/// Parallel transport along the minimising geodesic from x to y:
	///
	/// Γ_{x→y}(v) = v − (yᵀv)/(1 + xᵀy) · (x + y)
	///
	/// (using xᵀv = 0). The formula is well conditioned for close points,
	/// where the denominator tends to 2; it is undefined for y = −x.
	#[inline]
	fn vector_transport(
		&self,
		from: &Self::Point,
		to: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut (),
	) {
		let denom = T::one() + from.dot(to);
		debug_assert!(
			denom > T::SMALL_ANGLE_THRESHOLD,
			"vector_transport: antipodal points (1 + xᵀy = {denom:?})"
		);
		// yᵀv equals (x + y)ᵀv for tangent v, but with yᵀv the result is
		// exactly orthogonal to y even when v carries a rounding-level
		// normal component: yᵀΓ(v) = yᵀv − yᵀv (1 + xᵀy)/(1 + xᵀy) = 0.
		let scale = to.dot(vector) / denom;
		result.copy_from(vector);
		result.axpy(-scale, from, T::one());
		result.axpy(-scale, to, T::one());
	}

	/// Uniform point: a normalised standard Gaussian vector.
	fn random_point<R: rand::Rng + ?Sized>(&self, rng: &mut R, result: &mut Self::Point) {
		loop {
			utils::fill_normal_vector(result, rng);
			let norm = result.norm();
			if norm > T::EPSILON {
				result.div_scalar_mut(norm);
				return;
			}
		}
	}

	fn random_tangent<R: rand::Rng + ?Sized>(
		&self,
		point: &Self::Point,
		rng: &mut R,
		result: &mut Self::TangentVector,
	) {
		loop {
			utils::fill_normal_vector(result, rng);
			result.axpy(-point.dot(result), point, T::one());
			let norm = result.norm();
			if norm > T::EPSILON {
				result.div_scalar_mut(norm);
				return;
			}
		}
	}

	#[inline]
	fn distance(&self, x: &Self::Point, y: &Self::Point) -> T {
		self.geodesic_distance(x, y)
	}

	#[inline]
	fn scale_tangent(&self, scalar: T, v: &mut Self::TangentVector) {
		v.scale_mut(scalar);
	}

	#[inline]
	fn add_tangents(&self, v1: &mut Self::TangentVector, v2: &Self::TangentVector) {
		v1.add_assign(v2);
	}

	#[inline]
	fn axpy_tangent(&self, alpha: T, x: &Self::TangentVector, y: &mut Self::TangentVector) {
		y.axpy(alpha, x, T::one());
	}

	#[inline]
	fn copy_point(&self, dst: &mut Self::Point, src: &Self::Point) {
		dst.copy_from(src);
	}

	#[inline]
	fn copy_tangent(&self, dst: &mut Self::TangentVector, src: &Self::TangentVector) {
		dst.copy_from(src);
	}

	fn allocate_point(&self) -> Self::Point {
		VectorOps::zeros(self.ambient_dim)
	}

	fn allocate_tangent(&self) -> Self::TangentVector {
		VectorOps::zeros(self.ambient_dim)
	}
}
