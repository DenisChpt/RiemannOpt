//! # Hyperbolic space ℍⁿ, Poincaré ball model
//!
//! For a curvature K = −c < 0, the Poincaré ball is
//! 𝔹ⁿ_c = {x ∈ ℝⁿ : c‖x‖² < 1} with the conformal metric
//!
//! ```text
//! g_x = λ_x² ⟨·, ·⟩,   λ_x = 2 / (1 − c‖x‖²).
//! ```
//!
//! It is an open subset of ℝⁿ, so T_x 𝔹 = ℝⁿ and no projection is needed.
//! The operations are expressed with the Möbius addition
//!
//! ```text
//! x ⊕ y = ((1 + 2c⟨x,y⟩ + c‖y‖²) x + (1 − c‖x‖²) y) / (1 + 2c⟨x,y⟩ + c²‖x‖²‖y‖²)
//! ```
//!
//! | Object | Formula |
//! |---|---|
//! | Riemannian gradient | ∇f / λ_x² |
//! | Hessian | ∇²f\[ξ\]/λ_x² + (c/λ_x)(⟨x,∇f⟩ξ − ⟨x,ξ⟩∇f − ⟨ξ,∇f⟩x) |
//! | Retraction = exponential map | x ⊕ (tanh(√c λ_x ‖v‖/2) v / (√c‖v‖)) |
//! | Inverse retraction = logarithm | (2/(√c λ_x)) artanh(√c‖w‖) w/‖w‖, w = (−x) ⊕ y |
//! | Vector transport = parallel transport | (λ_x/λ_y) gyr\[y, −x\] v |
//! | Distance | (2/√c) artanh(√c ‖(−x) ⊕ y‖) |
//!
//! References: Ganea, Bécigneul & Hofmann, "Hyperbolic neural networks",
//! NeurIPS (2018), §2; Ungar, *A Gyrovector Space Approach to Hyperbolic
//! Geometry* (2008); Manopt's `poincareballfactory` (c = 1). The Hessian
//! follows from the Christoffel symbols of a conformal metric e^{2ω}δ with
//! ∇ω = cλ_x x.

use num_traits::Float;
use std::fmt::{self, Debug};
use std::marker::PhantomData;

use crate::{
	linalg::{LinAlgBackend, VectorOps, VectorView},
	manifold::{Manifold, utils},
	types::Scalar,
};

/// Hyperbolic space ℍⁿ of curvature −c in the Poincaré ball model.
#[derive(Clone)]
pub struct Hyperbolic<T: Scalar = f64, B: LinAlgBackend<T> = crate::linalg::DefaultBackend> {
	n: usize,
	/// c = −K > 0.
	c: T,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> Debug for Hyperbolic<T, B> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(
			f,
			"Hyperbolic ℍ^{} (Poincaré ball, K = −{})",
			self.n, self.c
		)
	}
}

impl<T: Scalar, B: LinAlgBackend<T>> Hyperbolic<T, B> {
	/// Creates ℍⁿ with curvature −1 (the unit ball).
	///
	/// # Panics
	///
	/// Panics if n = 0.
	pub fn new(n: usize) -> Self {
		Self::with_curvature(n, -T::one())
	}

	/// Creates ℍⁿ with the given curvature K < 0, i.e. the ball of radius
	/// 1/√(−K).
	///
	/// # Panics
	///
	/// Panics if n = 0 or K ≥ 0.
	pub fn with_curvature(n: usize, curvature: T) -> Self {
		assert!(n > 0, "Hyperbolic manifold requires dimension n ≥ 1");
		assert!(
			curvature < T::zero(),
			"hyperbolic space has negative curvature"
		);
		Self {
			n,
			c: -curvature,
			_phantom: PhantomData,
		}
	}

	/// The sectional curvature K = −c.
	pub fn curvature(&self) -> T {
		-self.c
	}
}

impl<T, B> Hyperbolic<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// Conformal factor λ_x = 2 / (1 − c‖x‖²).
	#[inline]
	pub fn conformal_factor(&self, x: &B::Vector) -> T {
		<T as Scalar>::from_f64(2.0) / (T::one() - self.c * x.norm_squared())
	}

	/// Möbius addition `result ← x ⊕ y`.
	pub fn mobius_add(&self, x: &B::Vector, y: &B::Vector, result: &mut B::Vector) {
		let c = self.c;
		let two = <T as Scalar>::from_f64(2.0);
		let xy = x.dot(y);
		let (x2, y2) = (x.norm_squared(), y.norm_squared());
		let denom = T::one() + two * c * xy + c * c * x2 * y2;
		result.copy_from(x);
		result.scale_mut((T::one() + two * c * xy + c * y2) / denom);
		result.axpy((T::one() - c * x2) / denom, y, T::one());
	}

	/// `result ← (−x) ⊕ y`, the Möbius difference.
	fn mobius_sub_from(&self, x: &B::Vector, y: &B::Vector, result: &mut B::Vector) {
		let c = self.c;
		let two = <T as Scalar>::from_f64(2.0);
		let xy = -x.dot(y);
		let (x2, y2) = (x.norm_squared(), y.norm_squared());
		let denom = T::one() + two * c * xy + c * c * x2 * y2;
		result.copy_from(x);
		result.scale_mut(-(T::one() + two * c * xy + c * y2) / denom);
		result.axpy((T::one() - c * x2) / denom, y, T::one());
	}

	/// `result ← gyr[u, v] w`, the gyration (a rotation, linear in w), in
	/// the closed form of geoopt's `_gyration`:
	/// gyr\[u, v\]w = w + 2(a u + b v)/d with
	/// a = −c²⟨u,w⟩‖v‖² + c⟨v,w⟩ + 2c²⟨u,v⟩⟨v,w⟩, b = −c²⟨v,w⟩‖u‖² − c⟨u,w⟩,
	/// d = 1 + 2c⟨u,v⟩ + c²‖u‖²‖v‖².
	fn gyration(&self, u: &B::Vector, v: &B::Vector, w: &B::Vector, result: &mut B::Vector) {
		let c = self.c;
		let two = <T as Scalar>::from_f64(2.0);
		let (u2, v2, uv, uw, vw) = (
			u.norm_squared(),
			v.norm_squared(),
			u.dot(v),
			u.dot(w),
			v.dot(w),
		);
		let a = -c * c * uw * v2 + c * vw + two * c * c * uv * vw;
		let b = -c * c * vw * u2 - c * uw;
		let d = T::one() + two * c * uv + c * c * u2 * v2;
		result.copy_from(w);
		result.axpy(two * a / d, u, T::one());
		result.axpy(two * b / d, v, T::one());
	}

	/// artanh(t)/t, with its Taylor expansion 1 + t²/3 for small t.
	#[inline]
	fn artanh_over(t: T) -> T {
		if t < T::SMALL_ANGLE_THRESHOLD {
			T::one() + t * t / <T as Scalar>::from_f64(3.0)
		} else {
			Float::atanh(t) / t
		}
	}

	/// tanh(t)/t, with its Taylor expansion 1 − t²/3 for small t.
	#[inline]
	fn tanh_over(t: T) -> T {
		if t < T::SMALL_ANGLE_THRESHOLD {
			T::one() - t * t / <T as Scalar>::from_f64(3.0)
		} else {
			Float::tanh(t) / t
		}
	}

	/// Euclidean gradient ∇_x d(x, y) of the geodesic distance, from
	/// d = (1/√c) arcosh(γ), γ = 1 + 2cδ/(αβ), α = 1 − c‖x‖², β = 1 − c‖y‖²,
	/// δ = ‖x − y‖²:
	/// ∇_x d = 4√c/(αβ √(γ² − 1)) · ((x − y) + (cδ/α) x).
	///
	/// d is not differentiable at x = y; the gradient is then set to zero.
	pub fn distance_euclidean_gradient(
		&self,
		x: &B::Vector,
		y: &B::Vector,
		result: &mut B::Vector,
	) {
		let c = self.c;
		let alpha = T::one() - c * x.norm_squared();
		let beta = T::one() - c * y.norm_squared();
		result.copy_from(x);
		result.sub_assign(y);
		let delta = result.norm_squared();
		if delta == T::zero() {
			return;
		}
		// γ² − 1 = (γ − 1)(γ + 1) with γ − 1 = 2cδ/(αβ) computed exactly.
		let gm1 = <T as Scalar>::from_f64(2.0) * c * delta / (alpha * beta);
		let root = Float::sqrt(gm1 * (gm1 + <T as Scalar>::from_f64(2.0)));
		let scale = <T as Scalar>::from_f64(4.0) * Float::sqrt(c) / (alpha * beta * root);
		result.axpy(c * delta / alpha, x, T::one());
		result.scale_mut(scale);
	}
}

impl<T, B> Manifold<T> for Hyperbolic<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Point = B::Vector;
	type TangentVector = B::Vector;
	type Workspace = B::Vector;

	/// One n-vector of scratch for the Möbius operations.
	fn create_workspace(&self, _proto_point: &Self::Point) -> Self::Workspace {
		B::Vector::zeros(self.n)
	}

	fn name(&self) -> &'static str {
		"Hyperbolic"
	}

	fn dimension(&self) -> usize {
		self.n
	}

	/// c‖x‖² ≤ 1 − tol.
	fn is_point_on_manifold(&self, point: &Self::Point, tol: T) -> bool {
		VectorView::len(point) == self.n && self.c * point.norm_squared() <= T::one() - tol
	}

	/// Every vector of ℝⁿ is tangent.
	fn is_vector_in_tangent_space(
		&self,
		_point: &Self::Point,
		vector: &Self::TangentVector,
		_tol: T,
	) -> bool {
		VectorView::len(vector) == self.n
	}

	/// Radial projection into the ball of radius (1 − √ε)/√c when outside it.
	fn project_point(&self, point: &Self::Point, result: &mut Self::Point) {
		let max_norm = (T::one() - Float::sqrt(T::EPSILON)) / Float::sqrt(self.c);
		let norm = point.norm();
		result.copy_from(point);
		if norm > max_norm {
			result.scale_mut(max_norm / norm);
		}
	}

	#[inline]
	fn project_tangent(
		&self,
		_point: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut B::Vector,
	) {
		result.copy_from(vector);
	}

	/// g_x(u, v) = λ_x² ⟨u, v⟩.
	#[inline]
	fn inner_product(
		&self,
		point: &Self::Point,
		u: &Self::TangentVector,
		v: &Self::TangentVector,
		_ws: &mut B::Vector,
	) -> T {
		let lambda = self.conformal_factor(point);
		lambda * lambda * u.dot(v)
	}

	#[inline]
	fn norm(&self, point: &Self::Point, vector: &Self::TangentVector, _ws: &mut B::Vector) -> T {
		self.conformal_factor(point) * vector.norm()
	}

	/// Exponential map Exp_x(v) = x ⊕ (tanh(√c λ_x‖v‖/2) v / (√c‖v‖)).
	fn retract(
		&self,
		point: &Self::Point,
		tangent: &Self::TangentVector,
		result: &mut Self::Point,
		ws: &mut B::Vector,
	) {
		let sqrt_c = Float::sqrt(self.c);
		let t =
			sqrt_c * self.conformal_factor(point) * tangent.norm() / <T as Scalar>::from_f64(2.0);
		// tanh(t) v/(√c‖v‖) = (λ_x/2) · (tanh(t)/t) · v
		ws.copy_from(tangent);
		ws.scale_mut(
			self.conformal_factor(point) / <T as Scalar>::from_f64(2.0) * Self::tanh_over(t),
		);
		self.mobius_add(point, ws, result);
	}

	/// Logarithm Log_x(y) = (2/(√c λ_x)) artanh(√c‖w‖) w/‖w‖, w = (−x) ⊕ y,
	/// the exact inverse of [`retract`](Self::retract).
	fn inverse_retract(
		&self,
		point: &Self::Point,
		other: &Self::Point,
		result: &mut Self::TangentVector,
		_ws: &mut B::Vector,
	) {
		self.mobius_sub_from(point, other, result);
		let t = Float::sqrt(self.c) * result.norm();
		// (2/(√c λ_x)) artanh(t) /‖w‖ = (2/λ_x) · artanh(t)/t
		result.scale_mut(
			<T as Scalar>::from_f64(2.0) / self.conformal_factor(point) * Self::artanh_over(t),
		);
	}

	/// grad f(x) = ∇f(x) / λ_x².
	#[inline]
	fn euclidean_to_riemannian_gradient(
		&self,
		point: &Self::Point,
		egrad: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut B::Vector,
	) {
		let lambda = self.conformal_factor(point);
		result.copy_from(egrad);
		result.scale_mut((lambda * lambda).recip());
	}

	/// Hess f(x)\[ξ\] = ∇²f\[ξ\]/λ² + (c/λ)(⟨x,G⟩ξ − ⟨x,ξ⟩G − ⟨ξ,G⟩x).
	fn euclidean_to_riemannian_hessian(
		&self,
		point: &Self::Point,
		euclidean_grad: &Self::TangentVector,
		euclidean_hvp: &Self::TangentVector,
		tangent_vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut B::Vector,
	) {
		let lambda = self.conformal_factor(point);
		let k = self.c / lambda;
		result.copy_from(euclidean_hvp);
		result.scale_mut((lambda * lambda).recip());
		result.axpy(k * point.dot(euclidean_grad), tangent_vector, T::one());
		result.axpy(-k * point.dot(tangent_vector), euclidean_grad, T::one());
		result.axpy(-k * tangent_vector.dot(euclidean_grad), point, T::one());
	}

	/// Exact parallel transport along the geodesic from x to y,
	/// P_{x→y}(v) = (λ_x/λ_y) gyr\[y, −x\] v (Ganea et al., 2018).
	fn vector_transport(
		&self,
		from: &Self::Point,
		to: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut B::Vector,
	) {
		ws.copy_from(from);
		ws.scale_mut(-T::one());
		self.gyration(to, ws, vector, result);
		result.scale_mut(self.conformal_factor(from) / self.conformal_factor(to));
	}

	/// Exp_0(v) for v ~ N(0, I/4): points at hyperbolic distance of order
	/// √n/2 from the origin, away from the boundary.
	fn random_point<R: rand::Rng + ?Sized>(&self, rng: &mut R, result: &mut Self::Point) {
		let mut v = B::Vector::zeros(self.n);
		utils::fill_normal_vector(&mut v, rng);
		v.scale_mut(<T as Scalar>::from_f64(0.25));
		let origin = B::Vector::zeros(self.n);
		let mut ws = self.create_workspace(&origin);
		self.retract(&origin, &v, result, &mut ws);
	}

	fn random_tangent<R: rand::Rng + ?Sized>(
		&self,
		point: &Self::Point,
		rng: &mut R,
		result: &mut Self::TangentVector,
	) {
		utils::fill_normal_vector(result, rng);
		let norm = self.conformal_factor(point) * result.norm();
		result.scale_mut(norm.recip());
	}

	/// d(x, y) = (1/√c) arcosh(1 + 2cδ/(αβ)), δ = ‖x − y‖², α = 1 − c‖x‖²,
	/// β = 1 − c‖y‖², which equals (2/√c) artanh(√c ‖(−x) ⊕ y‖). With δ
	/// summed entry by entry and arcosh(1 + z) evaluated through ln_1p, it
	/// keeps its relative accuracy for close points, and allocates nothing.
	fn distance(&self, x: &Self::Point, y: &Self::Point) -> T {
		let c = self.c;
		let alpha = T::one() - c * x.norm_squared();
		let beta = T::one() - c * y.norm_squared();
		// δ = ‖x − y‖² entry by entry: ‖x‖² + ‖y‖² − 2xᵀy cancels for close
		// points.
		let delta = VectorView::iter(x)
			.zip(VectorView::iter(y))
			.fold(T::zero(), |sum, (a, b)| sum + (a - b) * (a - b));
		// arcosh(1 + z) = ln(1 + z + √(z(z + 2))), exact for small z.
		let z = <T as Scalar>::from_f64(2.0) * c * delta / (alpha * beta);
		let two = <T as Scalar>::from_f64(2.0);
		Float::ln_1p(z + Float::sqrt(z * (z + two))) / Float::sqrt(c)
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
		B::Vector::zeros(self.n)
	}

	fn allocate_tangent(&self) -> Self::TangentVector {
		B::Vector::zeros(self.n)
	}
}

#[cfg(all(test, feature = "faer-backend"))]
mod tests {
	use super::*;
	use crate::linalg::FaerBackend;
	use rand::SeedableRng;

	type H = Hyperbolic<f64, FaerBackend>;

	fn sample(h: &H, seed: u64) -> (faer::Col<f64>, faer::Col<f64>, faer::Col<f64>) {
		let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
		let (mut x, mut y, mut v) = (h.allocate_point(), h.allocate_point(), h.allocate_tangent());
		h.random_point(&mut rng, &mut x);
		h.random_point(&mut rng, &mut y);
		h.random_tangent(&x, &mut rng, &mut v);
		(x, y, v)
	}

	/// The parallel transport is an isometry and maps the direction of the
	/// geodesic from x to y onto its direction at y: P(Log_x y) = −Log_y x.
	#[test]
	fn parallel_transport_is_isometric_and_follows_the_geodesic() {
		for c in [1.0, 0.3, 2.5] {
			let h = H::with_curvature(4, -c);
			let (x, y, v) = sample(&h, 7);
			let mut ws = h.create_workspace(&x);
			let mut pv = h.allocate_tangent();
			h.vector_transport(&x, &y, &v, &mut pv, &mut ws);
			assert!((h.norm(&y, &pv, &mut ws) - h.norm(&x, &v, &mut ws)).abs() < 1e-12);

			let (mut log_xy, mut log_yx, mut moved) = (
				h.allocate_tangent(),
				h.allocate_tangent(),
				h.allocate_tangent(),
			);
			h.inverse_retract(&x, &y, &mut log_xy, &mut ws);
			h.inverse_retract(&y, &x, &mut log_yx, &mut ws);
			h.vector_transport(&x, &y, &log_xy, &mut moved, &mut ws);
			moved.add_assign(&log_yx);
			assert!(
				moved.norm() < 1e-10 * log_yx.norm(),
				"c = {c}: P(Log_x y) ≠ −Log_y x"
			);
		}
	}

	/// ‖Log_x y‖_x is the geodesic distance.
	#[test]
	fn logarithm_has_the_distance_as_norm() {
		for c in [1.0, 0.3] {
			let h = H::with_curvature(3, -c);
			let (x, y, _) = sample(&h, 3);
			let mut ws = h.create_workspace(&x);
			let mut log = h.allocate_tangent();
			h.inverse_retract(&x, &y, &mut log, &mut ws);
			assert!((h.norm(&x, &log, &mut ws) - h.distance(&x, &y)).abs() < 1e-12);
		}
	}

	#[test]
	fn distance_gradient_matches_finite_differences() {
		let h = H::with_curvature(3, -0.7);
		let (x, y, v) = sample(&h, 11);
		let mut grad = h.allocate_tangent();
		h.distance_euclidean_gradient(&x, &y, &mut grad);
		let step = 1e-6;
		let shifted = |s: f64| {
			let mut z = x.clone();
			z.axpy(s, &v, 1.0);
			h.distance(&z, &y)
		};
		let fd = (shifted(step) - shifted(-step)) / (2.0 * step);
		assert!((fd - grad.dot(&v)).abs() < 1e-8);
	}
}
