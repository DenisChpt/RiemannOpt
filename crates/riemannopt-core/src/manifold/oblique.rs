//! # Oblique manifold OB(n, p)
//!
//! OB(n, p) = {X ∈ ℝⁿˣᵖ : ‖x_j‖₂ = 1 for every column x_j}, the product of
//! p unit spheres S^{n-1}, as a Riemannian submanifold of ℝⁿˣᵖ.
//!
//! Every operation is the [`Sphere`](super::Sphere) operation applied
//! column by column:
//!
//! | Object | Column j of the result |
//! |---|---|
//! | Projection | v_j − (x_jᵀv_j) x_j |
//! | Retraction | (x_j + v_j) / ‖x_j + v_j‖ |
//! | Inverse retraction | y_j / (x_jᵀy_j) − x_j |
//! | Parallel transport | v_j − (y_jᵀv_j)/(1 + x_jᵀy_j) · (x_j + y_j) |
//! | Hessian | P(ehess)_j − (x_jᵀ∇f_j) ξ_j |
//! | Distance | (Σ_j θ_j²)^{1/2}, θ_j = 2·atan2(‖x_j − y_j‖, ‖x_j + y_j‖) |
//!
//! Reductions use the backend's SIMD inner products; element-wise updates
//! run on contiguous column slices.

use num_traits::Float;
use std::fmt::{self, Debug};
use std::marker::PhantomData;

use crate::{
	linalg::{LinAlgBackend, MatrixOps, MatrixView, VectorView},
	manifold::{Manifold, utils},
	types::Scalar,
};

/// The oblique manifold OB(n, p) of n×p matrices with unit-norm columns.
#[derive(Clone)]
pub struct Oblique<T: Scalar = f64, B: LinAlgBackend<T> = crate::linalg::DefaultBackend> {
	n: usize,
	p: usize,
	_phantom: PhantomData<(T, B)>,
}

impl<T: Scalar, B: LinAlgBackend<T>> Debug for Oblique<T, B> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Oblique OB({}, {})", self.n, self.p)
	}
}

impl<T: Scalar, B: LinAlgBackend<T>> Oblique<T, B> {
	/// Creates OB(n, p).
	///
	/// # Panics
	///
	/// Panics unless n ≥ 2 and p ≥ 1 (S⁰ is not connected).
	pub fn new(n: usize, p: usize) -> Self {
		assert!(
			n >= 2 && p >= 1,
			"Oblique manifold requires n ≥ 2 and p ≥ 1"
		);
		Self {
			n,
			p,
			_phantom: PhantomData,
		}
	}
}

/// `out[i] = a[i] + alpha · b[i]` on column slices.
#[inline]
fn axpy_into<T: Scalar>(out: &mut [T], a: &[T], alpha: T, b: &[T]) {
	for ((o, &ai), &bi) in out.iter_mut().zip(a).zip(b) {
		*o = ai + alpha * bi;
	}
}

/// Normalises every column of `m` in place.
fn normalize_columns<T: Scalar + Float, M: MatrixOps<T>>(m: &mut M) {
	for j in 0..m.ncols() {
		let inv = m.column(j).norm().recip();
		for v in m.column_as_mut_slice(j) {
			*v *= inv;
		}
	}
}

impl<T, B> Manifold<T> for Oblique<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Point = B::Matrix;
	type TangentVector = B::Matrix;
	type Workspace = ();

	#[inline]
	fn create_workspace(&self, _proto_point: &Self::Point) -> Self::Workspace {}

	fn name(&self) -> &'static str {
		"Oblique"
	}

	fn dimension(&self) -> usize {
		self.p * (self.n - 1)
	}

	fn is_point_on_manifold(&self, point: &Self::Point, tol: T) -> bool {
		point.nrows() == self.n
			&& point.ncols() == self.p
			&& (0..self.p).all(|j| Float::abs(point.column(j).norm_squared() - T::one()) <= tol)
	}

	fn is_vector_in_tangent_space(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		tol: T,
	) -> bool {
		vector.nrows() == self.n
			&& vector.ncols() == self.p
			&& (0..self.p).all(|j| Float::abs(point.column_dot(j, vector, j)) <= tol)
	}

	/// Normalises every column; the (non-unique) projection of a zero
	/// column is e₁.
	fn project_point(&self, point: &Self::Point, result: &mut Self::Point) {
		for j in 0..self.p {
			let norm = point.column(j).norm();
			let out = result.column_as_mut_slice(j);
			if norm > T::EPSILON {
				for (o, &x) in out.iter_mut().zip(point.column_as_slice(j)) {
					*o = x / norm;
				}
			} else {
				out.fill(T::zero());
				out[0] = T::one();
			}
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
		for j in 0..self.p {
			let inner = point.column_dot(j, vector, j);
			axpy_into(
				result.column_as_mut_slice(j),
				vector.column_as_slice(j),
				-inner,
				point.column_as_slice(j),
			);
		}
	}

	#[inline]
	fn inner_product(
		&self,
		_point: &Self::Point,
		u: &Self::TangentVector,
		v: &Self::TangentVector,
		_ws: &mut (),
	) -> T {
		u.frobenius_dot(v)
	}

	#[inline]
	fn norm(&self, _point: &Self::Point, vector: &Self::TangentVector, _ws: &mut ()) -> T {
		vector.norm()
	}

	/// Column-wise metric projection retraction (second order).
	#[inline]
	fn retract(
		&self,
		point: &Self::Point,
		tangent: &Self::TangentVector,
		result: &mut Self::Point,
		_ws: &mut (),
	) {
		for j in 0..self.p {
			axpy_into(
				result.column_as_mut_slice(j),
				point.column_as_slice(j),
				T::one(),
				tangent.column_as_slice(j),
			);
		}
		normalize_columns(result);
	}

	/// Exact inverse of [`retract`](Self::retract), defined when
	/// x_jᵀy_j > 0 for every column.
	#[inline]
	fn inverse_retract(
		&self,
		point: &Self::Point,
		other: &Self::Point,
		result: &mut Self::TangentVector,
		_ws: &mut (),
	) {
		for j in 0..self.p {
			let cos = point.column_dot(j, other, j);
			debug_assert!(
				cos > T::zero(),
				"inverse_retract: column {j} outside the image of R_x"
			);
			let inv = cos.recip();
			let out = result.column_as_mut_slice(j);
			for ((o, &y), &x) in out
				.iter_mut()
				.zip(other.column_as_slice(j))
				.zip(point.column_as_slice(j))
			{
				*o = y * inv - x;
			}
		}
	}

	#[inline]
	fn euclidean_to_riemannian_gradient(
		&self,
		point: &Self::Point,
		egrad: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut (),
	) {
		self.project_tangent(point, egrad, result, ws);
	}

	/// Column j: P_{x_j}(ehess_j) − (x_jᵀ∇f_j) ξ_j.
	#[inline]
	fn euclidean_to_riemannian_hessian(
		&self,
		point: &Self::Point,
		egrad: &Self::TangentVector,
		ehvp: &Self::TangentVector,
		xi: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut (),
	) {
		for j in 0..self.p {
			let normal_grad = point.column_dot(j, egrad, j);
			let normal_hvp = point.column_dot(j, ehvp, j);
			let out = result.column_as_mut_slice(j);
			for (((o, &h), &x), &z) in out
				.iter_mut()
				.zip(ehvp.column_as_slice(j))
				.zip(point.column_as_slice(j))
				.zip(xi.column_as_slice(j))
			{
				*o = h - normal_hvp * x - normal_grad * z;
			}
		}
	}

	/// Exact parallel transport of the product metric: the sphere transport
	/// along each column's minimising geodesic.
	#[inline]
	fn vector_transport(
		&self,
		from: &Self::Point,
		to: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut (),
	) {
		for j in 0..self.p {
			let denom = T::one() + from.column_dot(j, to, j);
			debug_assert!(
				denom > T::SMALL_ANGLE_THRESHOLD,
				"vector_transport: antipodal columns"
			);
			let scale = to.column_dot(j, vector, j) / denom;
			let out = result.column_as_mut_slice(j);
			for (((o, &v), &x), &y) in out
				.iter_mut()
				.zip(vector.column_as_slice(j))
				.zip(from.column_as_slice(j))
				.zip(to.column_as_slice(j))
			{
				*o = v - scale * (x + y);
			}
		}
	}

	/// Uniform point: every column is a normalised Gaussian vector.
	fn random_point<R: rand::Rng + ?Sized>(&self, rng: &mut R, result: &mut Self::Point) {
		utils::fill_normal_matrix(result, rng);
		normalize_columns(result);
	}

	fn random_tangent<R: rand::Rng + ?Sized>(
		&self,
		point: &Self::Point,
		rng: &mut R,
		result: &mut Self::TangentVector,
	) {
		utils::fill_normal_matrix(result, rng);
		for j in 0..self.p {
			let inner = point.column_dot(j, result, j);
			for (r, &x) in result
				.column_as_mut_slice(j)
				.iter_mut()
				.zip(point.column_as_slice(j))
			{
				*r -= inner * x;
			}
		}
		result.scale_mut(result.norm().recip());
	}

	/// Product geodesic distance (Σ_j θ_j²)^{1/2}, with each angle computed by
	/// the `atan2` formula of the sphere.
	fn distance(&self, x: &Self::Point, y: &Self::Point) -> T {
		let two = <T as Scalar>::from_f64(2.0);
		let mut sum = T::zero();
		for j in 0..self.p {
			let dot = x.column_dot(j, y, j);
			let diff = Float::sqrt(Float::max(T::zero(), two * (T::one() - dot)));
			let plus = Float::sqrt(Float::max(T::zero(), two * (T::one() + dot)));
			let theta = two * Float::atan2(diff, plus);
			sum += theta * theta;
		}
		Float::sqrt(sum)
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
		y.mat_axpy(alpha, x, T::one());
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
		B::Matrix::zeros(self.n, self.p)
	}

	fn allocate_tangent(&self) -> Self::TangentVector {
		B::Matrix::zeros(self.n, self.p)
	}
}
