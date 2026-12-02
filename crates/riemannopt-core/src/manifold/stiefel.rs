//! # Stiefel manifold St(n, p)
//!
//! St(n, p) = {X ∈ ℝⁿˣᵖ : XᵀX = Iₚ}, the matrices with orthonormal columns,
//! as a Riemannian submanifold of ℝⁿˣᵖ with the Frobenius inner product
//! (the *embedded* metric).
//!
//! | Object | Formula |
//! |---|---|
//! | Dimension | np − p(p+1)/2 |
//! | Tangent space | T_X St = {Z : XᵀZ + ZᵀX = 0} |
//! | Projection | P_X(Z) = Z − X sym(XᵀZ) |
//! | Retraction | R_X(Z) = qf(X + Z), Q factor with positive diag(R) |
//! | Inverse retraction | R⁻¹_X(Y) = YR − X with R upper triangular, (XᵀY)R + Rᵀ(XᵀY)ᵀ = 2I |
//! | Vector transport | τ_{X→Y}(Z) = P_Y(Z) |
//! | Hessian | Hess f(X)\[Z\] = P_X(∇²f(X)\[Z\] − Z sym(Xᵀ∇f(X))) |
//!
//! References: Absil, Mahony & Sepulchre, *Optimization Algorithms on Matrix
//! Manifolds* (2008), §3.3 and §5.5; Kaneko, Fiori & Tanaka, "Empirical
//! arithmetic averaging over the compact Stiefel manifold", IEEE TSP (2013),
//! Algorithm 1, for the inverse of the QR retraction.

use num_traits::Float;
use std::fmt::{self, Debug};
use std::marker::PhantomData;

use crate::{
	linalg::{DecompositionOps, LinAlgBackend, MatrixOps, MatrixView, VectorOps, VectorView},
	manifold::{Manifold, utils},
	types::Scalar,
};

/// The Stiefel manifold St(n, p) = {X ∈ ℝⁿˣᵖ : XᵀX = Iₚ}.
#[derive(Clone)]
pub struct Stiefel<T: Scalar = f64, B: LinAlgBackend<T> = crate::linalg::DefaultBackend> {
	n: usize,
	p: usize,
	_phantom: PhantomData<(T, B)>,
}

impl<T: Scalar, B: LinAlgBackend<T>> Debug for Stiefel<T, B> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Stiefel St({}, {})", self.n, self.p)
	}
}

impl<T: Scalar, B: LinAlgBackend<T>> Stiefel<T, B> {
	/// Creates St(n, p).
	///
	/// # Panics
	///
	/// Panics unless 1 ≤ p ≤ n.
	pub fn new(n: usize, p: usize) -> Self {
		assert!(p > 0, "Stiefel manifold requires p ≥ 1");
		assert!(n >= p, "Stiefel manifold St(n,p) requires n ≥ p");
		Self {
			n,
			p,
			_phantom: PhantomData,
		}
	}

	/// Number of rows n.
	pub const fn rows(&self) -> usize {
		self.n
	}

	/// Number of columns p.
	pub const fn cols(&self) -> usize {
		self.p
	}
}

/// Turns the Q factor of a thin QR decomposition into qf(·), the Q factor
/// whose R has a positive diagonal, by flipping the sign of column j of Q
/// whenever R_jj < 0. This makes the QR retraction a smooth map.
pub(crate) fn fix_qr_signs<T: Scalar, M: MatrixOps<T>>(q: &mut M, r: &M) {
	for j in 0..q.ncols().min(r.ncols()) {
		if r.get(j, j) < T::zero() {
			for val in q.column_as_mut_slice(j) {
				*val = -*val;
			}
		}
	}
}

/// Pre-allocated buffers for Stiefel operations.
pub struct StiefelWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	/// p×p buffer: R factor of the QR retraction, XᵀZ products.
	pub pp_mat: B::Matrix,
	/// p×p buffer: R factor of the inverse retraction.
	pub pp_mat2: B::Matrix,
	/// p×p buffer: LU scratch of the inverse retraction.
	pub pp_lu: B::Matrix,
	/// p-vector: right-hand sides of the inverse retraction.
	pub p_vec: B::Vector,
	/// n×p buffer: input of the QR retraction (destroyed).
	pub np_mat: B::Matrix,
	/// Householder factor buffer (block size × p).
	pub qr_h: B::Matrix,
	/// Scratch memory of the QR decomposition.
	pub decomp_scratch: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
}

impl<T, B> Stiefel<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// `vector ← vector − X sym(Xᵀ vector)`, in place.
	fn project_in_place(
		&self,
		point: &B::Matrix,
		vector: &mut B::Matrix,
		ws: &mut StiefelWorkspace<T, B>,
	) {
		ws.pp_mat
			.gemm_at(T::one(), point.as_view(), vector.as_view(), T::zero());
		utils::symmetrize_in_place(&mut ws.pp_mat, self.p);
		vector.gemm(-T::one(), point.as_view(), ws.pp_mat.as_view(), T::one());
	}
}

impl<T, B> Manifold<T> for Stiefel<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Point = B::Matrix;
	type TangentVector = B::Matrix;
	type Workspace = StiefelWorkspace<T, B>;

	fn create_workspace(&self, _proto_point: &Self::Point) -> Self::Workspace {
		let (block, k) = B::Matrix::qr_h_factor_shape(self.n, self.p);
		StiefelWorkspace {
			pp_mat: B::Matrix::zeros(self.p, self.p),
			pp_mat2: B::Matrix::zeros(self.p, self.p),
			pp_lu: B::Matrix::zeros(self.p, self.p),
			p_vec: B::Vector::zeros(self.p),
			np_mat: B::Matrix::zeros(self.n, self.p),
			qr_h: B::Matrix::zeros(block, k),
			decomp_scratch: B::Matrix::create_qr_scratch(self.n, self.p),
		}
	}

	fn name(&self) -> &'static str {
		"Stiefel"
	}

	fn dimension(&self) -> usize {
		self.n * self.p - self.p * (self.p + 1) / 2
	}

	/// ‖XᵀX − I‖_F ≤ tol. Cold path: allocates.
	fn is_point_on_manifold(&self, point: &Self::Point, tol: T) -> bool {
		if point.nrows() != self.n || point.ncols() != self.p {
			return false;
		}
		let mut xtx = B::Matrix::zeros(self.p, self.p);
		xtx.gemm_at(T::one(), point.as_view(), point.as_view(), T::zero());
		for i in 0..self.p {
			*xtx.get_mut(i, i) -= T::one();
		}
		xtx.norm() <= tol
	}

	/// ‖XᵀZ + ZᵀX‖_F ≤ tol. Cold path: allocates.
	fn is_vector_in_tangent_space(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		tol: T,
	) -> bool {
		if vector.nrows() != self.n || vector.ncols() != self.p {
			return false;
		}
		let mut xtz = B::Matrix::zeros(self.p, self.p);
		xtz.gemm_at(T::one(), point.as_view(), vector.as_view(), T::zero());
		let mut sym = xtz.clone();
		sym.add_transpose_of(T::one(), &xtz);
		sym.norm() <= tol
	}

	/// Closest point in Frobenius norm: the polar factor UVᵀ of X = UΣVᵀ.
	/// Cold path: allocates.
	fn project_point(&self, point: &Self::Point, result: &mut Self::Point) {
		let mut u = B::Matrix::zeros(self.n, self.p);
		let mut s = B::Vector::zeros(self.p);
		let mut vt = B::Matrix::zeros(self.p, self.p);
		point.svd(
			&mut u,
			&mut s,
			&mut vt,
			&mut B::Matrix::create_svd_scratch(self.n, self.p),
		);
		result.gemm(T::one(), u.as_view(), vt.as_view(), T::zero());
	}

	/// P_X(Z) = Z − X sym(XᵀZ).
	#[inline]
	fn project_tangent(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		result.copy_from(vector);
		self.project_in_place(point, result, ws);
	}

	#[inline]
	fn inner_product(
		&self,
		_point: &Self::Point,
		u: &Self::TangentVector,
		v: &Self::TangentVector,
		_ws: &mut Self::Workspace,
	) -> T {
		u.frobenius_dot(v)
	}

	#[inline]
	fn norm(
		&self,
		_point: &Self::Point,
		vector: &Self::TangentVector,
		_ws: &mut Self::Workspace,
	) -> T {
		vector.norm()
	}

	/// QR retraction R_X(Z) = qf(X + Z). Zero allocation.
	#[inline]
	fn retract(
		&self,
		point: &Self::Point,
		tangent: &Self::TangentVector,
		result: &mut Self::Point,
		ws: &mut Self::Workspace,
	) {
		ws.np_mat.copy_from(point);
		ws.np_mat.add_assign(tangent);
		ws.np_mat
			.qr(result, &mut ws.pp_mat, &mut ws.qr_h, &mut ws.decomp_scratch);
		fix_qr_signs(result, &ws.pp_mat);
	}

	/// Exact inverse of the QR retraction (Kaneko, Fiori & Tanaka, 2013).
	///
	/// Y = qf(X + Z) means X + Z = YR with R upper triangular. Multiplying
	/// by Xᵀ and using XᵀZ + ZᵀX = 0 gives (XᵀY)R + Rᵀ(XᵀY)ᵀ = 2I, which is
	/// solved column by column: column j of R solves a (j+1)×(j+1) system
	/// with the leading block of XᵀY. Then Z = YR − X. O(np² + p⁴), zero
	/// allocation.
	///
	/// # Panics
	///
	/// Panics in debug builds if a leading block of XᵀY is singular, i.e.
	/// if Y is not in the image of R_X.
	fn inverse_retract(
		&self,
		point: &Self::Point,
		other: &Self::Point,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		let p = self.p;
		// A = XᵀY in pp_mat, R in pp_mat2.
		ws.pp_mat
			.gemm_at(T::one(), point.as_view(), other.as_view(), T::zero());
		ws.pp_mat2.fill(T::zero());
		for j in 0..p {
			// rhs = (2I)[..=j, j] with its last entry halved, minus
			// R[..j, ..j]ᵀ A[j, ..j]ᵀ on the first j entries.
			for i in 0..j {
				let mut s = T::zero();
				for k in 0..j {
					s += ws.pp_mat2.get(k, i) * ws.pp_mat.get(j, k);
				}
				*ws.p_vec.get_mut(i) = -s;
			}
			*ws.p_vec.get_mut(j) = T::one();
			let solved =
				utils::solve_leading_block(&ws.pp_mat, j + 1, &mut ws.pp_lu, &mut ws.p_vec);
			debug_assert!(
				solved,
				"inverse_retract: Y is not in the image of the QR retraction at X"
			);
			for i in 0..=j {
				*ws.pp_mat2.get_mut(i, j) = ws.p_vec.get(i);
			}
		}
		result.gemm(T::one(), other.as_view(), ws.pp_mat2.as_view(), T::zero());
		result.sub_assign(point);
	}

	#[inline]
	fn euclidean_to_riemannian_gradient(
		&self,
		point: &Self::Point,
		euclidean_grad: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		self.project_tangent(point, euclidean_grad, result, ws);
	}

	/// Hess f(X)\[Z\] = P_X(∇²f(X)\[Z\] − Z sym(Xᵀ∇f(X))).
	///
	/// Z sym(XᵀG) is not tangent in general, so the projection must be
	/// applied to the whole expression (Absil et al., 2008, §5.5.4).
	#[inline]
	fn euclidean_to_riemannian_hessian(
		&self,
		point: &Self::Point,
		euclidean_grad: &Self::TangentVector,
		euclidean_hvp: &Self::TangentVector,
		tangent_vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		ws.pp_mat.gemm_at(
			T::one(),
			point.as_view(),
			euclidean_grad.as_view(),
			T::zero(),
		);
		utils::symmetrize_in_place(&mut ws.pp_mat, self.p);
		result.copy_from(euclidean_hvp);
		result.gemm(
			-T::one(),
			tangent_vector.as_view(),
			ws.pp_mat.as_view(),
			T::one(),
		);
		self.project_in_place(point, result, ws);
	}

	/// Vector transport by projection, τ_{X→Y}(Z) = P_Y(Z). This is not
	/// the parallel transport of the embedded metric, but a valid vector
	/// transport for every retraction.
	#[inline]
	fn vector_transport(
		&self,
		_from: &Self::Point,
		to: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		self.project_tangent(to, vector, result, ws);
	}

	/// Haar-distributed point: qf of a standard Gaussian matrix.
	fn random_point<R: rand::Rng + ?Sized>(&self, rng: &mut R, result: &mut Self::Point) {
		let mut ws = self.create_workspace(result);
		utils::fill_normal_matrix(&mut ws.np_mat, rng);
		ws.np_mat
			.qr(result, &mut ws.pp_mat, &mut ws.qr_h, &mut ws.decomp_scratch);
		fix_qr_signs(result, &ws.pp_mat);
	}

	fn random_tangent<R: rand::Rng + ?Sized>(
		&self,
		point: &Self::Point,
		rng: &mut R,
		result: &mut Self::TangentVector,
	) {
		let mut ws = self.create_workspace(point);
		utils::fill_normal_matrix(result, rng);
		self.project_in_place(point, result, &mut ws);
		let norm = result.norm();
		result.scale_mut(T::one() / norm);
	}

	/// Chordal distance ‖X − Y‖_F, a first-order approximation of the
	/// geodesic distance (which has no closed form for the embedded metric).
	///
	/// ‖X − Y‖²_F = 2p − 2⟨X, Y⟩_F for points of St(n, p).
	fn distance(&self, x: &Self::Point, y: &Self::Point) -> T {
		let two = <T as Scalar>::from_f64(2.0);
		let p = <T as crate::linalg::RealScalar>::from_usize(self.p);
		Float::sqrt(Float::max(T::zero(), two * (p - x.frobenius_dot(y))))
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
