//! # Grassmann manifold Gr(n, p)
//!
//! Gr(n, p) is the set of p-dimensional linear subspaces of ℝⁿ, seen as the
//! quotient St(n, p)/O(p): a subspace is represented by any Y with
//! orthonormal columns spanning it, and tangent vectors by their horizontal
//! lifts Z (YᵀZ = 0). The metric ⟨Z₁, Z₂⟩ = tr(Z₁ᵀZ₂) makes the quotient map
//! a Riemannian submersion.
//!
//! | Object | Formula |
//! |---|---|
//! | Dimension | p(n − p) |
//! | Horizontal space | {Z : YᵀZ = 0} |
//! | Projection | P_Y(Z) = Z − Y(YᵀZ) |
//! | Retraction | R_Y(Z) = span(Y + Z), represented by qf(Y + Z) |
//! | Inverse retraction | R⁻¹_Y(Ỹ) = Ỹ(YᵀỸ)⁻¹ − Y |
//! | Vector transport | τ_{Y→Ỹ}(Z) = P_Ỹ(Z) |
//! | Hessian | Hess f(Y)\[Z\] = P_Y(∇²f(Y)\[Z\]) − Z(Yᵀ∇f(Y)) |
//! | Distance | ‖θ‖₂, θ the principal angles between the subspaces |
//!
//! References: Edelman, Arias & Smith, "The geometry of algorithms with
//! orthogonality constraints", SIMAX (1998); Absil, Mahony & Sepulchre
//! (2008), §3.4 and §5.5.

use num_traits::Float;
use std::fmt::{self, Debug};
use std::marker::PhantomData;

use crate::{
	linalg::{DecompositionOps, LinAlgBackend, MatrixOps, MatrixView, VectorOps, VectorView},
	manifold::{Manifold, stiefel::fix_qr_signs, utils},
	types::Scalar,
};

/// The Grassmann manifold Gr(n, p) of p-dimensional subspaces of ℝⁿ.
#[derive(Clone)]
pub struct Grassmann<T: Scalar = f64, B: LinAlgBackend<T> = crate::linalg::DefaultBackend> {
	n: usize,
	p: usize,
	_phantom: PhantomData<(T, B)>,
}

impl<T: Scalar, B: LinAlgBackend<T>> Debug for Grassmann<T, B> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Grassmann Gr({}, {})", self.n, self.p)
	}
}

impl<T: Scalar, B: LinAlgBackend<T>> Grassmann<T, B> {
	/// Creates Gr(n, p).
	///
	/// # Panics
	///
	/// Panics unless 0 < p < n.
	pub fn new(n: usize, p: usize) -> Self {
		assert!(p > 0, "Grassmann manifold requires p > 0");
		assert!(p < n, "Grassmann manifold Gr(n,p) requires p < n");
		Self {
			n,
			p,
			_phantom: PhantomData,
		}
	}

	/// Dimension n of the ambient space.
	pub const fn ambient_dim(&self) -> usize {
		self.n
	}

	/// Dimension p of the subspaces.
	pub const fn subspace_dim(&self) -> usize {
		self.p
	}
}

/// Pre-allocated buffers for Grassmann operations.
pub struct GrassmannWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	/// p×p buffer: YᵀZ products, R factor of the QR retraction.
	pub pp_mat: B::Matrix,
	/// p×p buffer: (YᵀỸ)⁻¹ in the inverse retraction.
	pub pp_inv: B::Matrix,
	/// p×p scratch of the inversion.
	pub pp_lu: B::Matrix,
	/// n×p buffer: input of the QR retraction (destroyed).
	pub np_mat: B::Matrix,
	/// Householder factor buffer (block size × p).
	pub qr_h: B::Matrix,
	/// Scratch memory of the QR decomposition.
	pub decomp_scratch: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
}

impl<T, B> Grassmann<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// `vector ← vector − Y(Yᵀ vector)`, in place.
	fn project_in_place(
		point: &B::Matrix,
		vector: &mut B::Matrix,
		ws: &mut GrassmannWorkspace<T, B>,
	) {
		ws.pp_mat
			.gemm_at(T::one(), point.as_view(), vector.as_view(), T::zero());
		vector.gemm(-T::one(), point.as_view(), ws.pp_mat.as_view(), T::one());
	}
}

impl<T, B> Manifold<T> for Grassmann<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Point = B::Matrix;
	type TangentVector = B::Matrix;
	type Workspace = GrassmannWorkspace<T, B>;

	fn create_workspace(&self, _proto_point: &Self::Point) -> Self::Workspace {
		let (block, k) = B::Matrix::qr_h_factor_shape(self.n, self.p);
		GrassmannWorkspace {
			pp_mat: B::Matrix::zeros(self.p, self.p),
			pp_inv: B::Matrix::zeros(self.p, self.p),
			pp_lu: B::Matrix::zeros(self.p, self.p),
			np_mat: B::Matrix::zeros(self.n, self.p),
			qr_h: B::Matrix::zeros(block, k),
			decomp_scratch: B::Matrix::create_qr_scratch(self.n, self.p),
		}
	}

	fn name(&self) -> &'static str {
		"Grassmann"
	}

	fn dimension(&self) -> usize {
		self.p * (self.n - self.p)
	}

	/// ‖YᵀY − I‖_F ≤ tol. Cold path: allocates.
	fn is_point_on_manifold(&self, point: &Self::Point, tol: T) -> bool {
		if point.nrows() != self.n || point.ncols() != self.p {
			return false;
		}
		let mut yty = B::Matrix::zeros(self.p, self.p);
		yty.gemm_at(T::one(), point.as_view(), point.as_view(), T::zero());
		for i in 0..self.p {
			*yty.get_mut(i, i) -= T::one();
		}
		yty.norm() <= tol
	}

	/// ‖YᵀZ‖_F ≤ tol (horizontality). Cold path: allocates.
	fn is_vector_in_tangent_space(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		tol: T,
	) -> bool {
		if vector.nrows() != self.n || vector.ncols() != self.p {
			return false;
		}
		let mut ytz = B::Matrix::zeros(self.p, self.p);
		ytz.gemm_at(T::one(), point.as_view(), vector.as_view(), T::zero());
		ytz.norm() <= tol
	}

	/// Orthonormal basis qf(Y) of the column span. Cold path: allocates.
	fn project_point(&self, point: &Self::Point, result: &mut Self::Point) {
		let mut ws = self.create_workspace(point);
		ws.np_mat.copy_from(point);
		ws.np_mat
			.qr(result, &mut ws.pp_mat, &mut ws.qr_h, &mut ws.decomp_scratch);
		fix_qr_signs(result, &ws.pp_mat);
	}

	/// Horizontal projection P_Y(Z) = Z − Y(YᵀZ).
	#[inline]
	fn project_tangent(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		result.copy_from(vector);
		Self::project_in_place(point, result, ws);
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

	/// QR retraction R_Y(Z) = qf(Y + Z). Zero allocation.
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

	/// Exact inverse of [`retract`](Self::retract): if span(Ỹ) = span(Y + Z)
	/// with YᵀZ = 0, then Y + Z = ỸM and Yᵀ(Y + Z) = I give M = (YᵀỸ)⁻¹,
	/// so Z = Ỹ(YᵀỸ)⁻¹ − Y, whatever the representative Ỹ.
	///
	/// Defined when YᵀỸ is invertible (no principal angle equals π/2).
	/// Zero allocation.
	fn inverse_retract(
		&self,
		point: &Self::Point,
		other: &Self::Point,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		ws.pp_mat
			.gemm_at(T::one(), point.as_view(), other.as_view(), T::zero());
		let invertible =
			utils::invert_leading_block(&ws.pp_mat, self.p, &mut ws.pp_lu, &mut ws.pp_inv);
		debug_assert!(invertible, "inverse_retract: a principal angle equals π/2");
		result.gemm(T::one(), other.as_view(), ws.pp_inv.as_view(), T::zero());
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

	/// Hess f(Y)\[Z\] = P_Y(∇²f(Y)\[Z\]) − Z(Yᵀ∇f(Y)).
	///
	/// The correction is already horizontal since Yᵀ Z = 0 (Absil et al.,
	/// 2008, §5.5.4); YᵀG is symmetric for any cost invariant under
	/// Y ↦ YQ.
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
		self.project_tangent(point, euclidean_hvp, result, ws);
		ws.pp_mat.gemm_at(
			T::one(),
			point.as_view(),
			euclidean_grad.as_view(),
			T::zero(),
		);
		result.gemm(
			-T::one(),
			tangent_vector.as_view(),
			ws.pp_mat.as_view(),
			T::one(),
		);
	}

	/// Vector transport by projection of the horizontal lift,
	/// τ_{Y→Ỹ}(Z) = P_Ỹ(Z); not the parallel transport.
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

	/// Uniformly distributed subspace: qf of a standard Gaussian matrix.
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
		Self::project_in_place(point, result, &mut ws);
		result.scale_mut(result.norm().recip());
	}

	/// Geodesic distance ‖θ‖₂, with θ the principal angles between span(X)
	/// and span(Y). Cold path: allocates two SVDs.
	///
	/// The cosines σ(XᵀY) lose accuracy for small angles and the sines
	/// σ(Y − X XᵀY) for angles near π/2, so each angle is evaluated as
	/// atan2(sin θᵢ, cos θᵢ) from both (Knyazev & Argentati, SISC 2002).
	fn distance(&self, x: &Self::Point, y: &Self::Point) -> T {
		let p = self.p;
		let mut xty = B::Matrix::zeros(p, p);
		xty.gemm_at(T::one(), x.as_view(), y.as_view(), T::zero());
		let mut residual = y.clone();
		residual.gemm(-T::one(), x.as_view(), xty.as_view(), T::one());

		let mut cos = B::Vector::zeros(p);
		let (mut u, mut vt) = (B::Matrix::zeros(p, p), B::Matrix::zeros(p, p));
		xty.svd(
			&mut u,
			&mut cos,
			&mut vt,
			&mut B::Matrix::create_svd_scratch(p, p),
		);
		let mut sin = B::Vector::zeros(p);
		let (mut u, mut vt) = (B::Matrix::zeros(self.n, p), B::Matrix::zeros(p, p));
		residual.svd(
			&mut u,
			&mut sin,
			&mut vt,
			&mut B::Matrix::create_svd_scratch(self.n, p),
		);

		// Cosines are sorted decreasingly and sines increasingly by angle:
		// pair the i-th largest cosine with the i-th smallest sine.
		let mut sum = T::zero();
		for i in 0..p {
			let theta = Float::atan2(sin.get(p - 1 - i), cos.get(i));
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
