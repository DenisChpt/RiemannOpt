//! # Positive Semi-Definite Cone S⁺(n)
//!
//! The cone S⁺(n) of n×n symmetric positive semi-definite (PSD) matrices.
//!
//! Points and tangent vectors are stored in the `svec` packing: the upper
//! triangle, row by row, in a vector of size n(n+1)/2, with off-diagonal
//! entries scaled by √2. The scaling makes `svec` an isometry,
//! ⟨svec(A), svec(B)⟩ = ⟨A, B⟩_F, so Euclidean gradients written in `svec`
//! coordinates are the `svec` of the matrix gradients.
//!
//! The cone carries the flat Frobenius metric. Its interior (the positive
//! definite matrices) is an open subset of Sym(n), so every symmetric
//! matrix is tangent there and the Riemannian gradient and Hessian are the
//! Euclidean ones. The retraction is the metric projection of X + V onto the
//! closed cone (eigenvalues clipped at 0, or at ε in strict mode), which
//! keeps iterates feasible when a step reaches the boundary.
//!
//! The boundary is not part of the manifold. Once an iterate lies on it,
//! the projection is active along outward directions: t ↦ f(R_X(tV)) no
//! longer has slope ⟨grad f, V⟩ at 0, the line searches of L-BFGS and CG
//! stop with `LineSearchFailed`, and trust regions, which only compare
//! actual and predicted decreases, go on without a convergence guarantee.
//! The geometry suits problems whose solutions are positive definite; for
//! rank-deficient solutions, optimise over a factor X = YYᵀ instead
//! (Burer & Monteiro, 2003), on a Euclidean or oblique manifold.

use num_traits::Float;
use std::fmt::{self, Debug};
use std::marker::PhantomData;

use crate::{
	linalg::{DecompositionOps, LinAlgBackend, MatrixOps, MatrixView, VectorOps, VectorView},
	manifold::{Manifold, Stiefel, utils},
	types::Scalar,
};

// ════════════════════════════════════════════════════════════════════════════
//  svec packing
// ════════════════════════════════════════════════════════════════════════════

/// Position of the diagonal entry (i, i) of an n×n matrix in its `svec`.
#[inline]
pub const fn svec_diagonal_index(n: usize, i: usize) -> usize {
	// Rows 0..i contribute n, n−1, …, n−i+1 entries.
	i * n - i * (i.saturating_sub(1)) / 2
}

/// Packs the upper triangle of the symmetric matrix `mat` into `out`, row by
/// row, scaling off-diagonal entries by √2.
pub fn svec<T: Scalar, B: LinAlgBackend<T>>(mat: &B::Matrix, out: &mut B::Vector) {
	let n = mat.nrows();
	debug_assert_eq!(mat.ncols(), n);
	debug_assert_eq!(VectorView::len(out), n * (n + 1) / 2);
	let sqrt2 = <T as Scalar>::SQRT_2;
	let mut idx = 0;
	for i in 0..n {
		*out.get_mut(idx) = mat.get(i, i);
		idx += 1;
		for j in i + 1..n {
			*out.get_mut(idx) = mat.get(i, j) * sqrt2;
			idx += 1;
		}
	}
}

/// Inverse of [`svec`]: unpacks `packed` into the symmetric matrix `out`.
pub fn smat<T: Scalar, B: LinAlgBackend<T>>(packed: &B::Vector, out: &mut B::Matrix) {
	let n = out.nrows();
	debug_assert_eq!(out.ncols(), n);
	debug_assert_eq!(VectorView::len(packed), n * (n + 1) / 2);
	let inv_sqrt2 = <T as Scalar>::SQRT_2.recip();
	let mut idx = 0;
	for i in 0..n {
		*out.get_mut(i, i) = packed.get(idx);
		idx += 1;
		for j in i + 1..n {
			let value = packed.get(idx) * inv_sqrt2;
			*out.get_mut(i, j) = value;
			*out.get_mut(j, i) = value;
			idx += 1;
		}
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Workspace
// ════════════════════════════════════════════════════════════════════════════

/// Pre-allocated workspace for PSD Cone operations.
pub struct PSDConeWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	/// n×n buffer — holds unpacked symmetric matrix, then receives Q Λ Qᵀ
	pub mat_a: B::Matrix,
	/// n×n buffer — intermediate Q diag(λ)
	pub mat_b: B::Matrix,
	/// n×n buffer — eigenvectors from symmetric_eigen
	pub eigenvectors: B::Matrix,
	/// n-vector — eigenvalues from symmetric_eigen
	pub eigenvalues: B::Vector,
	/// Scratch of the eigendecomposition.
	pub scratch: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
}

// ════════════════════════════════════════════════════════════════════════════
//  PSDCone struct
// ════════════════════════════════════════════════════════════════════════════

/// The positive semi-definite cone S⁺(n).
#[derive(Clone)]
pub struct PSDCone<T: Scalar = f64, B: LinAlgBackend<T> = crate::linalg::DefaultBackend> {
	n: usize,
	dim: usize,
	tolerance: T,
	strict: bool,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> Debug for PSDCone<T, B> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "PSDCone S⁺({})", self.n)
	}
}

impl<T: Scalar, B: LinAlgBackend<T>> PSDCone<T, B> {
	/// The cone of n×n positive semidefinite matrices, with a membership
	/// tolerance of 10⁻¹⁰ on the eigenvalues.
	///
	/// # Panics
	///
	/// Panics if `n` is 0.
	pub fn new(n: usize) -> Self {
		assert!(n > 0, "PSD cone requires n ≥ 1");
		Self {
			n,
			dim: n * (n + 1) / 2,
			tolerance: <T as Scalar>::from_f64(1e-10),
			strict: false,
			_phantom: PhantomData,
		}
	}

	/// The cone of n×n positive semidefinite matrices. Points are accepted
	/// with eigenvalues down to −`tolerance`; in `strict` mode they must
	/// exceed `tolerance`, and projections clip eigenvalues at ε instead of 0
	/// (positive definite matrices).
	///
	/// # Panics
	///
	/// Panics if `n` is 0 or `tolerance` is outside (0, 1).
	pub fn with_parameters(n: usize, tolerance: T, strict: bool) -> Self {
		assert!(n > 0, "PSD cone requires n ≥ 1");
		assert!(
			tolerance > T::zero() && tolerance < T::one(),
			"Tolerance must be in (0, 1)"
		);
		Self {
			n,
			dim: n * (n + 1) / 2,
			tolerance,
			strict,
			_phantom: PhantomData,
		}
	}

	/// The size n of the matrices.
	#[inline]
	pub const fn matrix_size(&self) -> usize {
		self.n
	}

	/// Clamp eigenvalues and reconstruct Q max(0,Λ) Qᵀ into `mat_out`.
	///
	/// Uses `mat_tmp` as scratch for Q·diag(λ).
	#[inline]
	fn clamp_and_reconstruct(
		&self,
		eigenvalues: &mut B::Vector,
		eigenvectors: &B::Matrix,
		mat_tmp: &mut B::Matrix,
		mat_out: &mut B::Matrix,
	) {
		let threshold = if self.strict { T::EPSILON } else { T::zero() };
		for i in 0..self.n {
			if eigenvalues.get(i) < threshold {
				*eigenvalues.get_mut(i) = threshold;
			}
		}
		// mat_tmp = Q · diag(λ)
		mat_tmp.scale_columns(eigenvectors, eigenvalues);
		// mat_out = mat_tmp · Qᵀ
		mat_out.gemm_bt(
			T::one(),
			mat_tmp.as_view(),
			eigenvectors.as_view(),
			T::zero(),
		);
		utils::symmetrize_in_place(mat_out, self.n);
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Manifold impl
// ════════════════════════════════════════════════════════════════════════════

impl<T, B> Manifold<T> for PSDCone<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Point = B::Vector;
	type TangentVector = B::Vector;
	type Workspace = PSDConeWorkspace<T, B>;

	#[inline]
	fn create_workspace(&self, _proto: &Self::Point) -> Self::Workspace {
		PSDConeWorkspace {
			mat_a: B::Matrix::zeros(self.n, self.n),
			mat_b: B::Matrix::zeros(self.n, self.n),
			eigenvectors: B::Matrix::zeros(self.n, self.n),
			eigenvalues: B::Vector::zeros(self.n),
			scratch: B::Matrix::create_eigen_scratch(self.n),
		}
	}

	#[inline]
	fn name(&self) -> &'static str {
		"PSDCone"
	}

	#[inline]
	fn dimension(&self) -> usize {
		self.dim
	}

	/// Cold path — allocates temporary eigen buffers.
	fn is_point_on_manifold(&self, point: &Self::Point, _tol: T) -> bool {
		if point.len() != self.dim {
			return false;
		}
		let mut mat = B::Matrix::zeros(self.n, self.n);
		smat::<T, B>(point, &mut mat);

		let mut eigenvalues = B::Vector::zeros(self.n);
		let mut eigenvectors = B::Matrix::zeros(self.n, self.n);
		mat.symmetric_eigen(
			&mut eigenvalues,
			&mut eigenvectors,
			&mut B::Matrix::create_eigen_scratch(self.n),
		);

		let threshold = if self.strict {
			self.tolerance
		} else {
			-self.tolerance
		};
		(0..self.n).all(|i| eigenvalues.get(i) >= threshold)
	}

	/// Cold path — allocates temporary eigen buffers.
	fn is_vector_in_tangent_space(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		tol: T,
	) -> bool {
		if vector.len() != self.dim || point.len() != self.dim {
			return false;
		}
		if self.strict {
			return true;
		}

		let mut mat_x = B::Matrix::zeros(self.n, self.n);
		smat::<T, B>(point, &mut mat_x);

		let mut eigenvalues = B::Vector::zeros(self.n);
		let mut eigenvectors = B::Matrix::zeros(self.n, self.n);
		mat_x.symmetric_eigen(
			&mut eigenvalues,
			&mut eigenvectors,
			&mut B::Matrix::create_eigen_scratch(self.n),
		);

		let mut mat_v = B::Matrix::zeros(self.n, self.n);
		smat::<T, B>(vector, &mut mat_v);

		for i in 0..self.n {
			if eigenvalues.get(i).abs() < self.tolerance {
				// Check vᵀ V v ≥ 0 for kernel eigenvector v
				let mut v_t_v_v = T::zero();
				for r in 0..self.n {
					let mut row_sum = T::zero();
					for c in 0..self.n {
						row_sum += mat_v.get(r, c) * eigenvectors.get(c, i);
					}
					v_t_v_v += eigenvectors.get(r, i) * row_sum;
				}
				if v_t_v_v < -tol {
					return false;
				}
			}
		}
		true
	}

	/// Cold path — allocates temporary eigen buffers.
	fn project_point(&self, point: &Self::Point, result: &mut Self::Point) {
		let mut mat = B::Matrix::zeros(self.n, self.n);
		smat::<T, B>(point, &mut mat);

		let mut eigenvalues = B::Vector::zeros(self.n);
		let mut eigenvectors = B::Matrix::zeros(self.n, self.n);
		mat.symmetric_eigen(
			&mut eigenvalues,
			&mut eigenvectors,
			&mut B::Matrix::create_eigen_scratch(self.n),
		);

		let mut temp = B::Matrix::zeros(self.n, self.n);
		self.clamp_and_reconstruct(&mut eigenvalues, &eigenvectors, &mut temp, &mut mat);
		svec::<T, B>(&mat, result);
	}

	#[inline]
	fn project_tangent(
		&self,
		_point: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut Self::Workspace,
	) {
		// Interior: tangent space is all symmetric matrices → identity projection.
		// Boundary projection is an SDP — out of scope here.
		result.copy_from(vector);
	}

	/// The metric is flat (an open subset of 𝕊ⁿ in svec coordinates):
	/// Hess f = ∇²f.
	#[inline]
	fn euclidean_to_riemannian_hessian(
		&self,
		_point: &Self::Point,
		_euclidean_grad: &Self::TangentVector,
		euclidean_hvp: &Self::TangentVector,
		_tangent_vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut Self::Workspace,
	) {
		result.copy_from(euclidean_hvp);
	}

	#[inline]
	fn inner_product(
		&self,
		_point: &Self::Point,
		u: &Self::TangentVector,
		v: &Self::TangentVector,
		_ws: &mut Self::Workspace,
	) -> T {
		u.dot(v)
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

	/// Metric projection retraction.  **Zero allocation.**
	///
	/// X + V → unpack → eigen → clamp λ ≥ 0 → Q max(0,Λ) Qᵀ → repack.
	#[inline]
	fn retract(
		&self,
		point: &Self::Point,
		tangent: &Self::TangentVector,
		result: &mut Self::Point,
		ws: &mut Self::Workspace,
	) {
		// 1. result = point + tangent (vector addition)
		result.copy_from(point);
		result.add_assign(tangent);

		// 2. Unpack into symmetric matrix
		smat::<T, B>(result, &mut ws.mat_a);

		// 3. Eigendecomposition (mat_a is &self, not destroyed)
		ws.mat_a
			.symmetric_eigen(&mut ws.eigenvalues, &mut ws.eigenvectors, &mut ws.scratch);

		// 4. Clamp & reconstruct: mat_b = Q·diag(λ), mat_a = mat_b·Qᵀ
		self.clamp_and_reconstruct(
			&mut ws.eigenvalues,
			&ws.eigenvectors,
			&mut ws.mat_b,
			&mut ws.mat_a,
		);

		// 5. Repack to vector
		svec::<T, B>(&ws.mat_a, result);
	}

	/// Y − X: the exact inverse of [`retract`](Self::retract) wherever
	/// X + V stays positive semi-definite, i.e. where the metric projection
	/// is the identity.
	#[inline]
	fn inverse_retract(
		&self,
		point: &Self::Point,
		other: &Self::Point,
		result: &mut Self::TangentVector,
		_ws: &mut Self::Workspace,
	) {
		result.copy_from(other);
		result.sub_assign(point);
	}

	#[inline]
	fn euclidean_to_riemannian_gradient(
		&self,
		point: &Self::Point,
		egrad: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		self.project_tangent(point, egrad, result, ws);
	}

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

	/// Interior point Q diag(eᵍ) Qᵀ with Q Haar-distributed and g ~ N(0, ¼)
	/// entry-wise (log-normal eigenvalues around 1), packed with `svec`.
	fn random_point<R: rand::Rng + ?Sized>(&self, rng: &mut R, result: &mut Self::Point) {
		let mut q = B::Matrix::zeros(self.n, self.n);
		Stiefel::<T, B>::new(self.n, self.n).random_point(rng, &mut q);
		let mut eigenvalues = B::Vector::zeros(self.n);
		utils::fill_normal_vector(&mut eigenvalues, rng);
		eigenvalues.map_mut(|g| (<T as Scalar>::from_f64(0.5) * g).exp());
		let mut scaled = B::Matrix::zeros(self.n, self.n);
		scaled.scale_columns(&q, &eigenvalues);
		let mut mat = B::Matrix::zeros(self.n, self.n);
		mat.gemm_bt(T::one(), scaled.as_view(), q.as_view(), T::zero());
		utils::symmetrize_in_place(&mut mat, self.n);
		svec::<T, B>(&mat, result);
	}

	/// Gaussian symmetric direction, normalised (every symmetric matrix is
	/// tangent in the interior).
	fn random_tangent<R: rand::Rng + ?Sized>(
		&self,
		_point: &Self::Point,
		rng: &mut R,
		result: &mut Self::TangentVector,
	) {
		utils::fill_normal_vector(result, rng);
		result.scale_mut(result.norm().recip());
	}

	/// Frobenius distance ‖X − Y‖_F = ‖svec(X) − svec(Y)‖₂, the geodesic
	/// distance of the flat metric (the cone is convex).
	fn distance(&self, x: &Self::Point, y: &Self::Point) -> T {
		let mut diff = y.clone();
		diff.sub_assign(x);
		diff.norm()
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

	#[inline]
	fn allocate_point(&self) -> Self::Point {
		B::Vector::zeros(self.dim)
	}

	#[inline]
	fn allocate_tangent(&self) -> Self::TangentVector {
		B::Vector::zeros(self.dim)
	}
}
