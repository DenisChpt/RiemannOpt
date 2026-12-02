//! Backend-agnostic linear algebra traits.
//!
//! These traits define the operations that any linear algebra backend must support.
//! Implementations exist for faer (default) and nalgebra.
//!
//! # Trait hierarchy
//!
//! ```text
//! VectorView  (read-only: len, get, dot, norm, iter)
//!   └─ VectorOps  (+ construction, mutation, allocation)
//!
//! MatrixView  (read-only: nrows, ncols, get, column, norm, trace)
//!   └─ MatrixOps  (+ construction, mutation, GEMM, views)
//!       └─ DecompositionOps  (SVD, QR, Cholesky, Eigen)
//! ```
//!
//! # Zero-Cost Abstraction
//!
//! All traits are monomorphized at compile time — there is no dynamic dispatch
//! overhead. `Sphere<f64, FaerBackend>` compiles to the same code as if
//! faer types were used directly.
//!
//! View types (`ColView`, `View`) are backend-specific borrowed references
//! (e.g. `faer::ColRef`, `faer::MatRef`) that avoid heap allocation.

use num_traits::Float;
use std::fmt::Debug;

/// A scalar type suitable for linear algebra operations.
///
/// This is deliberately minimal — backend-specific bounds (e.g. nalgebra's
/// `RealField`) are added only in the backend's `impl` blocks.
pub trait RealScalar:
	Float
	+ num_traits::FromPrimitive
	+ std::fmt::Display
	+ Debug
	+ Default
	+ Copy
	+ Send
	+ Sync
	+ 'static
	+ std::ops::AddAssign
	+ std::ops::SubAssign
	+ std::ops::MulAssign
	+ std::ops::DivAssign
{
	/// Converts from `f64`, rounding to the nearest representable value.
	fn from_f64_const(v: f64) -> Self;
	/// Converts from `usize`, exact below 2^53 for `f64` (2^24 for `f32`).
	fn from_usize(v: usize) -> Self;
}

impl RealScalar for f32 {
	#[inline]
	#[expect(
		clippy::cast_possible_truncation,
		reason = "rounding to the nearest f32 is the conversion"
	)]
	fn from_f64_const(v: f64) -> Self {
		v as Self
	}
	#[inline]
	fn from_usize(v: usize) -> Self {
		v as Self
	}
}

impl RealScalar for f64 {
	#[inline]
	fn from_f64_const(v: f64) -> Self {
		v
	}
	#[inline]
	fn from_usize(v: usize) -> Self {
		v as Self
	}
}

// ═══════════════════════════════════════════════════════════════════════════
//  Read-only vector operations
// ═══════════════════════════════════════════════════════════════════════════

/// Read-only vector operations.
///
/// Implemented by both owned vectors (`Col<T>`, `DVector<T>`) and borrowed
/// views (`ColRef<'_, T>`, `DVectorView<'_, T>`).  All methods are
/// non-mutating and zero-allocation.
pub trait VectorView<T: RealScalar>: Sized + Clone + Debug {
	/// Number of elements.
	fn len(&self) -> usize;

	/// Whether the vector is empty.
	fn is_empty(&self) -> bool;

	/// Get element at index `i`.
	fn get(&self, i: usize) -> T;

	/// Inner product ⟨self, other⟩.
	fn dot(&self, other: &Self) -> T;

	/// Euclidean norm ‖self‖₂.
	fn norm(&self) -> T;

	/// Squared Euclidean norm ‖self‖₂².
	fn norm_squared(&self) -> T;

	/// Iterate over elements (by value).
	fn iter(&self) -> impl Iterator<Item = T> + '_;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Full vector operations (owned)
// ═══════════════════════════════════════════════════════════════════════════

/// Dense column vector operations (construction + mutation).
///
/// Extends [`VectorView`] with methods that require ownership or mutation.
pub trait VectorOps<T: RealScalar>: VectorView<T> + Send + Sync {
	// ── Construction ──────────────────────────────────────────────────

	/// Create a zero vector of length `len`.
	fn zeros(len: usize) -> Self;

	/// Create a vector from a closure `f(index) -> value`.
	fn from_fn(len: usize, f: impl FnMut(usize) -> T) -> Self;

	/// Create a vector from a slice.
	fn from_slice(data: &[T]) -> Self;

	// ── Element access (mutable) ─────────────────────────────────────

	/// Get mutable reference to element at index `i`.
	fn get_mut(&mut self, i: usize) -> &mut T;

	/// View as a contiguous slice.
	fn as_slice(&self) -> &[T];

	/// View as a mutable contiguous slice.
	fn as_mut_slice(&mut self) -> &mut [T];

	// ── In-place mutations ────────────────────────────────────────────

	/// Copy all elements from `other`.
	fn copy_from(&mut self, other: &Self);

	/// Fill all elements with `value`.
	fn fill(&mut self, value: T);

	/// self = alpha * x + beta * self  (BLAS axpy generalisation).
	fn axpy(&mut self, alpha: T, x: &Self, beta: T);

	/// self *= alpha.
	fn scale_mut(&mut self, alpha: T);

	/// self /= alpha.
	fn div_scalar_mut(&mut self, alpha: T);

	// ── Arithmetic (new allocation) ──────────────────────────────────

	/// self + other.
	#[must_use]
	fn add(&self, other: &Self) -> Self;

	/// self - other.
	#[must_use]
	fn sub(&self, other: &Self) -> Self;

	/// -self.
	#[must_use]
	fn neg(&self) -> Self;

	/// Element-wise multiplication (Hadamard product).
	#[must_use]
	fn component_mul(&self, other: &Self) -> Self;

	// ── In-place mutations (cont.) ───────────────────────────────────

	/// self += other.
	fn add_assign(&mut self, other: &Self);

	/// self -= other.
	fn sub_assign(&mut self, other: &Self);

	// ── In-place element-wise ─────────────────────────────────────────

	/// Element-wise multiply in-place (Hadamard): `self[i] *= other[i]`.
	fn component_mul_assign(&mut self, other: &Self);

	/// Element-wise divide in-place: `self[i] /= other[i]`.
	fn component_div_assign(&mut self, other: &Self);

	/// Apply a function to each element in-place: `self[i] = f(self[i])`.
	fn map_mut(&mut self, mut f: impl FnMut(T) -> T) {
		let s = self.as_mut_slice();
		for v in s.iter_mut() {
			*v = f(*v);
		}
	}

	// ── Functional ────────────────────────────────────────────────────

	/// Apply a function element-wise, returning a new vector.
	#[must_use]
	fn map(&self, f: impl FnMut(T) -> T) -> Self;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Read-only matrix operations
// ═══════════════════════════════════════════════════════════════════════════

/// Read-only matrix operations.
///
/// Implemented by both owned matrices (`Mat<T>`, `DMatrix<T>`) and borrowed
/// views (`MatRef<'_, T>`, `DMatrixView<'_, T>`).  All methods are
/// non-mutating and zero-allocation.
pub trait MatrixView<T: RealScalar>: Sized + Clone + Debug {
	/// The column view type returned by [`column`](Self::column).
	type ColView<'a>: VectorView<T>
	where
		Self: 'a;

	/// Number of rows.
	fn nrows(&self) -> usize;
	/// Number of columns.
	fn ncols(&self) -> usize;

	/// Entry (i, j).
	fn get(&self, i: usize, j: usize) -> T;

	/// Extract column `j` as a borrowed view (zero-allocation).
	fn column(&self, j: usize) -> Self::ColView<'_>;

	/// Frobenius norm ‖self‖_F.
	fn norm(&self) -> T;

	/// Trace tr(self).
	fn trace(&self) -> T;

	/// Dot product between column `j` of self and column `k` of other.
	fn column_dot(&self, j: usize, other: &Self, k: usize) -> T;

	/// Frobenius inner product: ⟨A, B⟩_F = tr(Aᵀ B) = Σᵢⱼ Aᵢⱼ Bᵢⱼ.
	fn frobenius_dot(&self, other: &Self) -> T;

	/// Folds every entry, column by column (column-major order).
	///
	/// Zero-allocation reduction for element-wise costs (e.g. Huber losses)
	/// that have no BLAS equivalent.
	#[inline]
	fn fold<A>(&self, init: A, mut f: impl FnMut(A, T) -> A) -> A {
		let mut acc = init;
		for j in 0..self.ncols() {
			for x in self.column(j).iter() {
				acc = f(acc, x);
			}
		}
		acc
	}
}

// ═══════════════════════════════════════════════════════════════════════════
//  Full matrix operations (owned)
// ═══════════════════════════════════════════════════════════════════════════

/// Dense matrix operations (column-major, construction + mutation).
///
/// Extends [`MatrixView`] with methods that require ownership or mutation.
/// Introduces a `View<'a>` GAT for zero-allocation sub-matrix and column
/// access that can be passed directly to GEMM operations.
pub trait MatrixOps<T: RealScalar>: MatrixView<T> + Send + Sync {
	/// The associated owned vector type.
	type Col: VectorOps<T>;

	/// The associated matrix view type (e.g. `faer::MatRef<'a, T>`).
	///
	/// Must implement [`MatrixView`] so it can be passed to GEMM and other
	/// read-only operations without allocation.
	type View<'a>: MatrixView<T>
	where
		Self: 'a;

	// ── Construction ──────────────────────────────────────────────────

	/// Create an m×n zero matrix.
	fn zeros(nrows: usize, ncols: usize) -> Self;

	/// Create an n×n identity matrix.
	fn identity(n: usize) -> Self;

	/// Create a matrix from a closure `f(row, col) -> value`.
	fn from_fn(nrows: usize, ncols: usize, f: impl FnMut(usize, usize) -> T) -> Self;

	/// Create a diagonal matrix from a vector.
	fn from_diagonal(diag: &Self::Col) -> Self;

	/// Create a matrix from column-major slice data.
	fn from_column_slice(nrows: usize, ncols: usize, data: &[T]) -> Self;

	// ── View accessors (zero-allocation) ─────────────────────────────

	/// Create a read-only view from a column-major slice (zero allocation).
	fn view_from_column_slice(nrows: usize, ncols: usize, data: &[T]) -> Self::View<'_>;

	/// Borrow the entire matrix as a view.
	fn as_view(&self) -> Self::View<'_>;

	/// Extract a contiguous block of columns [start..start+count) as a view.
	fn columns(&self, start: usize, count: usize) -> Self::View<'_>;

	/// Extract a contiguous block of rows [start..start+count) as a view.
	fn rows(&self, start: usize, count: usize) -> Self::View<'_>;

	// ── Owned conversions (explicit allocation) ──────────────────────

	/// Extract column `j` as an owned vector (allocates).
	fn column_to_owned(&self, j: usize) -> Self::Col;

	/// Transpose into a new owned matrix (allocates).
	#[must_use]
	fn transpose_to_owned(&self) -> Self;

	/// Extract columns [start..start+count) as an owned matrix (allocates).
	#[must_use]
	fn columns_to_owned(&self, start: usize, count: usize) -> Self;

	/// Extract rows [start..start+count) as an owned matrix (allocates).
	#[must_use]
	fn rows_to_owned(&self, start: usize, count: usize) -> Self;

	// ── Element access ────────────────────────────────────────────────

	/// Mutable reference to entry (i, j).
	fn get_mut(&mut self, i: usize, j: usize) -> &mut T;

	/// Set column `j` from a vector.
	fn set_column(&mut self, j: usize, col: &Self::Col);

	/// Set a block of rows [start..start+count) from another matrix.
	fn set_rows(&mut self, start: usize, src: &Self);

	/// Slice over column `j`.
	fn column_as_slice(&self, j: usize) -> &[T];

	/// Mutable slice over column `j`.
	///
	/// Columns are contiguous in every supported backend; the matrix as a
	/// whole is not (faer pads the column stride for SIMD alignment), which
	/// is why no whole-matrix slice accessor exists.
	fn column_as_mut_slice(&mut self, j: usize) -> &mut [T];

	/// Applies `f` to every entry in place: `self[i,j] = f(self[i,j])`.
	#[inline]
	fn map_mut(&mut self, mut f: impl FnMut(T) -> T) {
		for j in 0..self.ncols() {
			for v in self.column_as_mut_slice(j) {
				*v = f(*v);
			}
		}
	}

	// ── In-place mutations ────────────────────────────────────────────

	/// self ← other, for matrices of the same shape.
	fn copy_from(&mut self, other: &Self);
	/// Sets every entry to `value`.
	fn fill(&mut self, value: T);
	/// self ← α self.
	fn scale_mut(&mut self, alpha: T);

	/// Column-scaling: self\[i,j\] = source\[i,j\] * diag\[j\].
	///
	/// Computes `self = source * diag(diag)` without allocating a diagonal matrix.
	/// Each column j of the result is column j of source scaled by diag\[j\].
	fn scale_columns(&mut self, source: &Self, diag: &Self::Col);

	// ── Arithmetic (new allocation) ───────────────────────────────────

	/// Matrix-matrix product self * other.
	#[must_use]
	fn mat_mul(&self, other: &Self) -> Self;

	/// Matrix-vector product self * v.
	fn mat_vec(&self, v: &Self::Col) -> Self::Col;

	/// self + other.
	#[must_use]
	fn add(&self, other: &Self) -> Self;

	/// self - other.
	#[must_use]
	fn sub(&self, other: &Self) -> Self;

	/// alpha * self.
	#[must_use]
	fn scale_by(&self, alpha: T) -> Self;

	// ── In-place element-wise ─────────────────────────────────────────

	/// self = alpha * x + beta * self  (element-wise AXPY for matrices).
	fn mat_axpy(&mut self, alpha: T, x: &Self, beta: T);

	/// Element-wise multiply in-place (Hadamard): `self[i,j] *= other[i,j]`.
	fn mat_component_mul_assign(&mut self, other: &Self);

	// ── In-place BLAS-like ────────────────────────────────────────────

	/// self += other.
	fn add_assign(&mut self, other: &Self);

	/// self -= other.
	fn sub_assign(&mut self, other: &Self);

	/// C = alpha * A * B + beta * C  (GEMM).
	///
	/// Operands `a` and `b` are views — pass `m.as_view()` for full matrices,
	/// or `m.columns(start, count)` / `m.rows(start, count)` for sub-matrices.
	fn gemm(&mut self, alpha: T, a: Self::View<'_>, b: Self::View<'_>, beta: T);

	/// C = alpha * Aᵀ * B + beta * C  (GEMM with left operand transposed).
	///
	/// Zero-allocation: the backend transposes the view in-place (stride swap).
	fn gemm_at(&mut self, alpha: T, a: Self::View<'_>, b: Self::View<'_>, beta: T);

	/// C = alpha * A * Bᵀ + beta * C  (GEMM with right operand transposed).
	///
	/// Zero-allocation: the backend transposes the view in-place (stride swap).
	fn gemm_bt(&mut self, alpha: T, a: Self::View<'_>, b: Self::View<'_>, beta: T);

	/// Computes y = alpha * self * x + beta * y in-place.
	///
	/// Avoids allocation by writing directly into the `y` vector.
	fn mat_vec_axpy(&self, alpha: T, x: &Self::Col, beta: T, y: &mut Self::Col);

	/// Computes y = self * x in-place.
	///
	/// This is the zero-allocation equivalent of `mat_vec`.
	fn mat_vec_into(&self, x: &Self::Col, y: &mut Self::Col);

	/// Computes y = alpha * selfᵀ * x + beta * y in-place.
	///
	/// Zero-allocation transpose-matvec via `gemm_at` on column views.
	fn mat_t_vec_axpy(&self, alpha: T, x: &Self::Col, beta: T, y: &mut Self::Col);

	/// Accumulates the transpose of `src` into `self`: self\[j,i\] += alpha * src\[i,j\].
	///
	/// Zero-allocation. Default loops element-wise; backends override with
	/// SIMD (e.g. faer `zip!` on transposed view).
	fn add_transpose_of(&mut self, alpha: T, src: &Self);

	/// Writes the transpose of `self` into `dst`: dst\[j,i\] = self\[i,j\].
	///
	/// Zero-allocation (dst must be pre-allocated with shape (ncols, nrows)).
	/// Default loops element-wise; backends override with optimized kernels.
	fn transpose_into(&self, dst: &mut Self);

	/// Rank-1 update: self += alpha * x * yᵀ  (BLAS `ger`).
	///
	/// Zero-allocation via `gemm` on column views.
	fn ger(&mut self, alpha: T, x: &Self::Col, y: &Self::Col);
}

// ═══════════════════════════════════════════════════════════════════════════
//  Decompositions (separate trait — only required by manifolds that use them)
// ═══════════════════════════════════════════════════════════════════════════

/// Matrix decompositions.
///
/// The decompositions used on the hot path write into caller-provided
/// outputs and draw their temporaries from a scratch buffer created once
/// for the dimensions at hand (`create_*_scratch`), so that with faer they
/// do not allocate. nalgebra's decompositions return new matrices: with
/// that backend they allocate whatever the buffers.
pub trait DecompositionOps<T: RealScalar>: MatrixOps<T> {
	/// Scratch memory of the decompositions: faer's `MemBuffer`, `()` for
	/// nalgebra.
	type ScratchBuffer: Send + Sync;

	// ── Scratch ──────────────────────────────────────────────────────

	/// Scratch for [`qr`](Self::qr) of an m×n matrix.
	fn create_qr_scratch(nrows: usize, ncols: usize) -> Self::ScratchBuffer;

	/// Scratch for [`svd`](Self::svd) of an m×n matrix.
	fn create_svd_scratch(nrows: usize, ncols: usize) -> Self::ScratchBuffer;

	/// Scratch for [`symmetric_eigen`](Self::symmetric_eigen) of an n×n
	/// matrix.
	fn create_eigen_scratch(n: usize) -> Self::ScratchBuffer;

	/// Scratch for [`cholesky`](Self::cholesky) of an n×n matrix and for
	/// [`cholesky_solve`](Self::cholesky_solve) with `rhs_ncols` right-hand
	/// sides.
	fn create_cholesky_scratch(n: usize, rhs_ncols: usize) -> Self::ScratchBuffer;

	// ── QR ───────────────────────────────────────────────────────────

	/// Returns (block_size, k), the shape of the `h_factor` buffer of the
	/// QR decomposition of an m×n matrix.
	fn qr_h_factor_shape(nrows: usize, ncols: usize) -> (usize, usize);

	/// Thin QR: self = Q R, with k = min(m, n).
	///
	/// `self` is overwritten by the Householder representation.
	/// - `q`: m × k output, orthonormal columns;
	/// - `r`: k × n output, upper triangular;
	/// - `h_factor`: block_size × k (see [`qr_h_factor_shape`](Self::qr_h_factor_shape));
	/// - `scratch`: from [`create_qr_scratch`](Self::create_qr_scratch).
	fn qr(
		&mut self,
		q: &mut Self,
		r: &mut Self,
		h_factor: &mut Self,
		scratch: &mut Self::ScratchBuffer,
	);

	// ── SVD ──────────────────────────────────────────────────────────

	/// Thin SVD: self = U diag(s) Vᵀ, with k = min(m, n): `u` is m×k, `s`
	/// holds the singular values in nonincreasing order and `vt` is k×n.
	///
	/// # Panics
	///
	/// Panics if the iteration fails to converge, which happens only for
	/// non-finite entries.
	fn svd(
		&self,
		u: &mut Self,
		s: &mut Self::Col,
		vt: &mut Self,
		scratch: &mut Self::ScratchBuffer,
	);

	// ── Symmetric Eigen ──────────────────────────────────────────────

	/// Symmetric eigendecomposition: self = V diag(λ) Vᵀ.
	///
	/// Only the lower triangle of `self` is read. Eigenvalues are returned in
	/// ascending order, eigenvectors as the matching orthonormal columns of V.
	///
	/// # Panics
	///
	/// Panics if the iteration fails to converge, which happens only for
	/// non-finite entries.
	fn symmetric_eigen(
		&self,
		eigenvalues: &mut Self::Col,
		eigenvectors: &mut Self,
		scratch: &mut Self::ScratchBuffer,
	);

	// ── Cholesky ─────────────────────────────────────────────────────

	/// Cholesky factor: self = L Lᵀ with L lower triangular, reading the
	/// lower triangle of `self`. Returns `false` if `self` is not positive
	/// definite, leaving `l` unspecified.
	fn cholesky(&self, l: &mut Self, scratch: &mut Self::ScratchBuffer) -> bool;

	/// Solves self · X = rhs for a symmetric positive definite `self` (lower
	/// triangle read), by Cholesky. Returns `false` if `self` is not
	/// positive definite, leaving `result` unspecified.
	fn cholesky_solve(
		&self,
		rhs: &Self,
		result: &mut Self,
		scratch: &mut Self::ScratchBuffer,
	) -> bool;

	// ── Inverse ──────────────────────────────────────────────────────

	/// General inverse by LU with partial pivoting. Returns `false`,
	/// leaving `result` unspecified, if `self` is singular. Cold path:
	/// allocates.
	fn inverse(&self, result: &mut Self) -> bool;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Backend trait (type-level factory)
// ═══════════════════════════════════════════════════════════════════════════

/// Linear algebra backend — a type-level factory for vector and matrix types.
///
/// The backend is parameterized by the scalar type `T` to allow backends
/// that require additional trait bounds on `T` (e.g. nalgebra requires
/// `NalgebraScalar + RealField`).
pub trait LinAlgBackend<T: RealScalar>: Debug + Clone + Send + Sync + 'static {
	/// Dense column vector.
	type Vector: VectorOps<T>;
	/// Dense column-major matrix, whose columns are [`Self::Vector`]s.
	type Matrix: MatrixOps<T, Col = Self::Vector> + DecompositionOps<T>;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Convenience type aliases
// ═══════════════════════════════════════════════════════════════════════════

/// Shorthand for the vector type of a backend.
pub type VecOf<B, T> = <B as LinAlgBackend<T>>::Vector;

/// Shorthand for the matrix type of a backend.
pub type MatOf<B, T> = <B as LinAlgBackend<T>>::Matrix;

// ═══════════════════════════════════════════════════════════════════════════
//  Element-wise operations on tangent representations
// ═══════════════════════════════════════════════════════════════════════════

/// Entry-wise operations on the ambient representation of tangent vectors.
///
/// Used by the Jacobi preconditioner. Implemented for the vector and matrix
/// types of every backend, and for pairs (product manifolds).
pub trait ElementWise<T: RealScalar> {
	/// Total number of scalar entries.
	fn ew_len(&self) -> usize;

	/// Overwrites every entry from `data`, read in column-major order
	/// (first component first for pairs).
	///
	/// # Panics
	///
	/// Panics if `data.len() != self.ew_len()`.
	fn ew_copy_from_slice(&mut self, data: &[T]);

	/// Entry-wise division in place: `self[i] /= other[i]`.
	fn ew_div_assign(&mut self, other: &Self);

	/// Raises every entry to at least `min`.
	fn ew_clamp_min(&mut self, min: T);
}

impl<T: RealScalar, A: ElementWise<T>, B: ElementWise<T>> ElementWise<T> for (A, B) {
	#[inline]
	fn ew_len(&self) -> usize {
		self.0.ew_len() + self.1.ew_len()
	}

	fn ew_copy_from_slice(&mut self, data: &[T]) {
		assert_eq!(data.len(), self.ew_len(), "ElementWise: length mismatch");
		let (head, tail) = data.split_at(self.0.ew_len());
		self.0.ew_copy_from_slice(head);
		self.1.ew_copy_from_slice(tail);
	}

	#[inline]
	fn ew_div_assign(&mut self, other: &Self) {
		self.0.ew_div_assign(&other.0);
		self.1.ew_div_assign(&other.1);
	}

	#[inline]
	fn ew_clamp_min(&mut self, min: T) {
		self.0.ew_clamp_min(min);
		self.1.ew_clamp_min(min);
	}
}
