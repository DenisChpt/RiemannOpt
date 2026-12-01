//! Faer backend implementation.
//!
//! Implements `VectorView`, `VectorOps`, `MatrixView`, `MatrixOps`, and
//! `DecompositionOps` for faer types.
//!
//! - Owned types: `faer::Col<T>`, `faer::Mat<T>`
//! - View types:  `faer::ColRef<'_, T>`, `faer::MatRef<'_, T>`
//!
//! Enable with feature flag `faer-backend`.
//!
//! # Performance
//!
//! - All trait methods are `#[inline]` for monomorphisation and LTO.
//! - Dot product uses `faer::linalg::matmul::dot::inner_prod` (SIMD, 4x unrolled).
//! - GEMM variants use faer's native transpose views (stride swap, zero-alloc).
//! - `column()`, `columns()`, `rows()` return borrowed views — no heap allocation.

use faer::linalg::solvers::DenseSolveCore;
use faer::mat::AsMatMut;
use faer::{Col, ColRef, Conj, Mat, MatRef, Par};

use super::traits::{
	DecompositionOps, ElementWise, LinAlgBackend, MatrixOps, MatrixView, VectorOps, VectorView,
};
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt;
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::linalg::evd::{self, ComputeEigenvectors};
use faer::linalg::householder;
use faer::linalg::qr::no_pivoting::factor;
use faer::linalg::svd::{self, ComputeSvdVectors};
use faer::linalg::{temp_mat_scratch, temp_mat_zeroed};
use faer::reborrow::{Reborrow, ReborrowMut};

use super::parallel_policy;
// ═══════════════════════════════════════════════════════════════════════════
//  Backend marker type
// ═══════════════════════════════════════════════════════════════════════════

/// The faer linear algebra backend.
#[derive(Debug, Clone, Copy)]
pub struct FaerBackend;

impl LinAlgBackend<f32> for FaerBackend {
	type Vector = Col<f32>;
	type Matrix = Mat<f32>;
}

impl LinAlgBackend<f64> for FaerBackend {
	type Vector = Col<f64>;
	type Matrix = Mat<f64>;
}

// ═══════════════════════════════════════════════════════════════════════════
//  VectorView for faer::ColRef<'_, T>  (borrowed view)
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_faer_vector_view_for_colref {
	($t:ty) => {
		impl VectorView<$t> for ColRef<'_, $t> {
			#[inline]
			fn len(&self) -> usize {
				self.nrows()
			}

			#[inline]
			fn is_empty(&self) -> bool {
				self.nrows() == 0
			}

			#[inline]
			fn get(&self, i: usize) -> $t {
				self[i]
			}

			#[inline]
			fn dot(&self, other: &Self) -> $t {
				faer::linalg::matmul::dot::inner_prod(self.transpose(), Conj::No, *other, Conj::No)
			}

			#[inline]
			fn norm(&self) -> $t {
				self.norm_l2()
			}

			#[inline]
			fn norm_squared(&self) -> $t {
				self.squared_norm_l2()
			}

			#[inline]
			fn iter(&self) -> impl Iterator<Item = $t> + '_ {
				(*self).iter().copied()
			}
		}
	};
}

impl_faer_vector_view_for_colref!(f32);
impl_faer_vector_view_for_colref!(f64);

// ═══════════════════════════════════════════════════════════════════════════
//  VectorView for faer::Col<T>  (owned)
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_faer_vector_view_for_col {
	($t:ty) => {
		impl VectorView<$t> for Col<$t> {
			#[inline]
			fn len(&self) -> usize {
				self.nrows()
			}

			#[inline]
			fn is_empty(&self) -> bool {
				self.nrows() == 0
			}

			#[inline]
			fn get(&self, i: usize) -> $t {
				self[i]
			}

			#[inline]
			fn dot(&self, other: &Self) -> $t {
				faer::linalg::matmul::dot::inner_prod(
					self.as_ref().transpose(),
					Conj::No,
					other.as_ref(),
					Conj::No,
				)
			}

			#[inline]
			fn norm(&self) -> $t {
				self.as_ref().norm_l2()
			}

			#[inline]
			fn norm_squared(&self) -> $t {
				self.as_ref().squared_norm_l2()
			}

			#[inline]
			fn iter(&self) -> impl Iterator<Item = $t> + '_ {
				self.as_ref().iter().copied()
			}
		}
	};
}

impl_faer_vector_view_for_col!(f32);
impl_faer_vector_view_for_col!(f64);

// ═══════════════════════════════════════════════════════════════════════════
//  VectorOps for faer::Col<T>  (owned)
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_faer_vector_ops {
	($t:ty) => {
		impl VectorOps<$t> for Col<$t> {
			#[inline]
			fn zeros(len: usize) -> Self {
				Col::zeros(len)
			}

			#[inline]
			fn from_fn(len: usize, f: impl FnMut(usize) -> $t) -> Self {
				Col::from_fn(len, f)
			}

			#[inline]
			fn from_slice(data: &[$t]) -> Self {
				ColRef::from_slice(data).to_owned()
			}

			#[inline]
			fn get_mut(&mut self, i: usize) -> &mut $t {
				&mut self[i]
			}

			#[inline]
			fn as_slice(&self) -> &[$t] {
				self.as_ref().try_as_col_major().unwrap().as_slice()
			}

			#[inline]
			fn as_mut_slice(&mut self) -> &mut [$t] {
				self.as_mut().try_as_col_major_mut().unwrap().as_slice_mut()
			}

			#[inline]
			fn copy_from(&mut self, other: &Self) {
				self.as_mut().copy_from(other.as_ref());
			}

			#[inline]
			fn fill(&mut self, value: $t) {
				self.as_mut().fill(value);
			}

			#[inline]
			#[expect(
				clippy::float_cmp,
				reason = "β = 0 and β = 1 are exact flags of the BLAS convention"
			)]
			fn axpy(&mut self, alpha: $t, x: &Self, beta: $t) {
				if beta == 0.0 {
					faer::zip!(self.as_mut(), x.as_ref()).for_each(|faer::unzip!(s, x)| {
						*s = alpha * *x;
					});
				} else if beta == 1.0 {
					faer::zip!(self.as_mut(), x.as_ref()).for_each(|faer::unzip!(s, x)| {
						*s += alpha * *x;
					});
				} else {
					faer::zip!(self.as_mut(), x.as_ref()).for_each(|faer::unzip!(s, x)| {
						*s = beta * *s + alpha * *x;
					});
				}
			}

			#[inline]
			fn scale_mut(&mut self, alpha: $t) {
				*self *= faer::Scale(alpha);
			}

			#[inline]
			fn div_scalar_mut(&mut self, alpha: $t) {
				*self *= faer::Scale(1.0 / alpha);
			}

			#[inline]
			fn add(&self, other: &Self) -> Self {
				self + other
			}

			#[inline]
			fn sub(&self, other: &Self) -> Self {
				self - other
			}

			#[inline]
			fn neg(&self) -> Self {
				-self
			}

			#[inline]
			fn component_mul(&self, other: &Self) -> Self {
				Col::from_fn(self.nrows(), |i| self[i] * other[i])
			}

			#[inline]
			fn add_assign(&mut self, other: &Self) {
				*self += other;
			}

			#[inline]
			fn sub_assign(&mut self, other: &Self) {
				*self -= other;
			}

			#[inline]
			fn component_mul_assign(&mut self, other: &Self) {
				faer::zip!(self.as_mut(), other.as_ref()).for_each(|faer::unzip!(s, o)| {
					*s *= *o;
				});
			}

			#[inline]
			fn component_div_assign(&mut self, other: &Self) {
				faer::zip!(self.as_mut(), other.as_ref()).for_each(|faer::unzip!(s, o)| {
					*s /= *o;
				});
			}

			#[inline]
			fn map_mut(&mut self, mut f: impl FnMut($t) -> $t) {
				faer::zip!(self.as_mut()).for_each(|faer::unzip!(s)| {
					*s = f(*s);
				});
			}

			#[inline]
			fn map(&self, mut f: impl FnMut($t) -> $t) -> Self {
				Col::from_fn(self.nrows(), |i| f(self[i]))
			}
		}
	};
}

impl_faer_vector_ops!(f32);
impl_faer_vector_ops!(f64);

/// ⟨A, B⟩_F as a sum of SIMD column inner products.
///
/// A scalar `zip!` accumulation cannot be vectorised (floating-point addition
/// is not associative), whereas `inner_prod` uses several SIMD accumulators.
#[inline]
fn frobenius_dot<T: faer::traits::RealField>(a: MatRef<'_, T>, b: MatRef<'_, T>) -> T {
	debug_assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
	let mut sum = T::zero_impl();
	for j in 0..a.ncols() {
		sum += faer::linalg::matmul::dot::inner_prod(
			a.col(j).transpose(),
			Conj::No,
			b.col(j),
			Conj::No,
		);
	}
	sum
}

// ═══════════════════════════════════════════════════════════════════════════
//  MatrixView for faer::MatRef<'_, T>  (borrowed view)
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_faer_matrix_view_for_matref {
	($t:ty) => {
		impl MatrixView<$t> for MatRef<'_, $t> {
			type ColView<'a>
				= ColRef<'a, $t>
			where
				Self: 'a;

			#[inline]
			fn nrows(&self) -> usize {
				(*self).nrows()
			}

			#[inline]
			fn ncols(&self) -> usize {
				(*self).ncols()
			}

			#[inline]
			fn get(&self, i: usize, j: usize) -> $t {
				self[(i, j)]
			}

			#[inline]
			fn column(&self, j: usize) -> Self::ColView<'_> {
				self.col(j)
			}

			#[inline]
			fn norm(&self) -> $t {
				self.norm_l2()
			}

			#[inline]
			fn trace(&self) -> $t {
				self.diagonal().column_vector().sum()
			}

			#[inline]
			fn column_dot(&self, j: usize, other: &Self, k: usize) -> $t {
				faer::linalg::matmul::dot::inner_prod(
					self.col(j).transpose(),
					Conj::No,
					other.col(k),
					Conj::No,
				)
			}

			#[inline]
			fn frobenius_dot(&self, other: &Self) -> $t {
				frobenius_dot(*self, *other)
			}
		}
	};
}

impl_faer_matrix_view_for_matref!(f32);
impl_faer_matrix_view_for_matref!(f64);

// ═══════════════════════════════════════════════════════════════════════════
//  MatrixView for faer::Mat<T>  (owned)
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_faer_matrix_view_for_mat {
	($t:ty) => {
		impl MatrixView<$t> for Mat<$t> {
			type ColView<'a>
				= ColRef<'a, $t>
			where
				Self: 'a;

			#[inline]
			fn nrows(&self) -> usize {
				(*self).nrows()
			}

			#[inline]
			fn ncols(&self) -> usize {
				(*self).ncols()
			}

			#[inline]
			fn get(&self, i: usize, j: usize) -> $t {
				self[(i, j)]
			}

			#[inline]
			fn column(&self, j: usize) -> Self::ColView<'_> {
				self.as_ref().col(j)
			}

			#[inline]
			fn norm(&self) -> $t {
				self.as_ref().norm_l2()
			}

			#[inline]
			fn trace(&self) -> $t {
				self.diagonal().column_vector().sum()
			}

			#[inline]
			fn column_dot(&self, j: usize, other: &Self, k: usize) -> $t {
				faer::linalg::matmul::dot::inner_prod(
					self.as_ref().col(j).transpose(),
					Conj::No,
					other.as_ref().col(k),
					Conj::No,
				)
			}

			#[inline]
			fn frobenius_dot(&self, other: &Self) -> $t {
				frobenius_dot(self.as_ref(), other.as_ref())
			}
		}
	};
}

impl_faer_matrix_view_for_mat!(f32);
impl_faer_matrix_view_for_mat!(f64);

// ═══════════════════════════════════════════════════════════════════════════
//  MatrixOps for faer::Mat<T>  (owned)
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_faer_matrix_ops {
	($t:ty) => {
		impl MatrixOps<$t> for Mat<$t> {
			type Col = Col<$t>;
			type View<'a> = MatRef<'a, $t>;

			#[inline]
			fn zeros(nrows: usize, ncols: usize) -> Self {
				Mat::zeros(nrows, ncols)
			}

			#[inline]
			fn identity(n: usize) -> Self {
				Mat::identity(n, n)
			}

			#[inline]
			fn from_fn(nrows: usize, ncols: usize, f: impl FnMut(usize, usize) -> $t) -> Self {
				Mat::from_fn(nrows, ncols, f)
			}

			#[inline]
			fn from_diagonal(diag: &Self::Col) -> Self {
				let n = diag.nrows();
				let mut m = Mat::zeros(n, n);
				m.as_mut()
					.diagonal_mut()
					.column_vector_mut()
					.copy_from(diag.as_ref());
				m
			}

			#[inline]
			fn from_column_slice(nrows: usize, ncols: usize, data: &[$t]) -> Self {
				faer::MatRef::from_column_major_slice(data, nrows, ncols).to_owned()
			}

			// ── View accessors (zero-alloc) ──────────────────────────

			#[inline]
			fn view_from_column_slice(nrows: usize, ncols: usize, data: &[$t]) -> Self::View<'_> {
				faer::MatRef::from_column_major_slice(data, nrows, ncols)
			}

			#[inline]
			fn as_view(&self) -> Self::View<'_> {
				self.as_ref()
			}

			#[inline]
			fn columns(&self, start: usize, count: usize) -> Self::View<'_> {
				self.as_ref().subcols(start, count)
			}

			#[inline]
			fn rows(&self, start: usize, count: usize) -> Self::View<'_> {
				self.as_ref().subrows(start, count)
			}

			// ── Owned conversions ────────────────────────────────────

			#[inline]
			fn column_to_owned(&self, j: usize) -> Self::Col {
				self.as_ref().col(j).to_owned()
			}

			#[inline]
			fn transpose_to_owned(&self) -> Self {
				self.transpose().to_owned()
			}

			#[inline]
			fn columns_to_owned(&self, start: usize, count: usize) -> Self {
				self.as_ref().subcols(start, count).to_owned()
			}

			#[inline]
			fn rows_to_owned(&self, start: usize, count: usize) -> Self {
				self.as_ref().subrows(start, count).to_owned()
			}

			// ── Element access ───────────────────────────────────────

			#[inline]
			fn get_mut(&mut self, i: usize, j: usize) -> &mut $t {
				&mut self[(i, j)]
			}

			#[inline]
			fn set_column(&mut self, j: usize, col: &Self::Col) {
				self.as_mut().col_mut(j).copy_from(col.as_ref());
			}

			#[inline]
			fn set_rows(&mut self, start: usize, src: &Self) {
				self.as_mut()
					.subrows_mut(start, src.nrows())
					.copy_from(src.as_ref());
			}

			#[inline]
			fn column_as_slice(&self, j: usize) -> &[$t] {
				self.col_as_slice(j)
			}

			#[inline]
			fn column_as_mut_slice(&mut self, j: usize) -> &mut [$t] {
				self.col_as_slice_mut(j)
			}

			// ── In-place mutations ───────────────────────────────────

			#[inline]
			fn copy_from(&mut self, other: &Self) {
				self.as_mut().copy_from(other.as_ref());
			}

			#[inline]
			fn fill(&mut self, value: $t) {
				self.as_mut().fill(value);
			}

			#[inline]
			fn scale_mut(&mut self, alpha: $t) {
				*self *= faer::Scale(alpha);
			}

			#[inline]
			fn scale_columns(&mut self, source: &Self, diag: &Self::Col) {
				let p = source.ncols();
				for j in 0..p {
					let d = diag[j];
					let src_col = source.as_ref().col(j);
					let dst_col = self.as_mut().col_mut(j);
					faer::zip!(dst_col, src_col).for_each(|faer::unzip!(dst, src)| {
						*dst = d * *src;
					});
				}
			}

			// ── Allocating arithmetic ────────────────────────────────

			#[inline]
			fn mat_mul(&self, other: &Self) -> Self {
				self * other
			}

			#[inline]
			fn mat_vec(&self, v: &Self::Col) -> Self::Col {
				self * v
			}

			#[inline]
			fn add(&self, other: &Self) -> Self {
				self + other
			}

			#[inline]
			fn sub(&self, other: &Self) -> Self {
				self - other
			}

			#[inline]
			fn scale_by(&self, alpha: $t) -> Self {
				self * faer::Scale(alpha)
			}

			// ── In-place element-wise ────────────────────────────────

			#[inline]
			#[expect(
				clippy::float_cmp,
				reason = "β = 0 and β = 1 are exact flags of the BLAS convention"
			)]
			fn mat_axpy(&mut self, alpha: $t, x: &Self, beta: $t) {
				if beta == 0.0 {
					faer::zip!(self.as_mut(), x.as_ref()).for_each(|faer::unzip!(s, x)| {
						*s = alpha * *x;
					});
				} else if beta == 1.0 {
					faer::zip!(self.as_mut(), x.as_ref()).for_each(|faer::unzip!(s, x)| {
						*s += alpha * *x;
					});
				} else {
					faer::zip!(self.as_mut(), x.as_ref()).for_each(|faer::unzip!(s, x)| {
						*s = beta * *s + alpha * *x;
					});
				}
			}

			// ── In-place Matrix-Vector ───────────────────────────────

			#[inline]
			#[expect(
				clippy::float_cmp,
				reason = "β = 0 and β = 1 are exact flags of the BLAS convention"
			)]
			fn mat_vec_axpy(&self, alpha: $t, x: &Self::Col, beta: $t, y: &mut Self::Col) {
				let accum = if beta == 0.0 {
					faer::Accum::Replace
				} else {
					if beta != 1.0 {
						*y *= faer::Scale(beta);
					}
					faer::Accum::Add
				};
				faer::linalg::matmul::matmul(
					y.as_mut().as_mat_mut(),
					accum,
					self.as_ref(),
					x.as_ref().as_mat(),
					alpha,
					parallel_policy::gemv(self.nrows(), self.ncols()),
				);
			}

			#[inline]
			#[expect(
				clippy::float_cmp,
				reason = "β = 0 and β = 1 are exact flags of the BLAS convention"
			)]
			fn mat_t_vec_axpy(&self, alpha: $t, x: &Self::Col, beta: $t, y: &mut Self::Col) {
				let accum = if beta == 0.0 {
					faer::Accum::Replace
				} else {
					if beta != 1.0 {
						*y *= faer::Scale(beta);
					}
					faer::Accum::Add
				};
				faer::linalg::matmul::matmul(
					y.as_mut().as_mat_mut(),
					accum,
					self.as_ref().transpose(),
					x.as_ref().as_mat(),
					alpha,
					parallel_policy::gemv(self.ncols(), self.nrows()),
				);
			}

			#[inline]
			fn mat_vec_into(&self, x: &Self::Col, y: &mut Self::Col) {
				faer::linalg::matmul::matmul(
					y.as_mut().as_mat_mut(),
					faer::Accum::Replace,
					self.as_ref(),
					x.as_ref().as_mat(),
					1.0 as $t,
					parallel_policy::gemv(self.nrows(), self.ncols()),
				);
			}

			#[inline]
			fn ger(&mut self, alpha: $t, x: &Self::Col, y: &Self::Col) {
				let par = parallel_policy::gemm(self.nrows(), self.ncols(), 1);
				faer::linalg::matmul::matmul(
					self.as_mut(),
					faer::Accum::Add,
					x.as_ref().as_mat(),
					y.as_ref().as_mat().transpose(),
					alpha,
					par,
				);
			}

			#[inline]
			fn mat_component_mul_assign(&mut self, other: &Self) {
				faer::zip!(self.as_mut(), other.as_ref()).for_each(|faer::unzip!(s, o)| {
					*s *= *o;
				});
			}

			#[inline]
			fn add_assign(&mut self, other: &Self) {
				*self += other;
			}

			#[inline]
			fn sub_assign(&mut self, other: &Self) {
				*self -= other;
			}

			#[inline]
			fn add_transpose_of(&mut self, alpha: $t, src: &Self) {
				let src_t = src.as_ref().transpose();
				faer::zip!(self.as_mut(), src_t).for_each(|faer::unzip!(d, s)| {
					*d += alpha * *s;
				});
			}

			#[inline]
			fn transpose_into(&self, dst: &mut Self) {
				dst.as_mut().copy_from(self.as_ref().transpose());
			}

			// ── GEMM (view operands) ─────────────────────────────────

			#[inline]
			#[expect(
				clippy::float_cmp,
				reason = "β = 0 and β = 1 are exact flags of the BLAS convention"
			)]
			fn gemm(&mut self, alpha: $t, a: Self::View<'_>, b: Self::View<'_>, beta: $t) {
				let par = parallel_policy::gemm(self.nrows(), self.ncols(), a.ncols());
				if beta == 0.0 {
					faer::linalg::matmul::matmul(
						self.as_mut(),
						faer::Accum::Replace,
						a,
						b,
						alpha,
						par,
					);
				} else if beta == 1.0 {
					faer::linalg::matmul::matmul(self.as_mut(), faer::Accum::Add, a, b, alpha, par);
				} else {
					*self *= faer::Scale(beta);
					faer::linalg::matmul::matmul(self.as_mut(), faer::Accum::Add, a, b, alpha, par);
				}
			}

			#[inline]
			#[expect(
				clippy::float_cmp,
				reason = "β = 0 and β = 1 are exact flags of the BLAS convention"
			)]
			fn gemm_at(&mut self, alpha: $t, a: Self::View<'_>, b: Self::View<'_>, beta: $t) {
				let at = a.transpose();
				let par = parallel_policy::gemm(self.nrows(), self.ncols(), a.nrows());
				if beta == 0.0 {
					faer::linalg::matmul::matmul(
						self.as_mut(),
						faer::Accum::Replace,
						at,
						b,
						alpha,
						par,
					);
				} else if beta == 1.0 {
					faer::linalg::matmul::matmul(
						self.as_mut(),
						faer::Accum::Add,
						at,
						b,
						alpha,
						par,
					);
				} else {
					*self *= faer::Scale(beta);
					faer::linalg::matmul::matmul(
						self.as_mut(),
						faer::Accum::Add,
						at,
						b,
						alpha,
						par,
					);
				}
			}

			#[inline]
			#[expect(
				clippy::float_cmp,
				reason = "β = 0 and β = 1 are exact flags of the BLAS convention"
			)]
			fn gemm_bt(&mut self, alpha: $t, a: Self::View<'_>, b: Self::View<'_>, beta: $t) {
				let bt = b.transpose();
				let par = parallel_policy::gemm(self.nrows(), self.ncols(), a.ncols());
				if beta == 0.0 {
					faer::linalg::matmul::matmul(
						self.as_mut(),
						faer::Accum::Replace,
						a,
						bt,
						alpha,
						par,
					);
				} else if beta == 1.0 {
					faer::linalg::matmul::matmul(
						self.as_mut(),
						faer::Accum::Add,
						a,
						bt,
						alpha,
						par,
					);
				} else {
					*self *= faer::Scale(beta);
					faer::linalg::matmul::matmul(
						self.as_mut(),
						faer::Accum::Add,
						a,
						bt,
						alpha,
						par,
					);
				}
			}
		}
	};
}

impl_faer_matrix_ops!(f32);
impl_faer_matrix_ops!(f64);

// ═══════════════════════════════════════════════════════════════════════════
//  DecompositionOps for faer::Mat<T>
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_faer_decomposition_ops {
	($t:ty) => {
		impl DecompositionOps<$t> for Mat<$t> {
			type ScratchBuffer = MemBuffer;

			// ── QR helpers ───────────────────────────────────────────

			fn qr_h_factor_shape(nrows: usize, ncols: usize) -> (usize, usize) {
				let k = nrows.min(ncols);
				let block_size = factor::recommended_block_size::<$t>(nrows, ncols);
				(block_size, k)
			}

			fn create_qr_scratch(nrows: usize, ncols: usize) -> MemBuffer {
				let k = nrows.min(ncols);
				let block_size = factor::recommended_block_size::<$t>(nrows, ncols);

				let qr_req = factor::qr_in_place_scratch::<$t>(
					nrows,
					ncols,
					block_size,
					faer::get_global_parallelism(),
					Default::default(),
				);
				let apply_req =
					householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<$t>(
						nrows, block_size, k,
					);

				MemBuffer::new(StackReq::any_of(&[qr_req, apply_req]))
			}

			// ── QR ─────────────────────────────────
			#[inline]
			fn qr(
				&mut self,
				q: &mut Self,
				r: &mut Self,
				h_factor: &mut Self,
				scratch: &mut MemBuffer,
			) {
				let m = self.nrows();
				let n = self.ncols();
				let k = m.min(n);

				debug_assert_eq!((q.nrows(), q.ncols()), (m, k));
				debug_assert_eq!((r.nrows(), r.ncols()), (k, n));
				debug_assert_eq!(h_factor.ncols(), k);

				let mut stack = MemStack::new(scratch);

				factor::qr_in_place(
					self.as_mut(),
					h_factor.as_mut(),
					parallel_policy::qr(m, n),
					stack.rb_mut(),
					Default::default(),
				);

				r.fill(0.0 as $t);
				for j in 0..n {
					let i_end = (j + 1).min(k);
					for i in 0..i_end {
						r[(i, j)] = self[(i, j)];
					}
				}

				q.fill(0.0 as $t);
				for i in 0..k {
					q[(i, i)] = 1.0 as $t;
				}

				householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
					self.as_ref().subcols(0, k),
					h_factor.as_ref(),
					Conj::No,
					q.as_mut(),
					parallel_policy::qr(m, k),
					stack.rb_mut(),
				);
			}

			// ── Scratch for the other decompositions ─────────────────

			fn create_svd_scratch(nrows: usize, ncols: usize) -> MemBuffer {
				let k = nrows.min(ncols);
				MemBuffer::new(StackReq::all_of(&[
					temp_mat_scratch::<$t>(ncols, k),
					svd::svd_scratch::<$t>(
						nrows,
						ncols,
						ComputeSvdVectors::Thin,
						ComputeSvdVectors::Thin,
						faer::get_global_parallelism(),
						Default::default(),
					),
				]))
			}

			fn create_eigen_scratch(n: usize) -> MemBuffer {
				MemBuffer::new(evd::self_adjoint_evd_scratch::<$t>(
					n,
					ComputeEigenvectors::Yes,
					faer::get_global_parallelism(),
					Default::default(),
				))
			}

			fn create_cholesky_scratch(n: usize, rhs_ncols: usize) -> MemBuffer {
				MemBuffer::new(StackReq::all_of(&[
					temp_mat_scratch::<$t>(n, n),
					StackReq::any_of(&[
						llt::factor::cholesky_in_place_scratch::<$t>(
							n,
							Par::Seq,
							Default::default(),
						),
						llt::solve::solve_in_place_scratch::<$t>(n, rhs_ncols, Par::Seq),
					]),
				]))
			}

			// ── SVD ──────────────────────────────────────────────────
			#[inline]
			fn svd(&self, u: &mut Self, s: &mut Col<$t>, vt: &mut Self, scratch: &mut MemBuffer) {
				let m = self.nrows();
				let n = self.ncols();
				let k = m.min(n);

				debug_assert_eq!((u.nrows(), u.ncols()), (m, k));
				debug_assert_eq!(s.nrows(), k);
				debug_assert_eq!((vt.nrows(), vt.ncols()), (k, n));

				let mut stack = MemStack::new(scratch);
				let (mut v, stack) = temp_mat_zeroed::<$t, _, _>(n, k, stack.rb_mut());
				let mut v = v.as_mat_mut();
				svd::svd(
					self.as_ref(),
					s.as_diagonal_mut(),
					Some(u.as_mut()),
					Some(v.rb_mut()),
					parallel_policy::qr(m, n),
					stack,
					Default::default(),
				)
				.expect("the SVD iteration converges for finite matrices");
				vt.as_mut().copy_from(v.transpose());
			}

			// ── Symmetric Eigen ──────────────────────────────────────
			#[inline]
			fn symmetric_eigen(
				&self,
				eigenvalues: &mut Col<$t>,
				eigenvectors: &mut Self,
				scratch: &mut MemBuffer,
			) {
				let n = self.nrows();
				debug_assert_eq!(self.ncols(), n);
				debug_assert_eq!(eigenvalues.nrows(), n);
				debug_assert_eq!((eigenvectors.nrows(), eigenvectors.ncols()), (n, n));

				let mut stack = MemStack::new(scratch);
				evd::self_adjoint_evd(
					self.as_ref(),
					eigenvalues.as_diagonal_mut(),
					Some(eigenvectors.as_mut()),
					parallel_policy::qr(n, n),
					stack.rb_mut(),
					Default::default(),
				)
				.expect("the eigenvalue iteration converges for finite matrices");
			}

			// ── Cholesky ─────────────────────────────────────────────
			#[inline]
			fn cholesky(&self, l: &mut Self, scratch: &mut MemBuffer) -> bool {
				let n = self.nrows();
				debug_assert_eq!(self.ncols(), n);
				debug_assert_eq!((l.nrows(), l.ncols()), (n, n));

				l.as_mut().copy_from(self.as_ref());
				let mut stack = MemStack::new(scratch);
				let factored = llt::factor::cholesky_in_place(
					l.as_mut(),
					LltRegularization::default(),
					Par::Seq,
					stack.rb_mut(),
					Default::default(),
				)
				.is_ok();
				// The factorisation leaves the strict upper triangle untouched.
				for j in 1..n {
					for i in 0..j {
						l[(i, j)] = 0.0 as $t;
					}
				}
				factored
			}

			// ── Inverse ──────────────────────────────────────────────
			#[inline]
			fn inverse(&self, result: &mut Self) -> bool {
				debug_assert_eq!(self.nrows(), self.ncols());
				result.as_mut().copy_from(self.partial_piv_lu().inverse());
				// LU with partial pivoting does not report singularity: a zero
				// pivot shows up as non-finite entries in the inverse.
				result.as_ref().is_all_finite()
			}

			// ── Cholesky Solve ───────────────────────────────────────
			#[inline]
			fn cholesky_solve(
				&self,
				rhs: &Self,
				result: &mut Self,
				scratch: &mut MemBuffer,
			) -> bool {
				let n = self.nrows();
				debug_assert_eq!(self.ncols(), n);
				debug_assert_eq!(rhs.nrows(), n);
				debug_assert_eq!((result.nrows(), result.ncols()), (n, rhs.ncols()));

				let mut stack = MemStack::new(scratch);
				let (mut l, stack) = temp_mat_zeroed::<$t, _, _>(n, n, stack.rb_mut());
				let mut l = l.as_mat_mut();
				l.copy_from(self.as_ref());
				if llt::factor::cholesky_in_place(
					l.rb_mut(),
					LltRegularization::default(),
					Par::Seq,
					&mut *stack,
					Default::default(),
				)
				.is_err()
				{
					return false;
				}
				result.as_mut().copy_from(rhs.as_ref());
				llt::solve::solve_in_place(l.rb(), result.as_mut(), Par::Seq, stack);
				true
			}
		}
	};
}

impl_faer_decomposition_ops!(f32);
impl_faer_decomposition_ops!(f64);

// ═══════════════════════════════════════════════════════════════════════════
//  ElementWise for faer types (used by the Jacobi preconditioner)
// ═══════════════════════════════════════════════════════════════════════════

macro_rules! impl_faer_element_wise {
	($t:ty) => {
		impl ElementWise<$t> for Col<$t> {
			#[inline]
			fn ew_len(&self) -> usize {
				self.nrows()
			}

			fn ew_copy_from_slice(&mut self, data: &[$t]) {
				assert_eq!(data.len(), self.nrows(), "ElementWise: length mismatch");
				self.as_mut().copy_from(ColRef::from_slice(data));
			}

			#[inline]
			fn ew_div_assign(&mut self, other: &Self) {
				faer::zip!(self.as_mut(), other.as_ref()).for_each(|faer::unzip!(s, o)| *s /= *o);
			}

			#[inline]
			fn ew_clamp_min(&mut self, min: $t) {
				faer::zip!(self.as_mut()).for_each(|faer::unzip!(s)| *s = s.max(min));
			}
		}

		impl ElementWise<$t> for Mat<$t> {
			#[inline]
			fn ew_len(&self) -> usize {
				self.nrows() * self.ncols()
			}

			fn ew_copy_from_slice(&mut self, data: &[$t]) {
				let (m, n) = (self.nrows(), self.ncols());
				assert_eq!(data.len(), m * n, "ElementWise: length mismatch");
				self.as_mut()
					.copy_from(faer::MatRef::from_column_major_slice(data, m, n));
			}

			#[inline]
			fn ew_div_assign(&mut self, other: &Self) {
				faer::zip!(self.as_mut(), other.as_ref()).for_each(|faer::unzip!(s, o)| *s /= *o);
			}

			#[inline]
			fn ew_clamp_min(&mut self, min: $t) {
				faer::zip!(self.as_mut()).for_each(|faer::unzip!(s)| *s = s.max(min));
			}
		}
	};
}

impl_faer_element_wise!(f32);
impl_faer_element_wise!(f64);

// ═══════════════════════════════════════════════════════════════════════════
//  Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn test_vector_basic() {
		let v = <Col<f64> as VectorOps<f64>>::from_fn(3, |i| (i + 1) as f64);
		assert_eq!(VectorView::len(&v), 3);
		assert!((VectorView::get(&v, 0) - 1.0).abs() < 1e-14);
		assert!((VectorView::norm_squared(&v) - 14.0).abs() < 1e-14);
	}

	#[test]
	fn test_vector_dot() {
		let a = <Col<f64> as VectorOps<f64>>::from_slice(&[1.0, 2.0, 3.0]);
		let b = <Col<f64> as VectorOps<f64>>::from_slice(&[4.0, 5.0, 6.0]);
		assert!((VectorView::dot(&a, &b) - 32.0).abs() < 1e-14);
	}

	#[test]
	fn test_colref_view_dot() {
		let a = <Col<f64> as VectorOps<f64>>::from_slice(&[1.0, 2.0, 3.0]);
		let b = <Col<f64> as VectorOps<f64>>::from_slice(&[4.0, 5.0, 6.0]);
		let ar = a.as_ref();
		let br = b.as_ref();
		assert!((VectorView::dot(&ar, &br) - 32.0).abs() < 1e-14);
	}

	#[test]
	fn test_matrix_identity() {
		let m = <Mat<f64> as MatrixOps<f64>>::identity(3);
		assert_eq!(MatrixView::nrows(&m), 3);
		assert!((MatrixView::trace(&m) - 3.0).abs() < 1e-14);
	}

	#[test]
	fn test_column_view_zero_alloc() {
		let m = <Mat<f64> as MatrixOps<f64>>::from_fn(3, 2, |i, j| (i + j * 3 + 1) as f64);
		let col0 = m.column(0);
		assert!((VectorView::get(&col0, 0) - 1.0).abs() < 1e-14);
		assert!((VectorView::get(&col0, 2) - 3.0).abs() < 1e-14);
		let col1 = m.column(1);
		assert!((VectorView::get(&col1, 0) - 4.0).abs() < 1e-14);
	}

	#[test]
	fn test_columns_view_zero_alloc() {
		let m = <Mat<f64> as MatrixOps<f64>>::from_fn(3, 4, |i, j| (i + j * 3) as f64);
		let sub = m.columns(1, 2);
		assert_eq!(MatrixView::nrows(&sub), 3);
		assert_eq!(MatrixView::ncols(&sub), 2);
		assert!((MatrixView::get(&sub, 0, 0) - 3.0).abs() < 1e-14);
	}

	#[test]
	fn test_gemm_with_views() {
		let a = <Mat<f64> as MatrixOps<f64>>::identity(3);
		let b = <Mat<f64> as MatrixOps<f64>>::from_fn(3, 2, |i, j| (i + j * 3 + 1) as f64);
		let mut c = <Mat<f64> as MatrixOps<f64>>::zeros(3, 2);
		c.gemm(1.0, a.as_view(), b.as_view(), 0.0);
		assert!((MatrixView::get(&c, 0, 0) - 1.0).abs() < 1e-14);
		assert!((MatrixView::get(&c, 2, 1) - 6.0).abs() < 1e-14);
	}

	#[test]
	fn test_gemm_at_with_views() {
		let a = <Mat<f64> as MatrixOps<f64>>::identity(3);
		let b = <Mat<f64> as MatrixOps<f64>>::from_fn(3, 2, |i, j| (i + j * 3 + 1) as f64);
		let mut c = <Mat<f64> as MatrixOps<f64>>::zeros(3, 2);
		c.gemm_at(1.0, a.as_view(), b.as_view(), 0.0);
		assert!((MatrixView::get(&c, 0, 0) - 1.0).abs() < 1e-14);
	}

	#[test]
	fn test_matrix_mul() {
		let a = <Mat<f64> as MatrixOps<f64>>::identity(3);
		let v = <Col<f64> as VectorOps<f64>>::from_slice(&[1.0, 2.0, 3.0]);
		let r = MatrixOps::mat_vec(&a, &v);
		assert!((VectorView::get(&r, 0) - 1.0).abs() < 1e-14);
		assert!((VectorView::get(&r, 2) - 3.0).abs() < 1e-14);
	}

	#[test]
	fn test_svd() {
		let a = Mat::<f64>::from_fn(4, 3, |i, j| {
			(i * 3 + j) as f64 + f64::from(u8::from(i == j))
		});
		let mut u = Mat::<f64>::zeros(4, 3);
		let mut s = Col::<f64>::zeros(3);
		let mut vt = Mat::<f64>::zeros(3, 3);
		let mut scratch = <Mat<f64> as DecompositionOps<f64>>::create_svd_scratch(4, 3);
		DecompositionOps::svd(&a, &mut u, &mut s, &mut vt, &mut scratch);
		assert!(
			s[0] >= s[1] && s[1] >= s[2],
			"singular values not sorted: {s:?}"
		);
		let mut us = Mat::<f64>::zeros(4, 3);
		us.scale_columns(&u, &s);
		let rebuilt = MatrixOps::mat_mul(&us, &vt);
		for i in 0..4 {
			for j in 0..3 {
				assert!((rebuilt[(i, j)] - a[(i, j)]).abs() < 1e-12);
			}
		}
	}

	#[test]
	fn test_cholesky() {
		let a = Mat::<f64>::from_fn(3, 3, |i, j| {
			[[4.0, 2.0, 1.0], [2.0, 5.0, 3.0], [1.0, 3.0, 6.0]][i][j]
		});
		let mut l = Mat::<f64>::from_fn(3, 3, |_, _| f64::NAN);
		let mut scratch = <Mat<f64> as DecompositionOps<f64>>::create_cholesky_scratch(3, 3);
		assert!(DecompositionOps::cholesky(&a, &mut l, &mut scratch));
		assert!(
			(0..3).all(|j| (0..j).all(|i| l[(i, j)] == 0.0)),
			"L is not lower triangular"
		);
		let llt = MatrixOps::mat_mul(&l, &l.transpose_to_owned());
		for i in 0..3 {
			for j in 0..3 {
				assert!((llt[(i, j)] - a[(i, j)]).abs() < 1e-12);
			}
		}
		let indefinite = Mat::<f64>::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 2.0 });
		let mut l = Mat::<f64>::zeros(2, 2);
		assert!(!DecompositionOps::cholesky(
			&indefinite,
			&mut l,
			&mut scratch
		));
	}

	/// With their scratch created, the decompositions do not allocate.
	#[test]
	fn decompositions_do_not_allocate() {
		let n = 6;
		let a = Mat::<f64>::from_fn(n, n, |i, j| {
			if i == j {
				10.0
			} else {
				1.0 / (1 + i + j) as f64
			}
		});
		let (mut u, mut s, mut vt) = (Mat::zeros(n, n), Col::zeros(n), Mat::zeros(n, n));
		let (mut values, mut vectors) = (Col::zeros(n), Mat::zeros(n, n));
		let (mut l, mut x) = (Mat::zeros(n, n), Mat::zeros(n, n));
		let mut svd_scratch = <Mat<f64> as DecompositionOps<f64>>::create_svd_scratch(n, n);
		let mut eigen_scratch = <Mat<f64> as DecompositionOps<f64>>::create_eigen_scratch(n);
		let mut cholesky_scratch =
			<Mat<f64> as DecompositionOps<f64>>::create_cholesky_scratch(n, n);
		let info = allocation_counter::measure(|| {
			DecompositionOps::svd(&a, &mut u, &mut s, &mut vt, &mut svd_scratch);
			DecompositionOps::symmetric_eigen(&a, &mut values, &mut vectors, &mut eigen_scratch);
			assert!(DecompositionOps::cholesky(
				&a,
				&mut l,
				&mut cholesky_scratch
			));
			assert!(DecompositionOps::cholesky_solve(
				&a,
				&a,
				&mut x,
				&mut cholesky_scratch
			));
		});
		assert_eq!(info.count_total, 0);
	}

	#[test]
	fn test_symmetric_eigen() {
		let diag = <Col<f64> as VectorOps<f64>>::from_slice(&[3.0, 1.0, 2.0]);
		let m = <Mat<f64> as MatrixOps<f64>>::from_diagonal(&diag);
		let mut eigenvalues = Col::<f64>::zeros(3);
		let mut eigenvectors = Mat::<f64>::zeros(3, 3);
		DecompositionOps::symmetric_eigen(
			&m,
			&mut eigenvalues,
			&mut eigenvectors,
			&mut <Mat<f64> as DecompositionOps<f64>>::create_eigen_scratch(3),
		);
		let mut eigs: Vec<f64> = VectorView::iter(&eigenvalues).collect();
		eigs.sort_by(|a, b| a.partial_cmp(b).unwrap());
		assert!((eigs[0] - 1.0).abs() < 1e-10);
		assert!((eigs[1] - 2.0).abs() < 1e-10);
		assert!((eigs[2] - 3.0).abs() < 1e-10);
	}

	#[test]
	fn test_vector_add_sub() {
		let a = <Col<f64> as VectorOps<f64>>::from_slice(&[1.0, 2.0, 3.0]);
		let b = <Col<f64> as VectorOps<f64>>::from_slice(&[4.0, 5.0, 6.0]);
		let sum = VectorOps::add(&a, &b);
		assert!((VectorView::get(&sum, 0) - 5.0).abs() < 1e-14);
		assert!((VectorView::get(&sum, 2) - 9.0).abs() < 1e-14);
		let diff = VectorOps::sub(&a, &b);
		assert!((VectorView::get(&diff, 0) - (-3.0)).abs() < 1e-14);
		let neg = VectorOps::neg(&a);
		assert!((VectorView::get(&neg, 1) - (-2.0)).abs() < 1e-14);
	}

	#[test]
	fn test_vector_component_mul() {
		let a = <Col<f64> as VectorOps<f64>>::from_slice(&[2.0, 3.0, 4.0]);
		let b = <Col<f64> as VectorOps<f64>>::from_slice(&[5.0, 6.0, 7.0]);
		let c = VectorOps::component_mul(&a, &b);
		assert!((VectorView::get(&c, 0) - 10.0).abs() < 1e-14);
		assert!((VectorView::get(&c, 1) - 18.0).abs() < 1e-14);
	}

	#[test]
	fn test_matrix_column_as_mut_slice() {
		let mut m = <Mat<f64> as MatrixOps<f64>>::from_fn(3, 2, |i, j| (i + j * 3) as f64);
		let col = MatrixOps::column_as_mut_slice(&mut m, 1);
		assert!((col[0] - 3.0).abs() < 1e-14);
		col[0] = 99.0;
		assert!((MatrixView::get(&m, 0, 1) - 99.0).abs() < 1e-14);
	}

	#[test]
	fn test_matrix_from_column_slice() {
		let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
		let m = <Mat<f64> as MatrixOps<f64>>::from_column_slice(3, 2, &data);
		assert!((MatrixView::get(&m, 0, 0) - 1.0).abs() < 1e-14);
		assert!((MatrixView::get(&m, 2, 0) - 3.0).abs() < 1e-14);
		assert!((MatrixView::get(&m, 0, 1) - 4.0).abs() < 1e-14);
	}

	#[test]
	fn test_cholesky_solve() {
		let a = <Mat<f64> as MatrixOps<f64>>::from_fn(2, 2, |i, j| [[4.0, 2.0], [2.0, 3.0]][i][j]);
		let b = <Mat<f64> as MatrixOps<f64>>::identity(2);
		let mut x = <Mat<f64> as MatrixOps<f64>>::zeros(2, 2);
		assert!(DecompositionOps::cholesky_solve(
			&a,
			&b,
			&mut x,
			&mut <Mat<f64> as DecompositionOps<f64>>::create_cholesky_scratch(2, 2),
		));
		let ax = MatrixOps::mat_mul(&a, &x);
		for i in 0..2 {
			for j in 0..2 {
				let expected = if i == j { 1.0 } else { 0.0 };
				assert!((MatrixView::get(&ax, i, j) - expected).abs() < 1e-10);
			}
		}
	}

	#[test]
	fn test_backend_type() {
		type V = <FaerBackend as LinAlgBackend<f64>>::Vector;
		type M = <FaerBackend as LinAlgBackend<f64>>::Matrix;
		let v = V::zeros(5);
		let m = <M as MatrixOps<f64>>::identity(3);
		assert_eq!(VectorView::len(&v), 5);
		assert_eq!(MatrixView::nrows(&m), 3);
	}

	#[test]
	fn test_element_wise_col() {
		let mut v = <Col<f64> as VectorOps<f64>>::from_slice(&[2.0, 6.0, 12.0]);
		let d = <Col<f64> as VectorOps<f64>>::from_slice(&[1.0, 2.0, 3.0]);
		ElementWise::ew_div_assign(&mut v, &d);
		assert!((v[0] - 2.0).abs() < 1e-14);
		assert!((v[1] - 3.0).abs() < 1e-14);
		assert!((v[2] - 4.0).abs() < 1e-14);
		ElementWise::ew_clamp_min(&mut v, 3.5);
		assert_eq!((v[0], v[1], v[2]), (3.5, 3.5, 4.0));
	}

	/// A 5×3 matrix has a padded column stride in faer: whole-matrix slices
	/// are impossible, every entry-wise operation must go column by column.
	#[test]
	fn test_element_wise_mat_with_padded_stride() {
		let mut m = <Mat<f64> as MatrixOps<f64>>::zeros(5, 3);
		let data: Vec<f64> = (1..=15).map(f64::from).collect();
		ElementWise::ew_copy_from_slice(&mut m, &data);
		for j in 0..3 {
			for i in 0..5 {
				assert_eq!(MatrixView::get(&m, i, j), data[j * 5 + i]);
			}
		}
		let d = <Mat<f64> as MatrixOps<f64>>::from_fn(5, 3, |_, _| 2.0);
		ElementWise::ew_div_assign(&mut m, &d);
		assert_eq!(MatrixView::get(&m, 4, 2), 7.5);

		MatrixOps::map_mut(&mut m, |x| 2.0 * x);
		let total = MatrixView::fold(&m, 0.0, |acc, x| acc + x);
		assert!((total - 120.0).abs() < 1e-12);
	}

	#[test]
	fn test_frobenius_dot_matches_definition() {
		let a = <Mat<f64> as MatrixOps<f64>>::from_fn(7, 3, |i, j| (i as f64) - 2.0 * (j as f64));
		let b = <Mat<f64> as MatrixOps<f64>>::from_fn(7, 3, |i, j| 0.5 * (i * j) as f64 + 1.0);
		let mut expected = 0.0;
		for j in 0..3 {
			for i in 0..7 {
				expected += a[(i, j)] * b[(i, j)];
			}
		}
		assert!((MatrixView::frobenius_dot(&a, &b) - expected).abs() < 1e-12);
	}

	/// The lower triangle of this non-symmetric matrix is SPD: a
	/// Cholesky-first inverse would silently invert a different matrix.
	#[test]
	fn test_inverse_of_non_symmetric_matrix() {
		let a = <Mat<f64> as MatrixOps<f64>>::from_fn(3, 3, |i, j| match (i, j) {
			(0, 0) | (1, 1) | (2, 2) => 4.0,
			(0, 2) => 3.0,
			(1, 0) => 1.0,
			_ => 0.5,
		});
		let mut inv = <Mat<f64> as MatrixOps<f64>>::zeros(3, 3);
		assert!(DecompositionOps::inverse(&a, &mut inv));
		let prod = &a * &inv;
		for i in 0..3 {
			for j in 0..3 {
				let expected = if i == j { 1.0 } else { 0.0 };
				assert!((prod[(i, j)] - expected).abs() < 1e-12);
			}
		}
	}

	#[test]
	fn test_inverse_reports_singular_matrix() {
		let a = <Mat<f64> as MatrixOps<f64>>::from_fn(2, 2, |i, j| ((i + 1) * (j + 1)) as f64);
		let mut inv = <Mat<f64> as MatrixOps<f64>>::zeros(2, 2);
		assert!(!DecompositionOps::inverse(&a, &mut inv));
	}
}
