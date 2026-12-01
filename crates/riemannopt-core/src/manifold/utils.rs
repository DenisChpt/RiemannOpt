//! Helpers shared by the manifold implementations.

use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::{
	linalg::{MatrixOps, VectorOps},
	types::Scalar,
};

/// Draws one sample of the standard normal distribution N(0, 1).
#[inline]
pub(crate) fn standard_normal<T: Scalar, R: Rng + ?Sized>(rng: &mut R) -> T {
	let x: f64 = StandardNormal.sample(rng);
	<T as Scalar>::from_f64(x)
}

/// Overwrites every entry of `v` with an independent N(0, 1) sample.
pub(crate) fn fill_normal_vector<T: Scalar, V: VectorOps<T>, R: Rng + ?Sized>(
	v: &mut V,
	rng: &mut R,
) {
	v.map_mut(|_| standard_normal(rng));
}

/// Overwrites every entry of `m` with an independent N(0, 1) sample.
pub(crate) fn fill_normal_matrix<T: Scalar, M: MatrixOps<T>, R: Rng + ?Sized>(
	m: &mut M,
	rng: &mut R,
) {
	m.map_mut(|_| standard_normal(rng));
}

/// Replaces the leading `size`×`size` block of `mat` by its symmetric part
/// (A + Aᵀ)/2.
pub(crate) fn symmetrize_in_place<T: Scalar, M: MatrixOps<T>>(mat: &mut M, size: usize) {
	let half = <T as Scalar>::from_f64(0.5);
	for j in 0..size {
		for i in j + 1..size {
			let avg = half * (mat.get(i, j) + mat.get(j, i));
			*mat.get_mut(i, j) = avg;
			*mat.get_mut(j, i) = avg;
		}
	}
}

/// Solves A[..k, ..k] · z = rhs[..k] in place by Gaussian elimination with
/// partial pivoting, for the leading k×k block of `a`; the solution
/// overwrites `rhs[..k]`. `lu` must have at least k rows and columns and
/// is used as scratch.
///
/// Returns `false` if the block is singular to working precision.
pub(crate) fn solve_leading_block<T: Scalar, M: MatrixOps<T>, V: VectorOps<T>>(
	a: &M,
	k: usize,
	lu: &mut M,
	rhs: &mut V,
) -> bool {
	for j in 0..k {
		for i in 0..k {
			*lu.get_mut(i, j) = a.get(i, j);
		}
	}
	let scale = (0..k)
		.flat_map(|j| (0..k).map(move |i| (i, j)))
		.fold(T::zero(), |m, (i, j)| m.max(lu.get(i, j).abs()));
	let tiny = scale * T::EPSILON * <T as crate::linalg::RealScalar>::from_usize(k.max(1));
	for col in 0..k {
		let pivot_row = (col..k)
			.max_by(|&r, &s| {
				lu.get(r, col)
					.abs()
					.partial_cmp(&lu.get(s, col).abs())
					.unwrap_or(std::cmp::Ordering::Equal)
			})
			.unwrap_or(col);
		if lu.get(pivot_row, col).abs() <= tiny {
			return false;
		}
		if pivot_row != col {
			for j in col..k {
				let (top, bottom) = (lu.get(col, j), lu.get(pivot_row, j));
				*lu.get_mut(col, j) = bottom;
				*lu.get_mut(pivot_row, j) = top;
			}
			let (top, bottom) = (rhs.get(col), rhs.get(pivot_row));
			*rhs.get_mut(col) = bottom;
			*rhs.get_mut(pivot_row) = top;
		}
		let pivot = lu.get(col, col);
		for row in col + 1..k {
			let factor = lu.get(row, col) / pivot;
			for j in col + 1..k {
				let value = lu.get(row, j) - factor * lu.get(col, j);
				*lu.get_mut(row, j) = value;
			}
			let value = rhs.get(row) - factor * rhs.get(col);
			*rhs.get_mut(row) = value;
		}
	}
	for row in (0..k).rev() {
		let mut sum = rhs.get(row);
		for j in row + 1..k {
			sum -= lu.get(row, j) * rhs.get(j);
		}
		*rhs.get_mut(row) = sum / lu.get(row, row);
	}
	true
}

/// Inverts the leading k×k block of `a` into the leading block of `inv` by
/// Gauss–Jordan elimination with partial pivoting, using `lu` as scratch.
///
/// Returns `false` if the block is singular to working precision.
pub(crate) fn invert_leading_block<T: Scalar, M: MatrixOps<T>>(
	a: &M,
	k: usize,
	lu: &mut M,
	inv: &mut M,
) -> bool {
	let mut scale = T::zero();
	for j in 0..k {
		for i in 0..k {
			let v = a.get(i, j);
			*lu.get_mut(i, j) = v;
			*inv.get_mut(i, j) = if i == j { T::one() } else { T::zero() };
			scale = scale.max(v.abs());
		}
	}
	let tiny = scale * T::EPSILON * <T as crate::linalg::RealScalar>::from_usize(k.max(1));
	for col in 0..k {
		let mut pivot_row = col;
		for r in col + 1..k {
			if lu.get(r, col).abs() > lu.get(pivot_row, col).abs() {
				pivot_row = r;
			}
		}
		if lu.get(pivot_row, col).abs() <= tiny {
			return false;
		}
		if pivot_row != col {
			for j in 0..k {
				let (top, bottom) = (lu.get(col, j), lu.get(pivot_row, j));
				*lu.get_mut(col, j) = bottom;
				*lu.get_mut(pivot_row, j) = top;
				let (top, bottom) = (inv.get(col, j), inv.get(pivot_row, j));
				*inv.get_mut(col, j) = bottom;
				*inv.get_mut(pivot_row, j) = top;
			}
		}
		let pivot_inv = lu.get(col, col).recip();
		for j in 0..k {
			let (l, v) = (lu.get(col, j) * pivot_inv, inv.get(col, j) * pivot_inv);
			*lu.get_mut(col, j) = l;
			*inv.get_mut(col, j) = v;
		}
		for row in 0..k {
			if row == col {
				continue;
			}
			let factor = lu.get(row, col);
			if factor == T::zero() {
				continue;
			}
			for j in 0..k {
				let l = lu.get(row, j) - factor * lu.get(col, j);
				*lu.get_mut(row, j) = l;
				let v = inv.get(row, j) - factor * inv.get(col, j);
				*inv.get_mut(row, j) = v;
			}
		}
	}
	true
}
