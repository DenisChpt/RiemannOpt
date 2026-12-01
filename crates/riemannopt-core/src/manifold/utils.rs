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
