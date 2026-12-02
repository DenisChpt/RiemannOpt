//! Shared helpers for the integration tests: seeded data generators and the
//! ambient embedding of every manifold, used to state geometric properties
//! in coordinates.

#![allow(dead_code, reason = "each test crate uses part of the helpers")]

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use riemannopt_core::linalg::{FaerBackend, LinAlgBackend, MatrixOps, VectorView};
use riemannopt_core::manifold::psd_cone::PSDCone;
use riemannopt_core::manifold::{
	Euclidean, FixedRank, Grassmann, Hyperbolic, Manifold, Oblique, Product, SPD, Sphere, Stiefel,
};

pub type B = FaerBackend;
pub type Vec64 = <B as LinAlgBackend<f64>>::Vector;
pub type Mat64 = <B as LinAlgBackend<f64>>::Matrix;

/// Deterministic generator: every test owns its seed.
pub fn rng(seed: u64) -> StdRng {
	StdRng::seed_from_u64(seed)
}

pub fn normal(rng: &mut StdRng) -> f64 {
	StandardNormal.sample(rng)
}

pub fn random_vector(rng: &mut StdRng, n: usize) -> Vec64 {
	Vec64::from_fn(n, |_| normal(rng))
}

pub fn random_matrix(rng: &mut StdRng, rows: usize, cols: usize) -> Mat64 {
	Mat64::from_fn(rows, cols, |_, _| normal(rng))
}

pub fn random_symmetric(rng: &mut StdRng, n: usize) -> Mat64 {
	let a = random_matrix(rng, n, n);
	Mat64::from_fn(n, n, |i, j| f64::midpoint(a[(i, j)], a[(j, i)]))
}

/// AᵀA/n + I: symmetric positive definite and well conditioned.
pub fn random_spd(rng: &mut StdRng, n: usize) -> Mat64 {
	let a = random_matrix(rng, n, n);
	let mut s = Mat64::zeros(n, n);
	s.gemm_at(1.0 / n as f64, a.as_view(), a.as_view(), 0.0);
	for i in 0..n {
		s[(i, i)] += 1.0;
	}
	s
}

/// Eigenvalues of a symmetric matrix, ascending.
pub fn eigenvalues(a: &Mat64) -> Vec<f64> {
	let n = a.nrows();
	let mut values = Vec64::zeros(n);
	let mut vectors = Mat64::zeros(n, n);
	let mut scratch =
		<Mat64 as riemannopt_core::linalg::DecompositionOps<f64>>::create_eigen_scratch(n);
	riemannopt_core::linalg::DecompositionOps::symmetric_eigen(
		a,
		&mut values,
		&mut vectors,
		&mut scratch,
	);
	(0..n).map(|i| values[i]).collect()
}

fn vec_coords(v: &Vec64) -> Vec<f64> {
	VectorView::iter(v).collect()
}

fn mat_coords(m: &Mat64) -> Vec<f64> {
	let mut out = Vec::with_capacity(m.nrows() * m.ncols());
	for j in 0..m.ncols() {
		for i in 0..m.nrows() {
			out.push(m[(i, j)]);
		}
	}
	out
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
	assert_eq!(a.len(), b.len());
	a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm(a: &[f64]) -> f64 {
	dot(a, a).sqrt()
}

pub fn dist(a: &[f64], b: &[f64]) -> f64 {
	assert_eq!(a.len(), b.len());
	a.iter()
		.zip(b)
		.map(|(x, y)| (x - y) * (x - y))
		.sum::<f64>()
		.sqrt()
}

/// A manifold seen through an embedding into a Euclidean space Rᴺ.
pub trait Ambient: Manifold<f64> {
	/// Coordinates of a point in Rᴺ.
	fn point_coords(&self, x: &Self::Point) -> Vec<f64>;

	/// Coordinates in Rᴺ of a tangent vector at `x` (the differential of
	/// the embedding).
	fn tangent_coords(&self, x: &Self::Point, v: &Self::TangentVector) -> Vec<f64>;

	/// A random element of the ambient representation of tangent vectors, if
	/// that representation is the embedding space itself (then it doubles as
	/// a Euclidean gradient).
	fn random_ambient(&self, rng: &mut StdRng) -> Option<Self::TangentVector>;

	/// Whether the metric is the Euclidean inner product of the ambient
	/// coordinates restricted to tangent spaces (Riemannian submanifold).
	fn induced_metric(&self) -> bool;

	/// Whether `inverse_retract` is the exact inverse of `retract`.
	fn exact_inverse_retraction(&self) -> bool;
}

impl Ambient for Euclidean<f64, B> {
	fn point_coords(&self, x: &Vec64) -> Vec<f64> {
		vec_coords(x)
	}
	fn tangent_coords(&self, _x: &Vec64, v: &Vec64) -> Vec<f64> {
		vec_coords(v)
	}
	fn random_ambient(&self, rng: &mut StdRng) -> Option<Vec64> {
		Some(random_vector(rng, self.dimension()))
	}
	fn induced_metric(&self) -> bool {
		true
	}
	fn exact_inverse_retraction(&self) -> bool {
		true
	}
}

impl Ambient for Sphere<f64, B> {
	fn point_coords(&self, x: &Vec64) -> Vec<f64> {
		vec_coords(x)
	}
	fn tangent_coords(&self, _x: &Vec64, v: &Vec64) -> Vec<f64> {
		vec_coords(v)
	}
	fn random_ambient(&self, rng: &mut StdRng) -> Option<Vec64> {
		Some(random_vector(rng, self.ambient_dimension()))
	}
	fn induced_metric(&self) -> bool {
		true
	}
	fn exact_inverse_retraction(&self) -> bool {
		true
	}
}

impl Ambient for Hyperbolic<f64, B> {
	fn point_coords(&self, x: &Vec64) -> Vec<f64> {
		vec_coords(x)
	}
	fn tangent_coords(&self, _x: &Vec64, v: &Vec64) -> Vec<f64> {
		vec_coords(v)
	}
	fn random_ambient(&self, rng: &mut StdRng) -> Option<Vec64> {
		Some(random_vector(rng, self.dimension()))
	}
	fn induced_metric(&self) -> bool {
		false
	}
	fn exact_inverse_retraction(&self) -> bool {
		true
	}
}

impl Ambient for PSDCone<f64, B> {
	fn point_coords(&self, x: &Vec64) -> Vec<f64> {
		vec_coords(x)
	}
	fn tangent_coords(&self, _x: &Vec64, v: &Vec64) -> Vec<f64> {
		vec_coords(v)
	}
	fn random_ambient(&self, rng: &mut StdRng) -> Option<Vec64> {
		Some(random_vector(rng, self.dimension()))
	}
	fn induced_metric(&self) -> bool {
		true
	}
	fn exact_inverse_retraction(&self) -> bool {
		// Exact in the interior of the cone, where the projection is the identity.
		true
	}
}

macro_rules! matrix_ambient {
	($manifold:ty, $induced:expr, $exact_inverse:expr) => {
		impl Ambient for $manifold {
			fn point_coords(&self, x: &Mat64) -> Vec<f64> {
				mat_coords(x)
			}
			fn tangent_coords(&self, _x: &Mat64, v: &Mat64) -> Vec<f64> {
				mat_coords(v)
			}
			fn random_ambient(&self, rng: &mut StdRng) -> Option<Mat64> {
				let proto = self.allocate_point();
				Some(random_matrix(rng, proto.nrows(), proto.ncols()))
			}
			fn induced_metric(&self) -> bool {
				$induced
			}
			fn exact_inverse_retraction(&self) -> bool {
				$exact_inverse
			}
		}
	};
}

matrix_ambient!(Stiefel<f64, B>, true, true);
matrix_ambient!(Grassmann<f64, B>, true, true);
matrix_ambient!(Oblique<f64, B>, true, true);
matrix_ambient!(SPD<f64, B>, false, true);

impl Ambient for FixedRank<f64, B> {
	fn point_coords(&self, x: &Self::Point) -> Vec<f64> {
		mat_coords(&self.to_matrix(x))
	}
	/// Z = (U M + U_p) Vᵀ + U V_pᵀ
	fn tangent_coords(&self, x: &Self::Point, v: &Self::TangentVector) -> Vec<f64> {
		let (m, n, _) = self.matrix_dimensions();
		let mut left = v.up.clone();
		left.gemm(1.0, x.u.as_view(), v.m.as_view(), 1.0);
		let mut full = Mat64::zeros(m, n);
		full.gemm_bt(1.0, left.as_view(), x.v.as_view(), 0.0);
		full.gemm_bt(1.0, x.u.as_view(), v.vp.as_view(), 1.0);
		mat_coords(&full)
	}
	fn random_ambient(&self, _rng: &mut StdRng) -> Option<Self::TangentVector> {
		None
	}
	fn induced_metric(&self) -> bool {
		true
	}
	fn exact_inverse_retraction(&self) -> bool {
		false
	}
}

impl<M1: Ambient, M2: Ambient> Ambient for Product<M1, M2> {
	fn point_coords(&self, x: &Self::Point) -> Vec<f64> {
		let mut c = self.manifold1.point_coords(&x.0);
		c.extend(self.manifold2.point_coords(&x.1));
		c
	}
	fn tangent_coords(&self, x: &Self::Point, v: &Self::TangentVector) -> Vec<f64> {
		let mut c = self.manifold1.tangent_coords(&x.0, &v.0);
		c.extend(self.manifold2.tangent_coords(&x.1, &v.1));
		c
	}
	fn random_ambient(&self, rng: &mut StdRng) -> Option<Self::TangentVector> {
		Some((
			self.manifold1.random_ambient(rng)?,
			self.manifold2.random_ambient(rng)?,
		))
	}
	fn induced_metric(&self) -> bool {
		self.manifold1.induced_metric() && self.manifold2.induced_metric()
	}
	fn exact_inverse_retraction(&self) -> bool {
		self.manifold1.exact_inverse_retraction() && self.manifold2.exact_inverse_retraction()
	}
}
