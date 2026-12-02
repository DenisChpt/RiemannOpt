//! Helpers shared by the integration tests: seeded data, dense arrays in
//! plain Rust, and central finite differences.

#![allow(dead_code, reason = "each test crate uses part of the helpers")]

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use riemannopt_autodiff::Shape;
use riemannopt_core::linalg::{FaerBackend, LinAlgBackend, MatrixOps, VectorOps, VectorView};

pub type B = FaerBackend;
pub type Vec64 = <B as LinAlgBackend<f64>>::Vector;
pub type Mat64 = <B as LinAlgBackend<f64>>::Matrix;

/// A generator with its own seed: each test is deterministic.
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

/// A dense array in plain Rust: the entries in column-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
	pub shape: Shape,
	pub data: Vec<f64>,
}

impl Array {
	pub fn new(shape: Shape, data: Vec<f64>) -> Self {
		assert_eq!(data.len(), shape.size());
		Self { shape, data }
	}

	pub fn scalar(value: f64) -> Self {
		Self::new(Shape::Scalar, vec![value])
	}

	/// An array of `shape` whose entries `entry` draws.
	pub fn draw(shape: Shape, mut entry: impl FnMut() -> f64) -> Self {
		Self::new(shape, (0..shape.size()).map(|_| entry()).collect())
	}

	pub const fn rows(&self) -> usize {
		match self.shape {
			Shape::Scalar => 1,
			Shape::Vector(n) | Shape::Matrix(n, _) => n,
		}
	}

	pub const fn cols(&self) -> usize {
		match self.shape {
			Shape::Matrix(_, cols) => cols,
			_ => 1,
		}
	}

	/// The entry (i, j); vectors and scalars have one column.
	pub fn at(&self, i: usize, j: usize) -> f64 {
		self.data[i + j * self.rows()]
	}

	/// The entry `k` in column-major order, a scalar broadcasting.
	pub fn broadcast(&self, k: usize) -> f64 {
		if self.shape == Shape::Scalar {
			self.data[0]
		} else {
			self.data[k]
		}
	}

	pub fn to_vector(&self) -> Vec64 {
		Vec64::from_slice(&self.data)
	}

	pub fn to_matrix(&self) -> Mat64 {
		Mat64::from_column_slice(self.rows(), self.cols(), &self.data)
	}

	pub fn from_vector(v: &Vec64) -> Self {
		Self::new(Shape::Vector(v.len()), v.as_slice().to_vec())
	}

	pub fn from_matrix(m: &Mat64) -> Self {
		let (rows, cols) = (m.nrows(), m.ncols());
		Self::new(
			Shape::Matrix(rows, cols),
			(0..cols)
				.flat_map(|j| m.column_as_slice(j).to_vec())
				.collect(),
		)
	}
}

/// The central differences of `f` at `x`, with steps ε^{1/3} max(1, |xᵢ|):
/// their error is about ε^{2/3} relative.
pub fn finite_differences(f: impl Fn(&[f64]) -> f64, x: &[f64]) -> Vec<f64> {
	(0..x.len())
		.map(|i| {
			let h = f64::EPSILON.cbrt() * x[i].abs().max(1.0);
			let (mut plus, mut minus) = (x.to_vec(), x.to_vec());
			plus[i] += h;
			minus[i] -= h;
			(f(&plus) - f(&minus)) / (2.0 * h)
		})
		.collect()
}

/// ‖a − b‖ / max(1, ‖b‖).
pub fn relative_error(a: &[f64], b: &[f64]) -> f64 {
	assert_eq!(a.len(), b.len());
	let difference = a
		.iter()
		.zip(b)
		.map(|(x, y)| (x - y).powi(2))
		.sum::<f64>()
		.sqrt();
	let norm = b.iter().map(|y| y * y).sum::<f64>().sqrt();
	difference / norm.max(1.0)
}

/// Uniform in [0.5, 2]: in the domain of the logarithms and square roots,
/// away from 0.
pub fn positive(rng: &mut StdRng) -> f64 {
	rng.random_range(0.5..2.0)
}
