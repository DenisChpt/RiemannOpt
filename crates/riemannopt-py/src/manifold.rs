//! Manifolds exposed to Python.

use numpy::PyReadonlyArrayDyn;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rand::SeedableRng;
use riemannopt_core::linalg::VectorView;
use riemannopt_core::manifold::{
	Euclidean, Grassmann, Hyperbolic, Manifold, Oblique, SPD, Sphere, Stiefel,
};

use crate::convert::{
	B, Shape, T, float_repr, matrix_from_numpy, matrix_to_numpy, value_error, vector_from_numpy,
	vector_to_numpy,
};

pub(crate) enum DynManifold {
	Euclidean(Euclidean<T, B>),
	Sphere(Sphere<T, B>),
	Hyperbolic(Hyperbolic<T, B>),
	Stiefel(Stiefel<T, B>),
	Grassmann(Grassmann<T, B>),
	Spd(SPD<T, B>),
	Oblique(Oblique<T, B>),
}

/// Runs `$body` with `$m` bound to the concrete manifold.
macro_rules! with_manifold {
	($dyn:expr, |$m:ident| $body:expr) => {
		match $dyn {
			DynManifold::Euclidean($m) => $body,
			DynManifold::Sphere($m) => $body,
			DynManifold::Hyperbolic($m) => $body,
			DynManifold::Stiefel($m) => $body,
			DynManifold::Grassmann($m) => $body,
			DynManifold::Spd($m) => $body,
			DynManifold::Oblique($m) => $body,
		}
	};
}

/// How the points of a manifold cross the `NumPy` boundary.
pub(crate) trait PyPoint: Manifold<T> {
	fn point_shape(&self) -> Shape;

	fn point_to_numpy(&self, py: Python<'_>, point: &Self::Point) -> PyResult<Py<PyAny>>;

	/// Copies `array`, of shape [`Self::point_shape`], and checks that it
	/// lies on the manifold up to √ε, far above the rounding of any
	/// construction of a point (normalisation, QR) and far below a
	/// modelling error.
	fn point_from_numpy(&self, array: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<Self::Point>;
}

macro_rules! vector_points {
	($($manifold:ident),+) => {$(
		impl PyPoint for $manifold<T, B> {
			fn point_shape(&self) -> Shape {
				Shape::Vector(VectorView::len(&self.allocate_point()))
			}

			fn point_to_numpy(&self, py: Python<'_>, point: &Self::Point) -> PyResult<Py<PyAny>> {
				Ok(vector_to_numpy(py, point))
			}

			fn point_from_numpy(&self, array: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<Self::Point> {
				let point = vector_from_numpy(array)?;
				check_membership(self, &point)?;
				Ok(point)
			}
		}
	)+};
}

macro_rules! matrix_points {
	($($manifold:ident),+) => {$(
		impl PyPoint for $manifold<T, B> {
			fn point_shape(&self) -> Shape {
				let point = self.allocate_point();
				Shape::Matrix(point.nrows(), point.ncols())
			}

			fn point_to_numpy(&self, py: Python<'_>, point: &Self::Point) -> PyResult<Py<PyAny>> {
				matrix_to_numpy(py, point)
			}

			fn point_from_numpy(&self, array: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<Self::Point> {
				let point = matrix_from_numpy(array)?;
				check_membership(self, &point)?;
				Ok(point)
			}
		}
	)+};
}

vector_points!(Euclidean, Sphere, Hyperbolic);
matrix_points!(Stiefel, Grassmann, SPD, Oblique);

fn check_membership<M: Manifold<T>>(manifold: &M, point: &M::Point) -> PyResult<()> {
	if manifold.is_point_on_manifold(point, T::EPSILON.sqrt()) {
		Ok(())
	} else {
		Err(value_error(format!(
			"the point does not lie on the {} manifold",
			manifold.name()
		)))
	}
}

impl DynManifold {
	pub(crate) fn point_shape(&self) -> Shape {
		with_manifold!(self, |m| m.point_shape())
	}
}

// ════════════════════════════════════════════════════════════════════════
//  Python class
// ════════════════════════════════════════════════════════════════════════

/// A Riemannian manifold, created by `sphere`, `stiefel`, `grassmann`,
/// `euclidean`, `spd`, `hyperbolic` or `oblique`.
#[pyclass(name = "Manifold", module = "riemannopt", frozen)]
pub struct PyManifold {
	pub(crate) inner: DynManifold,
	/// The call that created the manifold, such as `sphere(3)`.
	pub(crate) description: String,
}

#[pymethods]
impl PyManifold {
	/// Intrinsic dimension of the manifold.
	fn dimension(&self) -> usize {
		with_manifold!(&self.inner, |m| m.dimension())
	}

	/// Name of the manifold.
	fn name(&self) -> &str {
		with_manifold!(&self.inner, |m| m.name())
	}

	/// Shape of the points, as a `NumPy` shape.
	#[getter]
	fn point_shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
		match self.inner.point_shape() {
			Shape::Scalar => Ok(PyTuple::empty(py)),
			Shape::Vector(n) => PyTuple::new(py, [n]),
			Shape::Matrix(rows, cols) => PyTuple::new(py, [rows, cols]),
		}
	}

	/// A random point; pass `seed` for a reproducible draw.
	#[pyo3(signature = (seed=None))]
	fn random_point(&self, py: Python<'_>, seed: Option<u64>) -> PyResult<Py<PyAny>> {
		let mut rng: Box<dyn rand::Rng> = match seed {
			Some(seed) => Box::new(rand::rngs::StdRng::seed_from_u64(seed)),
			None => Box::new(rand::rng()),
		};
		with_manifold!(&self.inner, |m| {
			let mut point = m.allocate_point();
			m.random_point(rng.as_mut(), &mut point);
			m.point_to_numpy(py, &point)
		})
	}

	fn __repr__(&self) -> String {
		format!(
			"Manifold({}, dimension={})",
			self.description,
			self.dimension()
		)
	}
}

const fn manifold(inner: DynManifold, description: String) -> PyManifold {
	PyManifold { inner, description }
}

// ════════════════════════════════════════════════════════════════════════
//  Factories
// ════════════════════════════════════════════════════════════════════════

/// The unit sphere of ℝⁿ, of dimension n − 1 (n ≥ 2).
#[pyfunction]
pub fn sphere(n: usize) -> PyResult<PyManifold> {
	if n < 2 {
		return Err(value_error(format!("sphere(n) needs n ≥ 2, got {n}")));
	}
	Ok(manifold(
		DynManifold::Sphere(Sphere::new(n)),
		format!("sphere({n})"),
	))
}

/// Euclidean space ℝⁿ (n ≥ 1).
#[pyfunction]
pub fn euclidean(n: usize) -> PyResult<PyManifold> {
	if n < 1 {
		return Err(value_error("euclidean(n) needs n ≥ 1, got 0"));
	}
	Ok(manifold(
		DynManifold::Euclidean(Euclidean::new(n)),
		format!("euclidean({n})"),
	))
}

/// The n×p matrices with orthonormal columns (1 ≤ p ≤ n).
#[pyfunction]
pub fn stiefel(n: usize, p: usize) -> PyResult<PyManifold> {
	if p < 1 || p > n {
		return Err(value_error(format!(
			"stiefel(n, p) needs 1 ≤ p ≤ n, got n={n}, p={p}"
		)));
	}
	Ok(manifold(
		DynManifold::Stiefel(Stiefel::new(n, p)),
		format!("stiefel({n}, {p})"),
	))
}

/// The p-dimensional subspaces of ℝⁿ (1 ≤ p < n), represented by n×p
/// matrices with orthonormal columns.
#[pyfunction]
pub fn grassmann(n: usize, p: usize) -> PyResult<PyManifold> {
	if p < 1 || p >= n {
		return Err(value_error(format!(
			"grassmann(n, p) needs 1 ≤ p < n, got n={n}, p={p}"
		)));
	}
	Ok(manifold(
		DynManifold::Grassmann(Grassmann::new(n, p)),
		format!("grassmann({n}, {p})"),
	))
}

/// The n×n symmetric positive definite matrices with the affine-invariant
/// metric (n ≥ 1).
#[pyfunction]
pub fn spd(n: usize) -> PyResult<PyManifold> {
	if n < 1 {
		return Err(value_error("spd(n) needs n ≥ 1, got 0"));
	}
	Ok(manifold(DynManifold::Spd(SPD::new(n)), format!("spd({n})")))
}

/// The Poincaré ball model of n-dimensional hyperbolic space with the
/// given negative curvature.
#[pyfunction]
#[pyo3(signature = (n, curvature=-1.0), text_signature = "(n, curvature=-1.0)")]
pub fn hyperbolic(py: Python<'_>, n: usize, curvature: f64) -> PyResult<PyManifold> {
	if n < 1 {
		return Err(value_error("hyperbolic(n) needs n ≥ 1, got 0"));
	}
	if !(curvature < 0.0 && curvature.is_finite()) {
		return Err(value_error(format!(
			"the curvature must be negative and finite, got {curvature}"
		)));
	}
	Ok(manifold(
		DynManifold::Hyperbolic(Hyperbolic::with_curvature(n, curvature)),
		format!("hyperbolic({n}, curvature={})", float_repr(py, curvature)?),
	))
}

/// The n×p matrices with unit-norm columns (n ≥ 2, p ≥ 1).
#[pyfunction]
pub fn oblique(n: usize, p: usize) -> PyResult<PyManifold> {
	if n < 2 || p < 1 {
		return Err(value_error(format!(
			"oblique(n, p) needs n ≥ 2 and p ≥ 1, got n={n}, p={p}"
		)));
	}
	Ok(manifold(
		DynManifold::Oblique(Oblique::new(n, p)),
		format!("oblique({n}, {p})"),
	))
}
