//! Cost functions exposed to Python: the built-in problems and those
//! traced from Python.

use std::fmt;

use numpy::{AllowTypeChange, PyArrayLike1, PyArrayLike2};
use pyo3::PyClass;
use pyo3::prelude::*;
use riemannopt_autodiff::{AdSession, AutoDiffMatProblem, AutoDiffProblem, MVar, SVar, VVar};
use riemannopt_core::linalg::VectorView;
use riemannopt_core::problem::QuadraticCost;
use riemannopt_core::problem::euclidean::Rosenbrock;
use riemannopt_core::problem::grassmann::BrockettCost;
use riemannopt_core::problem::sphere::RayleighQuotient;
use riemannopt_core::problem::stiefel::OrthogonalProcrustes;

use crate::autodiff::CompiledGraph;
use crate::convert::{
	B, Shape, float_repr, numpy_1d_to_col, numpy_2d_to_mat, symmetric_part, value_error,
};

type VecClosure = Box<dyn Fn(&mut AdSession<f64, B>, VVar) -> SVar + Send + Sync>;
type MatClosure = Box<dyn Fn(&mut AdSession<f64, B>, MVar) -> SVar + Send + Sync>;

pub(crate) enum DynVecProblem {
	AutoDiff(AutoDiffProblem<f64, B, VecClosure>),
	Rayleigh(RayleighQuotient<f64, B>),
	Quadratic(QuadraticCost<f64, B>),
	Rosenbrock(Rosenbrock<f64, B>),
}

pub(crate) enum DynMatProblem {
	AutoDiff(AutoDiffMatProblem<f64, B, MatClosure>),
	Brockett(BrockettCost<f64, B>),
	Procrustes(OrthogonalProcrustes<f64, B>),
}

pub(crate) enum DynProblem {
	Vec(DynVecProblem),
	Mat(DynMatProblem),
}

/// The points a problem is defined on.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Domain {
	/// Points of exactly this shape.
	Exact(Shape),
	/// Vectors of length at least `min_len`.
	Vectors { min_len: usize },
	/// Matrices with this number of rows.
	Rows(usize),
}

impl Domain {
	pub(crate) fn contains(self, shape: Shape) -> bool {
		match (self, shape) {
			(Self::Exact(expected), _) => expected == shape,
			(Self::Vectors { min_len }, Shape::Vector(n)) => n >= min_len,
			(Self::Rows(rows), Shape::Matrix(r, _)) => r == rows,
			_ => false,
		}
	}
}

impl fmt::Display for Domain {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Exact(shape) => write!(f, "points of shape {shape}"),
			Self::Vectors { min_len } => write!(f, "vectors of length at least {min_len}"),
			Self::Rows(rows) => write!(f, "matrices with {rows} rows"),
		}
	}
}

// ════════════════════════════════════════════════════════════════════════
//  Python classes
// ════════════════════════════════════════════════════════════════════════

/// A cost function to minimise: one of the problems of
/// ``riemannopt.problems``, whose derivatives are written in Rust.
///
/// ``minimize`` also accepts cost functions written in Python, which it
/// traces into a problem.
#[pyclass(name = "Problem", module = "riemannopt", frozen, subclass)]
pub struct PyProblem {
	pub(crate) inner: DynProblem,
	pub(crate) domain: Domain,
	/// The call that created the problem, its arrays shown by their shape.
	description: String,
}

impl PyProblem {
	fn init<S>(inner: DynProblem, domain: Domain, description: String) -> PyClassInitializer<S>
	where
		S: PyClass<BaseType = Self> + Default,
	{
		PyClassInitializer::from(Self {
			inner,
			domain,
			description,
		})
		.add_subclass(S::default())
	}

	pub(crate) fn autodiff_vector(graph: CompiledGraph, description: String) -> Self {
		let domain = Domain::Exact(graph.input_shape());
		let closure: VecClosure = Box::new(move |session, x| graph.replay_vector(session, x));
		Self {
			inner: DynProblem::Vec(DynVecProblem::AutoDiff(AutoDiffProblem::new(closure))),
			domain,
			description,
		}
	}

	pub(crate) fn autodiff_matrix(graph: CompiledGraph, description: String) -> Self {
		let domain = Domain::Exact(graph.input_shape());
		let closure: MatClosure = Box::new(move |session, x| graph.replay_matrix(session, x));
		Self {
			inner: DynProblem::Mat(DynMatProblem::AutoDiff(AutoDiffMatProblem::new(closure))),
			domain,
			description,
		}
	}

	pub(crate) fn description(&self) -> &str {
		&self.description
	}
}

#[pymethods]
impl PyProblem {
	fn __repr__(&self) -> &str {
		&self.description
	}
}

/// Shows an argument as its shape, such as `<array of shape (5, 5)>`.
fn array_argument(shape: Shape) -> String {
	format!("<array of shape {shape}>")
}

/// f(x) = xᵀAx on vectors, minimised on the sphere by an eigenvector of the
/// smallest eigenvalue of A. Only the symmetric part of A matters.
#[pyclass(
	name = "RayleighQuotient",
	module = "riemannopt.problems",
	frozen,
	extends = PyProblem
)]
#[derive(Default)]
pub struct PyRayleighQuotient;

#[pymethods]
impl PyRayleighQuotient {
	#[new]
	fn new(a: PyArrayLike2<'_, f64, AllowTypeChange>) -> PyResult<PyClassInitializer<Self>> {
		let a = symmetric_part(&a, "A")?;
		let n = a.nrows();
		Ok(PyProblem::init(
			DynProblem::Vec(DynVecProblem::Rayleigh(RayleighQuotient::new(a))),
			Domain::Exact(Shape::Vector(n)),
			format!("RayleighQuotient({})", array_argument(Shape::Matrix(n, n))),
		))
	}
}

/// f(x) = ½xᵀAx + bᵀx + c on vectors. Only the symmetric part of A
/// matters.
#[pyclass(
	name = "QuadraticCost",
	module = "riemannopt.problems",
	frozen,
	extends = PyProblem
)]
#[derive(Default)]
pub struct PyQuadraticCost;

#[pymethods]
impl PyQuadraticCost {
	#[new]
	#[pyo3(signature = (a, b, c=0.0))]
	fn new(
		py: Python<'_>,
		a: PyArrayLike2<'_, f64, AllowTypeChange>,
		b: PyArrayLike1<'_, f64, AllowTypeChange>,
		c: f64,
	) -> PyResult<PyClassInitializer<Self>> {
		let a = symmetric_part(&a, "A")?;
		let b = numpy_1d_to_col(&b);
		let n = a.nrows();
		if VectorView::len(&b) != n {
			return Err(value_error(format!(
				"b must have shape {}, got {}",
				Shape::Vector(n),
				Shape::Vector(VectorView::len(&b))
			)));
		}
		let description = format!(
			"QuadraticCost({}, {}, c={})",
			array_argument(Shape::Matrix(n, n)),
			array_argument(Shape::Vector(n)),
			float_repr(py, c)?
		);
		Ok(PyProblem::init(
			DynProblem::Vec(DynVecProblem::Quadratic(QuadraticCost::new(a, b, c))),
			Domain::Exact(Shape::Vector(n)),
			description,
		))
	}
}

/// The Rosenbrock function Σᵢ 100(xᵢ₊₁ − xᵢ²)² + (1 − xᵢ)², minimised at
/// (1, …, 1); defined on vectors of length at least 2.
#[pyclass(
	name = "Rosenbrock",
	module = "riemannopt.problems",
	frozen,
	extends = PyProblem
)]
#[derive(Default)]
pub struct PyRosenbrock;

#[pymethods]
impl PyRosenbrock {
	#[new]
	fn new() -> PyClassInitializer<Self> {
		PyProblem::init(
			DynProblem::Vec(DynVecProblem::Rosenbrock(Rosenbrock::new())),
			Domain::Vectors { min_len: 2 },
			"Rosenbrock()".to_owned(),
		)
	}
}

/// f(Y) = −tr(YᵀAY) on n×p matrices, minimised on the Stiefel or
/// Grassmann manifold by a basis of the dominant p-dimensional invariant
/// subspace of A. Only the symmetric part of A matters.
#[pyclass(
	name = "BrockettCost",
	module = "riemannopt.problems",
	frozen,
	extends = PyProblem
)]
#[derive(Default)]
pub struct PyBrockettCost;

#[pymethods]
impl PyBrockettCost {
	#[new]
	fn new(a: PyArrayLike2<'_, f64, AllowTypeChange>) -> PyResult<PyClassInitializer<Self>> {
		let a = symmetric_part(&a, "A")?;
		let n = a.nrows();
		Ok(PyProblem::init(
			DynProblem::Mat(DynMatProblem::Brockett(BrockettCost::new(a))),
			Domain::Rows(n),
			format!("BrockettCost({})", array_argument(Shape::Matrix(n, n))),
		))
	}
}

/// f(X) = ½‖AX − B‖²_F on n×p matrices, for A of shape (m, n) and B of
/// shape (m, p); minimised on the Stiefel manifold by the orthogonal
/// Procrustes solution.
#[pyclass(
	name = "OrthogonalProcrustes",
	module = "riemannopt.problems",
	frozen,
	extends = PyProblem
)]
#[derive(Default)]
pub struct PyOrthogonalProcrustes;

#[pymethods]
impl PyOrthogonalProcrustes {
	#[new]
	fn new(
		a: PyArrayLike2<'_, f64, AllowTypeChange>,
		b: PyArrayLike2<'_, f64, AllowTypeChange>,
	) -> PyResult<PyClassInitializer<Self>> {
		let (a, b) = (numpy_2d_to_mat(&a), numpy_2d_to_mat(&b));
		let (a_shape, b_shape) = (
			Shape::Matrix(a.nrows(), a.ncols()),
			Shape::Matrix(b.nrows(), b.ncols()),
		);
		if a.nrows() != b.nrows() {
			return Err(value_error(format!(
				"A and B must have the same number of rows, got shapes {a_shape} and {b_shape}"
			)));
		}
		let point = Shape::Matrix(a.ncols(), b.ncols());
		Ok(PyProblem::init(
			DynProblem::Mat(DynMatProblem::Procrustes(OrthogonalProcrustes::new(a, b))),
			Domain::Exact(point),
			format!(
				"OrthogonalProcrustes({}, {})",
				array_argument(a_shape),
				array_argument(b_shape)
			),
		))
	}
}
