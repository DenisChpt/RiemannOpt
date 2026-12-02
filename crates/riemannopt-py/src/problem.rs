//! Cost functions exposed to Python: the built-in problems and those
//! recorded with an `AdSession`.

use std::fmt;

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use riemannopt_autodiff::{AdSession, AutoDiffMatProblem, AutoDiffProblem, MVar, SVar, VVar};
use riemannopt_core::linalg::VectorView;
use riemannopt_core::problem::QuadraticCost;
use riemannopt_core::problem::euclidean::Rosenbrock;
use riemannopt_core::problem::grassmann::BrockettCost;
use riemannopt_core::problem::sphere::RayleighQuotient;
use riemannopt_core::problem::stiefel::OrthogonalProcrustes;

use crate::autodiff::CompiledGraph;
use crate::convert::{B, Shape, numpy_1d_to_col, numpy_2d_to_mat, symmetric_part, value_error};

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
//  Python class
// ════════════════════════════════════════════════════════════════════════

/// A cost function to minimise, created by a problem factory or by
/// `AdSession.build_vector_problem` / `build_matrix_problem`.
#[pyclass(name = "Problem", module = "riemannopt", frozen)]
pub struct PyProblem {
	pub(crate) inner: DynProblem,
	pub(crate) domain: Domain,
	/// The call that created the problem, such as `rayleigh_quotient((5, 5))`.
	description: String,
}

impl PyProblem {
	pub(crate) fn autodiff_vector(graph: CompiledGraph) -> Self {
		let domain = Domain::Exact(graph.input_shape());
		let closure: VecClosure = Box::new(move |session, x| graph.replay_vector(session, x));
		Self {
			inner: DynProblem::Vec(DynVecProblem::AutoDiff(AutoDiffProblem::new(closure))),
			domain,
			description: "AdSession.build_vector_problem(...)".to_owned(),
		}
	}

	pub(crate) fn autodiff_matrix(graph: CompiledGraph) -> Self {
		let domain = Domain::Exact(graph.input_shape());
		let closure: MatClosure = Box::new(move |session, x| graph.replay_matrix(session, x));
		Self {
			inner: DynProblem::Mat(DynMatProblem::AutoDiff(AutoDiffMatProblem::new(closure))),
			domain,
			description: "AdSession.build_matrix_problem(...)".to_owned(),
		}
	}

	pub(crate) fn description(&self) -> &str {
		&self.description
	}
}

#[pymethods]
impl PyProblem {
	fn __repr__(&self) -> String {
		format!("Problem({}, defined on {})", self.description, self.domain)
	}
}

// ════════════════════════════════════════════════════════════════════════
//  Built-in problems
// ════════════════════════════════════════════════════════════════════════

/// f(x) = xᵀAx, minimised on the sphere by an eigenvector of the smallest
/// eigenvalue of A. Only the symmetric part of A matters.
#[pyfunction]
pub fn rayleigh_quotient(a: PyReadonlyArray2<'_, f64>) -> PyResult<PyProblem> {
	let a = symmetric_part(&a, "A")?;
	let n = a.nrows();
	Ok(PyProblem {
		inner: DynProblem::Vec(DynVecProblem::Rayleigh(RayleighQuotient::new(a))),
		domain: Domain::Exact(Shape::Vector(n)),
		description: format!("rayleigh_quotient(A: {})", Shape::Matrix(n, n)),
	})
}

/// f(x) = ½xᵀAx + bᵀx + c. Only the symmetric part of A matters.
#[pyfunction]
pub fn quadratic_cost(
	a: PyReadonlyArray2<'_, f64>,
	b: PyReadonlyArray1<'_, f64>,
	c: f64,
) -> PyResult<PyProblem> {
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
	Ok(PyProblem {
		inner: DynProblem::Vec(DynVecProblem::Quadratic(QuadraticCost::new(a, b, c))),
		domain: Domain::Exact(Shape::Vector(n)),
		description: format!("quadratic_cost(A: {})", Shape::Matrix(n, n)),
	})
}

/// The Rosenbrock function Σᵢ 100(xᵢ₊₁ − xᵢ²)² + (1 − xᵢ)², minimised at
/// (1, …, 1); defined on vectors of length at least 2.
#[pyfunction]
pub fn rosenbrock() -> PyProblem {
	PyProblem {
		inner: DynProblem::Vec(DynVecProblem::Rosenbrock(Rosenbrock::new())),
		domain: Domain::Vectors { min_len: 2 },
		description: "rosenbrock()".to_owned(),
	}
}

/// f(Y) = −tr(YᵀAY) on n×p matrices, minimised on the Stiefel or
/// Grassmann manifold by a basis of the dominant p-dimensional invariant
/// subspace of A. Only the symmetric part of A matters.
#[pyfunction]
pub fn brockett_cost(a: PyReadonlyArray2<'_, f64>) -> PyResult<PyProblem> {
	let a = symmetric_part(&a, "A")?;
	let n = a.nrows();
	Ok(PyProblem {
		inner: DynProblem::Mat(DynMatProblem::Brockett(BrockettCost::new(a))),
		domain: Domain::Rows(n),
		description: format!("brockett_cost(A: {})", Shape::Matrix(n, n)),
	})
}

/// f(X) = ½‖AX − B‖²_F on n×p matrices, for A of shape (m, n) and B of
/// shape (m, p).
#[pyfunction]
pub fn procrustes(
	a: PyReadonlyArray2<'_, f64>,
	b: PyReadonlyArray2<'_, f64>,
) -> PyResult<PyProblem> {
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
	Ok(PyProblem {
		inner: DynProblem::Mat(DynMatProblem::Procrustes(OrthogonalProcrustes::new(a, b))),
		domain: Domain::Exact(point),
		description: format!("procrustes(A: {a_shape}, B: {b_shape})"),
	})
}
