use pyo3::prelude::*;
use riemannopt_core::solver::SolverResult;

use crate::convert::{Mat64, Vec64, float_repr, matrix_to_numpy, vector_to_numpy};

/// Internal storage for the solution point.
pub(crate) enum PointData {
	Vector(Vec64),
	Matrix(Mat64),
}

/// The outcome of `solve`.
#[pyclass(name = "SolverResult", module = "riemannopt", frozen)]
pub struct PySolverResult {
	#[pyo3(get)]
	pub value: f64,
	#[pyo3(get)]
	pub gradient_norm: Option<f64>,
	#[pyo3(get)]
	pub iterations: usize,
	#[pyo3(get)]
	pub function_evaluations: usize,
	#[pyo3(get)]
	pub gradient_evaluations: usize,
	#[pyo3(get)]
	pub converged: bool,
	#[pyo3(get)]
	pub duration_secs: f64,
	#[pyo3(get)]
	pub termination_reason: String,
	point: PointData,
}

impl PySolverResult {
	pub fn from_vector(r: SolverResult<f64, Vec64>) -> Self {
		Self {
			value: r.value,
			gradient_norm: r.gradient_norm,
			iterations: r.iterations,
			function_evaluations: r.function_evaluations,
			gradient_evaluations: r.gradient_evaluations,
			converged: r.converged,
			duration_secs: r.duration.as_secs_f64(),
			termination_reason: format!("{:?}", r.termination_reason),
			point: PointData::Vector(r.point),
		}
	}

	pub fn from_matrix(r: SolverResult<f64, Mat64>) -> Self {
		Self {
			value: r.value,
			gradient_norm: r.gradient_norm,
			iterations: r.iterations,
			function_evaluations: r.function_evaluations,
			gradient_evaluations: r.gradient_evaluations,
			converged: r.converged,
			duration_secs: r.duration.as_secs_f64(),
			termination_reason: format!("{:?}", r.termination_reason),
			point: PointData::Matrix(r.point),
		}
	}
}

#[pymethods]
impl PySolverResult {
	/// The last iterate, as a new array.
	#[getter]
	fn point(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
		match &self.point {
			PointData::Vector(v) => Ok(vector_to_numpy(py, v)),
			PointData::Matrix(m) => matrix_to_numpy(py, m),
		}
	}

	fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
		Ok(format!(
			"SolverResult(converged={}, value={}, iterations={}, duration={:.3}s, reason={})",
			if self.converged { "True" } else { "False" },
			float_repr(py, self.value)?,
			self.iterations,
			self.duration_secs,
			self.termination_reason,
		))
	}
}
