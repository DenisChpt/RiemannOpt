//! The outcome of `minimize`.

use pyo3::prelude::*;
use riemannopt_core::solver::{SolverResult, TerminationReason};

use crate::convert::float_repr;
use crate::manifold::PyPoint;

/// Why a solver stopped.
///
/// ``CONVERGED``, ``TARGET_REACHED``, ``FUNCTION_TOLERANCE`` and
/// ``STEP_TOLERANCE`` mean that a requested tolerance or target was met;
/// ``MAX_ITERATIONS``, ``MAX_TIME`` and ``MAX_FUNCTION_EVALUATIONS`` that a
/// budget ran out; ``LINE_SEARCH_FAILED`` and ``TRUST_REGION_COLLAPSED``
/// that the solver could not make progress; ``NUMERICAL_ERROR`` that the
/// cost or the gradient norm was not finite.
#[pyclass(
	name = "TerminationReason",
	module = "riemannopt",
	eq,
	frozen,
	hash,
	from_py_object
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyTerminationReason {
	#[pyo3(name = "CONVERGED")]
	Converged,
	#[pyo3(name = "TARGET_REACHED")]
	TargetReached,
	#[pyo3(name = "FUNCTION_TOLERANCE")]
	FunctionTolerance,
	#[pyo3(name = "STEP_TOLERANCE")]
	StepTolerance,
	#[pyo3(name = "MAX_ITERATIONS")]
	MaxIterations,
	#[pyo3(name = "MAX_TIME")]
	MaxTime,
	#[pyo3(name = "MAX_FUNCTION_EVALUATIONS")]
	MaxFunctionEvaluations,
	#[pyo3(name = "LINE_SEARCH_FAILED")]
	LineSearchFailed,
	#[pyo3(name = "TRUST_REGION_COLLAPSED")]
	TrustRegionCollapsed,
	#[pyo3(name = "NUMERICAL_ERROR")]
	NumericalError,
}

impl PyTerminationReason {
	/// The name of the member, as Python shows it.
	const fn name(self) -> &'static str {
		match self {
			Self::Converged => "CONVERGED",
			Self::TargetReached => "TARGET_REACHED",
			Self::FunctionTolerance => "FUNCTION_TOLERANCE",
			Self::StepTolerance => "STEP_TOLERANCE",
			Self::MaxIterations => "MAX_ITERATIONS",
			Self::MaxTime => "MAX_TIME",
			Self::MaxFunctionEvaluations => "MAX_FUNCTION_EVALUATIONS",
			Self::LineSearchFailed => "LINE_SEARCH_FAILED",
			Self::TrustRegionCollapsed => "TRUST_REGION_COLLAPSED",
			Self::NumericalError => "NUMERICAL_ERROR",
		}
	}
}

impl From<TerminationReason> for PyTerminationReason {
	fn from(reason: TerminationReason) -> Self {
		match reason {
			TerminationReason::Converged => Self::Converged,
			TerminationReason::TargetReached => Self::TargetReached,
			TerminationReason::FunctionTolerance => Self::FunctionTolerance,
			TerminationReason::StepTolerance => Self::StepTolerance,
			TerminationReason::MaxIterations => Self::MaxIterations,
			TerminationReason::MaxTime => Self::MaxTime,
			TerminationReason::MaxFunctionEvaluations => Self::MaxFunctionEvaluations,
			TerminationReason::LineSearchFailed => Self::LineSearchFailed,
			TerminationReason::TrustRegionCollapsed => Self::TrustRegionCollapsed,
			TerminationReason::NumericalError => Self::NumericalError,
		}
	}
}

/// The outcome of ``minimize``.
#[pyclass(name = "SolverResult", module = "riemannopt", frozen)]
pub struct PySolverResult {
	/// The last iterate.
	#[pyo3(get)]
	point: Py<PyAny>,
	/// The cost at the last iterate.
	#[pyo3(get)]
	value: f64,
	/// The norm of the Riemannian gradient at the last iterate.
	#[pyo3(get)]
	gradient_norm: Option<f64>,
	/// The number of iterations.
	#[pyo3(get)]
	iterations: usize,
	/// The number of evaluations of the cost, line searches included.
	#[pyo3(get)]
	function_evaluations: usize,
	/// The number of evaluations of the gradient.
	#[pyo3(get)]
	gradient_evaluations: usize,
	/// Whether a requested tolerance or target was met.
	#[pyo3(get)]
	converged: bool,
	/// The duration of the solve, in seconds.
	#[pyo3(get)]
	duration: f64,
	/// Why the solver stopped.
	#[pyo3(get)]
	termination_reason: PyTerminationReason,
}

impl PySolverResult {
	/// The result of a solve on `manifold`, its point copied into a new
	/// array.
	pub(crate) fn new<M: PyPoint>(
		py: Python<'_>,
		manifold: &M,
		result: SolverResult<f64, M::Point>,
	) -> PyResult<Self> {
		Ok(Self {
			point: manifold.point_to_numpy(py, &result.point)?,
			value: result.value,
			gradient_norm: result.gradient_norm,
			iterations: result.iterations,
			function_evaluations: result.function_evaluations,
			gradient_evaluations: result.gradient_evaluations,
			converged: result.converged,
			duration: result.duration.as_secs_f64(),
			termination_reason: result.termination_reason.into(),
		})
	}
}

#[pymethods]
impl PySolverResult {
	fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
		Ok(format!(
			"SolverResult(termination_reason=TerminationReason.{}, value={}, iterations={}, \
			 duration={:.3}s)",
			self.termination_reason.name(),
			float_repr(py, self.value)?,
			self.iterations,
			self.duration,
		))
	}
}
