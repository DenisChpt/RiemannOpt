use std::time::Duration;

use pyo3::prelude::*;
use riemannopt_core::solver::StoppingCriterion;

use crate::convert::value_error;

/// When a solver stops: at the first criterion met.
///
/// Args:
///     max_iterations: Iteration budget.
///     gradient_tolerance: Stop when the Riemannian gradient norm falls
///         to this value.
///     function_tolerance: Stop when an iteration decreases the cost by
///         less than this value.
///     max_time_secs: Wall-clock budget, in seconds.
///     target_value: Stop when the cost falls to this value.
///     step_tolerance: Stop when the step length falls to this value.
///     max_function_evaluations: Budget of cost evaluations.
///
/// ``None`` disables a criterion; at least one must remain.
#[pyclass(name = "StoppingCriterion", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyStoppingCriterion {
	pub(crate) inner: StoppingCriterion<f64>,
}

fn positive(name: &str, value: f64) -> PyResult<f64> {
	if value > 0.0 && value.is_finite() {
		Ok(value)
	} else {
		Err(value_error(format!(
			"{name} must be positive and finite, got {value}"
		)))
	}
}

#[pymethods]
impl PyStoppingCriterion {
	#[new]
	#[pyo3(signature = (
		max_iterations = Some(1000),
		gradient_tolerance = Some(1e-6),
		function_tolerance = None,
		max_time_secs = None,
		target_value = None,
		step_tolerance = None,
		max_function_evaluations = None,
	), text_signature = "(max_iterations=1000, gradient_tolerance=1e-06, function_tolerance=None, \
		max_time_secs=None, target_value=None, step_tolerance=None, max_function_evaluations=None)")]
	fn new(
		max_iterations: Option<usize>,
		gradient_tolerance: Option<f64>,
		function_tolerance: Option<f64>,
		max_time_secs: Option<f64>,
		target_value: Option<f64>,
		step_tolerance: Option<f64>,
		max_function_evaluations: Option<usize>,
	) -> PyResult<Self> {
		let inner = StoppingCriterion {
			max_iterations,
			max_time: max_time_secs
				.map(|secs| positive("max_time_secs", secs).map(Duration::from_secs_f64))
				.transpose()?,
			max_function_evaluations,
			gradient_tolerance: gradient_tolerance
				.map(|tol| positive("gradient_tolerance", tol))
				.transpose()?,
			function_tolerance: function_tolerance
				.map(|tol| positive("function_tolerance", tol))
				.transpose()?,
			step_tolerance: step_tolerance
				.map(|tol| positive("step_tolerance", tol))
				.transpose()?,
			target_value,
		};
		if inner.max_iterations.is_none()
			&& inner.max_time.is_none()
			&& inner.max_function_evaluations.is_none()
			&& inner.gradient_tolerance.is_none()
			&& inner.function_tolerance.is_none()
			&& inner.step_tolerance.is_none()
			&& inner.target_value.is_none()
		{
			return Err(value_error("at least one stopping criterion is required"));
		}
		Ok(Self { inner })
	}

	fn __repr__(&self) -> String {
		let c = &self.inner;
		let mut fields = Vec::new();
		if let Some(v) = c.max_iterations {
			fields.push(format!("max_iterations={v}"));
		}
		if let Some(v) = c.gradient_tolerance {
			fields.push(format!("gradient_tolerance={v:e}"));
		}
		if let Some(v) = c.function_tolerance {
			fields.push(format!("function_tolerance={v:e}"));
		}
		if let Some(v) = c.step_tolerance {
			fields.push(format!("step_tolerance={v:e}"));
		}
		if let Some(v) = c.max_time {
			fields.push(format!("max_time_secs={}", v.as_secs_f64()));
		}
		if let Some(v) = c.max_function_evaluations {
			fields.push(format!("max_function_evaluations={v}"));
		}
		if let Some(v) = c.target_value {
			fields.push(format!("target_value={v:e}"));
		}
		format!("StoppingCriterion({})", fields.join(", "))
	}
}
