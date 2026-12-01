use std::time::Duration;

use pyo3::prelude::*;
use riemannopt_core::solver::StoppingCriterion;

use crate::convert::{float_repr, optional_float_repr, value_error};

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
#[pyclass(
	name = "StoppingCriterion",
	module = "riemannopt",
	frozen,
	from_py_object
)]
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

	/// The call that creates the criterion, its arguments in the order of
	/// the signature: those enabled by default always, so that `None` shows
	/// when they are disabled, the others when they are set.
	fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
		let c = &self.inner;
		let mut fields = vec![
			format!(
				"max_iterations={}",
				c.max_iterations
					.map_or_else(|| "None".to_owned(), |v| v.to_string())
			),
			format!(
				"gradient_tolerance={}",
				optional_float_repr(py, c.gradient_tolerance)?
			),
		];
		let optional = [
			("function_tolerance", c.function_tolerance),
			("max_time_secs", c.max_time.map(|t| t.as_secs_f64())),
			("target_value", c.target_value),
			("step_tolerance", c.step_tolerance),
		];
		for (name, value) in optional {
			if let Some(v) = value {
				fields.push(format!("{name}={}", float_repr(py, v)?));
			}
		}
		if let Some(v) = c.max_function_evaluations {
			fields.push(format!("max_function_evaluations={v}"));
		}
		Ok(format!("StoppingCriterion({})", fields.join(", ")))
	}
}
