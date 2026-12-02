//! `minimize`: checks the arguments, then runs the solver without the GIL
//! on the concrete (solver, manifold, problem) combination.

use std::time::Duration;

use numpy::{AllowTypeChange, PyArrayLikeDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use riemannopt_core::manifold::Manifold;
use riemannopt_core::solver::{LBFGS, LBFGSConfig, Solver, StoppingCriterion};

use crate::convert::{Shape, value_error};
use crate::manifold::{DynManifold, PyManifold, PyPoint};
use crate::preconditioner::{PyPreconditioner, TypedPreconditioner};
use crate::problem::{DynMatProblem, DynProblem, DynVecProblem, PyProblem};
use crate::result::PySolverResult;
use crate::solver::{DynSolver, PySolver, with_solver};

/// Minimises a cost function over a manifold.
///
/// The solve runs in Rust, without the GIL: other Python threads run
/// meanwhile, and solves started from several threads run in parallel.
///
/// Args:
///     cost: The cost function: one of ``riemannopt.problems``, or a Python
///         function of the point written with NumPy operations, which is
///         called once, on an ``Expression``, to record them (see
///         ``Expression`` for the operations available). The solver then
///         evaluates and differentiates the recorded operations in Rust.
///     manifold: The manifold the minimisation is constrained to.
///     x0: The initial point, on the manifold; a random point by default.
///     solver: The algorithm: ``SGD``, ``Adam``, ``LBFGS`` (the default),
///         ``ConjugateGradient``, ``TrustRegion`` or ``Newton``.
///     preconditioner: An approximation of the inverse Hessian, used by
///         ``SGD``, ``ConjugateGradient``, ``TrustRegion`` and ``Newton``
///         (``Adam`` and ``LBFGS`` ignore it); none by default.
///     max_iterations: Stop after this number of iterations.
///     gradient_tolerance: Stop when the norm of the Riemannian gradient
///         falls to this value.
///     function_tolerance: Stop when an iteration decreases the cost by
///         less than this value.
///     step_tolerance: Stop when the length of a step falls to this value.
///     target_value: Stop when the cost falls to this value.
///     max_time: Stop after this time, in seconds.
///     max_function_evaluations: Stop after this number of evaluations of
///         the cost.
///
/// The solve stops at the first criterion met; ``None`` disables one, and
/// at least one must remain.
///
/// Returns:
///     The last iterate, its cost and why the solver stopped.
///
/// Raises:
///     ValueError: If an argument is invalid, if the shapes of the
///         arguments disagree or if ``x0`` does not lie on the manifold.
#[pyfunction]
#[pyo3(
	signature = (
		cost,
		manifold,
		x0 = None,
		*,
		solver = None,
		preconditioner = None,
		max_iterations = Some(1000),
		gradient_tolerance = Some(1e-6),
		function_tolerance = None,
		step_tolerance = None,
		target_value = None,
		max_time = None,
		max_function_evaluations = None,
	),
	text_signature = "(cost, manifold, x0=None, *, solver=None, preconditioner=None, \
		max_iterations=1000, gradient_tolerance=1e-06, function_tolerance=None, \
		step_tolerance=None, target_value=None, max_time=None, max_function_evaluations=None)"
)]
pub fn minimize(
	py: Python<'_>,
	cost: &Bound<'_, PyAny>,
	manifold: &PyManifold,
	x0: Option<PyArrayLikeDyn<'_, f64, AllowTypeChange>>,
	solver: Option<&PySolver>,
	preconditioner: Option<&PyPreconditioner>,
	max_iterations: Option<usize>,
	gradient_tolerance: Option<f64>,
	function_tolerance: Option<f64>,
	step_tolerance: Option<f64>,
	target_value: Option<f64>,
	max_time: Option<f64>,
	max_function_evaluations: Option<usize>,
) -> PyResult<PySolverResult> {
	let stop = stopping_criterion(
		max_iterations,
		gradient_tolerance,
		function_tolerance,
		step_tolerance,
		target_value,
		max_time,
		max_function_evaluations,
	)?;

	let shape = manifold.inner.point_shape();
	let traced;
	let problem = match cost.cast::<PyProblem>() {
		Ok(problem) => problem.get(),
		Err(_) if cost.is_callable() => {
			traced = trace(cost, shape)?;
			traced.get()
		}
		Err(_) => {
			return Err(PyTypeError::new_err(format!(
				"the cost must be a problem of riemannopt.problems or a function, got {}",
				cost.get_type().name()?
			)));
		}
	};
	if let Some(x0) = &x0 {
		let given = Shape::of_array(x0.shape());
		if given != Some(shape) {
			return Err(value_error(format!(
				"x0 has shape {}, but the points of {} have shape {shape}",
				given.map_or_else(|| format!("{:?}", x0.shape()), |g| g.to_string()),
				manifold.description,
			)));
		}
	}
	if !problem.domain.contains(shape) {
		return Err(value_error(format!(
			"{} is defined on {}, but the points of {} have shape {shape}",
			problem.description(),
			problem.domain,
			manifold.description,
		)));
	}
	if let Some(pre) = preconditioner {
		pre.check_shape(shape)?;
	}
	let spec = preconditioner.map(|pre| &pre.spec);
	let mut solver = solver.map_or_else(
		|| DynSolver::Lbfgs(LBFGS::new(LBFGSConfig::default())),
		|s| s.inner.clone(),
	);

	// Runs every problem of the enum `$problems` on the manifold `$m`.
	macro_rules! run {
		($m:expr, $problem:expr, $problems:ident, [$($variant:ident),+]) => {{
			let point = match &x0 {
				Some(x0) => $m.point_from_numpy(x0)?,
				None => {
					let mut point = $m.allocate_point();
					$m.random_point(&mut rand::rng(), &mut point);
					point
				}
			};
			let mut pre = TypedPreconditioner::new(spec, $m);
			let result = py.detach(|| {
				with_solver!(&mut solver, |s| match $problem {
					$($problems::$variant(prob) => s.solve(prob, $m, &point, &mut pre, &stop),)+
				})
			});
			PySolverResult::new(py, $m, result)
		}};
	}
	macro_rules! vector {
		($m:expr, $problem:expr) => {
			run!(
				$m,
				$problem,
				DynVecProblem,
				[AutoDiff, Rayleigh, Quadratic, Rosenbrock]
			)
		};
	}
	macro_rules! matrix {
		($m:expr, $problem:expr) => {
			run!(
				$m,
				$problem,
				DynMatProblem,
				[AutoDiff, Brockett, Procrustes]
			)
		};
	}

	match (&manifold.inner, &problem.inner) {
		(DynManifold::Euclidean(m), DynProblem::Vec(prob)) => vector!(m, prob),
		(DynManifold::Sphere(m), DynProblem::Vec(prob)) => vector!(m, prob),
		(DynManifold::Hyperbolic(m), DynProblem::Vec(prob)) => vector!(m, prob),
		(DynManifold::Stiefel(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		(DynManifold::Grassmann(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		(DynManifold::Spd(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		(DynManifold::Oblique(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		_ => unreachable!("the domain of a problem only contains points of its kind"),
	}
}

/// The problem of minimising the Python function `cost` over points of
/// `shape`, recorded by `riemannopt._tracing`.
fn trace<'py>(cost: &Bound<'py, PyAny>, shape: Shape) -> PyResult<Bound<'py, PyProblem>> {
	let py = cost.py();
	let shape = match shape {
		Shape::Vector(n) => PyTuple::new(py, [n])?,
		Shape::Matrix(rows, cols) => PyTuple::new(py, [rows, cols])?,
	};
	let problem = py
		.import("riemannopt._tracing")?
		.getattr("trace")?
		.call1((cost, shape))?;
	Ok(problem.cast_into::<PyProblem>()?)
}

/// The criteria given to `minimize`, checked.
fn stopping_criterion(
	max_iterations: Option<usize>,
	gradient_tolerance: Option<f64>,
	function_tolerance: Option<f64>,
	step_tolerance: Option<f64>,
	target_value: Option<f64>,
	max_time: Option<f64>,
	max_function_evaluations: Option<usize>,
) -> PyResult<StoppingCriterion<f64>> {
	let stop = StoppingCriterion {
		max_iterations,
		max_time: max_time
			.map(|secs| positive("max_time", secs).map(Duration::from_secs_f64))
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
	if stop.max_iterations.is_none()
		&& stop.max_time.is_none()
		&& stop.max_function_evaluations.is_none()
		&& stop.gradient_tolerance.is_none()
		&& stop.function_tolerance.is_none()
		&& stop.step_tolerance.is_none()
		&& stop.target_value.is_none()
	{
		return Err(value_error("at least one stopping criterion is required"));
	}
	Ok(stop)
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
