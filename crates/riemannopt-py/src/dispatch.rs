//! `solve`: checks the arguments, then runs the solver without the GIL on
//! the concrete (solver, manifold, problem, preconditioner) combination.

use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;

use riemannopt_core::solver::Solver;

use crate::convert::{Shape, value_error};
use crate::manifold::{DynManifold, PyManifold, PyPoint};
use crate::preconditioner::{DynPreconditioner, PyPreconditioner, with_preconditioner};
use crate::problem::{DynMatProblem, DynProblem, DynVecProblem, PyProblem};
use crate::result::PySolverResult;
use crate::solver::{DynSolver, PySolver, with_solver};
use crate::stopping::PyStoppingCriterion;

/// Minimise `problem` over `manifold` from `initial_point`.
///
/// Args:
///     solver: The algorithm, from ``SGD``, ``Adam``, ``LBFGS``, ``CG`` or
///         ``TrustRegion``.
///     problem: The cost function.
///     manifold: The manifold the minimisation is constrained to.
///     initial_point: A point of the manifold, with the shape of its points.
///     stopping: The stopping criteria; 1000 iterations and a gradient norm
///         of 1e-6 by default.
///     preconditioner: An approximation of the inverse Hessian, used by
///         ``SGD``, ``CG`` and ``TrustRegion`` (``Adam`` and ``LBFGS``
///         ignore it).
///
/// Raises:
///     ValueError: If the shapes of the arguments disagree or if the initial
///         point is not on the manifold.
#[pyfunction]
#[pyo3(signature = (solver, problem, manifold, initial_point, stopping=None, preconditioner=None))]
pub fn solve(
	py: Python<'_>,
	solver: &mut PySolver,
	problem: &PyProblem,
	manifold: &PyManifold,
	initial_point: PyReadonlyArrayDyn<'_, f64>,
	stopping: Option<&PyStoppingCriterion>,
	preconditioner: Option<&mut PyPreconditioner>,
) -> PyResult<PySolverResult> {
	let shape = manifold.inner.point_shape();
	let given = Shape::of_array(initial_point.shape());
	if given != Some(shape) {
		return Err(value_error(format!(
			"initial_point has shape {}, but the points of {} have shape {shape}",
			given.map_or_else(|| format!("{:?}", initial_point.shape()), |g| g.to_string()),
			manifold.description,
		)));
	}
	if !problem.domain.contains(shape) {
		return Err(value_error(format!(
			"{} is defined on {}, but the points of {} have shape {shape}",
			problem.description(),
			problem.domain,
			manifold.description,
		)));
	}
	let mut identity = DynPreconditioner::default();
	let pre = match preconditioner {
		Some(pre) => {
			pre.check_shape(shape)?;
			&mut pre.inner
		}
		None => &mut identity,
	};
	let stop = stopping.map(|s| s.inner.clone()).unwrap_or_default();
	let solver = &mut solver.inner;

	// Runs every problem of the enum `$problems` on the manifold `$m`.
	macro_rules! run {
		($m:expr, $problem:expr, $problems:ident, $result:path, [$($variant:ident),+]) => {{
			let point = $m.point_from_numpy(&initial_point)?;
			py.detach(|| {
				with_solver!(solver, |s| {
					with_preconditioner!(pre, $m, |p| match $problem {
						$($problems::$variant(prob) => $result(s.solve(prob, $m, &point, p, &stop)),)+
					})
				})
			})
		}};
	}
	macro_rules! vector {
		($m:expr, $problem:expr) => {
			run!(
				$m,
				$problem,
				DynVecProblem,
				PySolverResult::from_vector,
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
				PySolverResult::from_matrix,
				[AutoDiff, Brockett, Procrustes]
			)
		};
	}

	let result = match (&manifold.inner, &problem.inner) {
		(DynManifold::Euclidean(m), DynProblem::Vec(prob)) => vector!(m, prob),
		(DynManifold::Sphere(m), DynProblem::Vec(prob)) => vector!(m, prob),
		(DynManifold::Hyperbolic(m), DynProblem::Vec(prob)) => vector!(m, prob),
		(DynManifold::Stiefel(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		(DynManifold::Grassmann(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		(DynManifold::SPD(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		(DynManifold::Oblique(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		_ => unreachable!("the domain of a problem only contains points of its kind"),
	};
	Ok(result)
}
