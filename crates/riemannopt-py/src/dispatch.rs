//! `solve`: checks the arguments, then runs the solver without the GIL on
//! the concrete (solver, manifold, problem, preconditioner) combination.

use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;

use riemannopt_core::solver::Solver;

use crate::convert::{Shape, value_error};
use crate::manifold::{DynManifold, PyManifold, PyPoint};
use crate::preconditioner::{PyPreconditioner, TypedPreconditioner};
use crate::problem::{DynMatProblem, DynProblem, DynVecProblem, PyProblem};
use crate::result::PySolverResult;
use crate::solver::{DynSolver, PySolver, with_solver};
use crate::stopping::PyStoppingCriterion;

/// Minimise `problem` over `manifold` from `initial_point`.
///
/// Args:
///     solver: The algorithm: ``SGD``, ``Adam``, ``LBFGS``,
///         ``ConjugateGradient``, ``TrustRegion`` or ``Newton``.
///     problem: The cost function.
///     manifold: The manifold the minimisation is constrained to.
///     initial_point: A point of the manifold, with the shape of its points.
///     stopping: The stopping criteria; 1000 iterations and a gradient norm
///         of 1e-6 by default.
///     preconditioner: An approximation of the inverse Hessian, used by
///         ``SGD``, ``ConjugateGradient``, ``TrustRegion`` and ``Newton``
///         (``Adam`` and ``LBFGS`` ignore it); none by default.
///
/// Raises:
///     ValueError: If the shapes of the arguments disagree or if the initial
///         point is not on the manifold.
#[pyfunction]
#[pyo3(signature = (solver, problem, manifold, initial_point, stopping=None, preconditioner=None))]
pub fn solve(
	py: Python<'_>,
	solver: &PySolver,
	problem: &PyProblem,
	manifold: &PyManifold,
	initial_point: PyReadonlyArrayDyn<'_, f64>,
	stopping: Option<&PyStoppingCriterion>,
	preconditioner: Option<&PyPreconditioner>,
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
	if let Some(pre) = preconditioner {
		pre.check_shape(shape)?;
	}
	let spec = preconditioner.map(|pre| &pre.spec);
	let stop = stopping.map_or_default(|s| s.inner.clone());
	let mut solver = solver.inner.clone();

	// Runs every problem of the enum `$problems` on the manifold `$m`.
	macro_rules! run {
		($m:expr, $problem:expr, $problems:ident, $result:path, [$($variant:ident),+]) => {{
			let point = $m.point_from_numpy(&initial_point)?;
			let mut pre = TypedPreconditioner::new(spec, $m);
			py.detach(|| {
				with_solver!(&mut solver, |s| match $problem {
					$($problems::$variant(prob) => $result(s.solve(prob, $m, &point, &mut pre, &stop)),)+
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
		(DynManifold::Spd(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		(DynManifold::Oblique(m), DynProblem::Mat(prob)) => matrix!(m, prob),
		_ => unreachable!("the domain of a problem only contains points of its kind"),
	};
	Ok(result)
}
