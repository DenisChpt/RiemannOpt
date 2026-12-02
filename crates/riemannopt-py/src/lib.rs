//! Python bindings of `RiemannOpt`.
//!
//! Every argument is validated when it crosses the boundary and raises
//! `ValueError` if invalid; `solve` then releases the GIL for the whole
//! optimisation, which runs in Rust (cost functions recorded with an
//! `AdSession` included).

use pyo3::prelude::*;

mod autodiff;
mod convert;
mod dispatch;
mod manifold;
mod preconditioner;
mod problem;
mod result;
mod solver;
mod stopping;

/// Runs every linear algebra kernel on the calling thread.
#[pyfunction]
fn disable_parallelism() {
	riemannopt_core::linalg::parallel_policy::disable_parallelism();
}

/// Lets large linear algebra kernels run in parallel (the default).
#[pyfunction]
fn enable_parallelism() {
	riemannopt_core::linalg::parallel_policy::enable_parallelism();
}

#[pymodule]
#[pyo3(name = "_native")]
fn native(m: &Bound<'_, PyModule>) -> PyResult<()> {
	m.add_function(wrap_pyfunction!(disable_parallelism, m)?)?;
	m.add_function(wrap_pyfunction!(enable_parallelism, m)?)?;
	// Manifold
	m.add_class::<manifold::PyManifold>()?;
	m.add_class::<manifold::PyEuclidean>()?;
	m.add_class::<manifold::PySphere>()?;
	m.add_class::<manifold::PyStiefel>()?;
	m.add_class::<manifold::PyGrassmann>()?;
	m.add_class::<manifold::PyOblique>()?;
	m.add_class::<manifold::PySpd>()?;
	m.add_class::<manifold::PyHyperbolic>()?;

	// Solvers
	m.add_class::<solver::PySolver>()?;
	m.add_class::<solver::PySgd>()?;
	m.add_class::<solver::PyAdam>()?;
	m.add_class::<solver::PyLbfgs>()?;
	m.add_class::<solver::PyConjugateGradient>()?;
	m.add_class::<solver::PyTrustRegion>()?;
	m.add_class::<solver::PyNewton>()?;

	// AutoDiff
	m.add_class::<autodiff::PyAdSession>()?;
	m.add_class::<autodiff::ScalarVar>()?;
	m.add_class::<autodiff::VectorVar>()?;
	m.add_class::<autodiff::MatrixVar>()?;

	// Problem
	m.add_class::<problem::PyProblem>()?;
	m.add_function(wrap_pyfunction!(problem::rayleigh_quotient, m)?)?;
	m.add_function(wrap_pyfunction!(problem::quadratic_cost, m)?)?;
	m.add_function(wrap_pyfunction!(problem::rosenbrock, m)?)?;
	m.add_function(wrap_pyfunction!(problem::brockett_cost, m)?)?;
	m.add_function(wrap_pyfunction!(problem::procrustes, m)?)?;

	// Preconditioner
	m.add_class::<preconditioner::PyPreconditioner>()?;
	m.add_class::<preconditioner::PyJacobiPreconditioner>()?;
	m.add_class::<preconditioner::PyLbfgsPreconditioner>()?;

	// Result + Stopping
	m.add_class::<result::PySolverResult>()?;
	m.add_class::<stopping::PyStoppingCriterion>()?;

	// Top-level solve
	m.add_function(wrap_pyfunction!(dispatch::solve, m)?)?;

	Ok(())
}
