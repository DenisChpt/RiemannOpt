use pyo3::prelude::*;

use riemannopt_core::solver::sgd::MomentumMethod;
use riemannopt_core::solver::{
	Adam, AdamConfig, CGConfig, ConjugateGradient, LBFGS, LBFGSConfig, SGD, SGDConfig, TrustRegion,
	TrustRegionConfig,
};

use crate::convert::{float_repr, optional_float_repr, value_error};

// ════════════════════════════════════════════════════════════════════════
//  Dynamic solver enum
// ════════════════════════════════════════════════════════════════════════

pub(crate) enum DynSolver {
	Sgd(SGD<f64>),
	Adam(Adam<f64>),
	Lbfgs(LBFGS<f64>),
	CG(ConjugateGradient<f64>),
	TrustRegion(TrustRegion<f64>),
}

/// Dispatch on `DynSolver`. Calls $body with $s bound to the concrete solver.
///
/// `$dyn` must be a `&mut DynSolver`; `$s` is bound as `&mut` to the
/// concrete solver through the default binding mode.
macro_rules! with_solver {
	($dyn:expr, |$s:ident| $body:expr) => {
		match $dyn {
			DynSolver::Sgd($s) => $body,
			DynSolver::Adam($s) => $body,
			DynSolver::Lbfgs($s) => $body,
			DynSolver::CG($s) => $body,
			DynSolver::TrustRegion($s) => $body,
		}
	};
}

pub(crate) use with_solver;

// ════════════════════════════════════════════════════════════════════════
//  Python class
// ════════════════════════════════════════════════════════════════════════

/// An optimisation algorithm, created by `SGD`, `Adam`, `LBFGS`, `CG` or
/// `TrustRegion` and passed to `solve`.
#[pyclass(name = "Solver", module = "riemannopt")]
pub struct PySolver {
	pub(crate) inner: DynSolver,
	/// The call that created the solver, all its arguments included.
	description: String,
}

#[pymethods]
impl PySolver {
	fn __repr__(&self) -> &str {
		&self.description
	}
}

// ════════════════════════════════════════════════════════════════════════
//  Factory functions (Python calls SGD(...), Adam(...), etc.)
// ════════════════════════════════════════════════════════════════════════

fn positive(name: &str, value: f64) -> PyResult<f64> {
	if value > 0.0 && value.is_finite() {
		Ok(value)
	} else {
		Err(value_error(format!(
			"{name} must be positive and finite, got {value}"
		)))
	}
}

fn unit_interval(name: &str, value: f64) -> PyResult<f64> {
	if (0.0..1.0).contains(&value) {
		Ok(value)
	} else {
		Err(value_error(format!(
			"{name} must lie in [0, 1), got {value}"
		)))
	}
}

/// Riemannian gradient descent with a constant step, optionally with
/// momentum (heavy ball, or Nesterov) and gradient norm clipping.
#[pyfunction]
#[pyo3(signature = (learning_rate=0.01, momentum=0.0, nesterov=false, gradient_clip=None))]
pub fn sgd(
	py: Python<'_>,
	learning_rate: f64,
	momentum: f64,
	nesterov: bool,
	gradient_clip: Option<f64>,
) -> PyResult<PySolver> {
	let learning_rate = positive("learning_rate", learning_rate)?;
	let coefficient = unit_interval("momentum", momentum)?;
	let method = match (coefficient > 0.0, nesterov) {
		(false, false) => MomentumMethod::None,
		(false, true) => return Err(value_error("nesterov=True needs a positive momentum")),
		(true, false) => MomentumMethod::Classical { coefficient },
		(true, true) => MomentumMethod::Nesterov { coefficient },
	};
	let mut config = SGDConfig::new()
		.with_constant_step_size(learning_rate)
		.with_momentum(method);
	if let Some(clip) = gradient_clip {
		config = config.with_gradient_clip(positive("gradient_clip", clip)?);
	}
	let description = format!(
		"SGD(learning_rate={}, momentum={}, nesterov={}, gradient_clip={})",
		float_repr(py, learning_rate)?,
		float_repr(py, momentum)?,
		if nesterov { "True" } else { "False" },
		optional_float_repr(py, gradient_clip)?,
	);
	Ok(PySolver {
		inner: DynSolver::Sgd(SGD::new(config)),
		description,
	})
}

/// Riemannian Adam (Bécigneul & Ganea, 2019).
#[pyfunction]
#[pyo3(signature = (learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8))]
pub fn adam(
	py: Python<'_>,
	learning_rate: f64,
	beta1: f64,
	beta2: f64,
	epsilon: f64,
) -> PyResult<PySolver> {
	let config = AdamConfig {
		learning_rate: positive("learning_rate", learning_rate)?,
		beta1: unit_interval("beta1", beta1)?,
		beta2: unit_interval("beta2", beta2)?,
		epsilon: positive("epsilon", epsilon)?,
		use_amsgrad: false,
		gradient_clip: None,
	};
	let description = format!(
		"Adam(learning_rate={}, beta1={}, beta2={}, epsilon={})",
		float_repr(py, learning_rate)?,
		float_repr(py, beta1)?,
		float_repr(py, beta2)?,
		float_repr(py, epsilon)?,
	);
	Ok(PySolver {
		inner: DynSolver::Adam(Adam::new(config)),
		description,
	})
}

/// Riemannian L-BFGS with a strong Wolfe line search, keeping `memory`
/// curvature pairs.
#[pyfunction]
#[pyo3(signature = (memory=10))]
pub fn lbfgs(memory: usize) -> PyResult<PySolver> {
	if memory == 0 {
		return Err(value_error("memory must be at least 1"));
	}
	Ok(PySolver {
		inner: DynSolver::Lbfgs(LBFGS::new(LBFGSConfig {
			memory_size: memory,
			..LBFGSConfig::default()
		})),
		description: format!("LBFGS(memory={memory})"),
	})
}

/// Riemannian nonlinear conjugate gradient.
#[pyfunction]
pub fn cg() -> PySolver {
	PySolver {
		inner: DynSolver::CG(ConjugateGradient::new(CGConfig::default())),
		description: "CG()".to_owned(),
	}
}

/// Riemannian trust region with a truncated conjugate gradient inner
/// solver (Steihaug–Toint).
#[pyfunction]
pub fn trust_region() -> PySolver {
	PySolver {
		inner: DynSolver::TrustRegion(TrustRegion::new(TrustRegionConfig::default())),
		description: "TrustRegion()".to_owned(),
	}
}
