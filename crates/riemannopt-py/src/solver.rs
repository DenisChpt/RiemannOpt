//! Solvers exposed to Python.
//!
//! A Python solver is an immutable description of an algorithm and its
//! parameters: `minimize` runs a copy of the Rust solver, so one solver can
//! serve any number of solves, concurrent ones included.

use pyo3::PyClass;
use pyo3::prelude::*;

use riemannopt_core::solver::conjugate_gradient::ConjugateGradientMethod;
use riemannopt_core::solver::sgd::MomentumMethod;
use riemannopt_core::solver::{
	Adam, AdamConfig, CGConfig, ConjugateGradient, LBFGS, LBFGSConfig, Newton, NewtonConfig, SGD,
	SGDConfig, TrustRegion, TrustRegionConfig,
};

use crate::convert::{float_repr, optional_float_repr, str_repr, value_error};

#[derive(Debug, Clone)]
pub(crate) enum DynSolver {
	Sgd(SGD<f64>),
	Adam(Adam<f64>),
	Lbfgs(LBFGS<f64>),
	ConjugateGradient(ConjugateGradient<f64>),
	TrustRegion(TrustRegion<f64>),
	Newton(Newton<f64>),
}

/// Runs `$body` with `$s` bound to the concrete solver of the `DynSolver`
/// `$dyn`.
macro_rules! with_solver {
	($dyn:expr, |$s:ident| $body:expr) => {
		match $dyn {
			DynSolver::Sgd($s) => $body,
			DynSolver::Adam($s) => $body,
			DynSolver::Lbfgs($s) => $body,
			DynSolver::ConjugateGradient($s) => $body,
			DynSolver::TrustRegion($s) => $body,
			DynSolver::Newton($s) => $body,
		}
	};
}

pub(crate) use with_solver;

/// An optimisation algorithm and its parameters, passed to ``minimize``.
///
/// The solvers are ``SGD``, ``Adam``, ``LBFGS``, ``ConjugateGradient``,
/// ``TrustRegion`` and ``Newton``. They are immutable, and a solver can be
/// used for any number of solves.
#[pyclass(name = "Solver", module = "riemannopt", frozen, subclass)]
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

impl PySolver {
	fn init<S>(solver: DynSolver, description: String) -> PyClassInitializer<S>
	where
		S: PyClass<BaseType = Self> + Default,
	{
		PyClassInitializer::from(Self {
			inner: solver,
			description,
		})
		.add_subclass(S::default())
	}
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

fn unit_interval(name: &str, value: f64) -> PyResult<f64> {
	if (0.0..1.0).contains(&value) {
		Ok(value)
	} else {
		Err(value_error(format!(
			"{name} must lie in [0, 1), got {value}"
		)))
	}
}

const fn python_bool(value: bool) -> &'static str {
	if value { "True" } else { "False" }
}

// ════════════════════════════════════════════════════════════════════════
//  Solvers
// ════════════════════════════════════════════════════════════════════════

/// Riemannian gradient descent with a constant step, optionally with
/// momentum (heavy ball, or Nesterov) and gradient norm clipping.
///
/// Args:
///     learning_rate: The step size.
///     momentum: The momentum coefficient, in [0, 1).
///     nesterov: Use Nesterov momentum instead of the heavy ball; needs a
///         positive momentum.
///     gradient_clip: Scale the gradient down to this norm when it exceeds
///         it.
#[pyclass(name = "SGD", module = "riemannopt", frozen, extends = PySolver)]
#[derive(Default)]
pub struct PySgd;

#[pymethods]
impl PySgd {
	#[new]
	#[pyo3(signature = (learning_rate=0.01, momentum=0.0, nesterov=false, gradient_clip=None))]
	fn new(
		py: Python<'_>,
		learning_rate: f64,
		momentum: f64,
		nesterov: bool,
		gradient_clip: Option<f64>,
	) -> PyResult<PyClassInitializer<Self>> {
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
			python_bool(nesterov),
			optional_float_repr(py, gradient_clip)?,
		);
		Ok(PySolver::init(
			DynSolver::Sgd(SGD::new(config)),
			description,
		))
	}
}

/// Riemannian Adam and AMSGrad (Bécigneul & Ganea, 2019), with a single
/// second moment, the running average of the squared gradient norm.
///
/// Args:
///     learning_rate: The step size α.
///     beta1: Decay rate of the first moment, in [0, 1).
///     beta2: Decay rate of the second moment, in [0, 1).
///     epsilon: Added to the square root of the second moment.
///     amsgrad: Divide by the largest second moment seen so far (AMSGrad).
///     gradient_clip: Scale the gradient down to this norm when it exceeds
///         it.
#[pyclass(name = "Adam", module = "riemannopt", frozen, extends = PySolver)]
#[derive(Default)]
pub struct PyAdam;

#[pymethods]
impl PyAdam {
	#[new]
	#[pyo3(signature = (
		learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, amsgrad=false, gradient_clip=None
	))]
	fn new(
		py: Python<'_>,
		learning_rate: f64,
		beta1: f64,
		beta2: f64,
		epsilon: f64,
		amsgrad: bool,
		gradient_clip: Option<f64>,
	) -> PyResult<PyClassInitializer<Self>> {
		let config = AdamConfig {
			learning_rate: positive("learning_rate", learning_rate)?,
			beta1: unit_interval("beta1", beta1)?,
			beta2: unit_interval("beta2", beta2)?,
			epsilon: positive("epsilon", epsilon)?,
			use_amsgrad: amsgrad,
			gradient_clip: gradient_clip
				.map(|clip| positive("gradient_clip", clip))
				.transpose()?,
		};
		let description = format!(
			"Adam(learning_rate={}, beta1={}, beta2={}, epsilon={}, amsgrad={}, gradient_clip={})",
			float_repr(py, learning_rate)?,
			float_repr(py, beta1)?,
			float_repr(py, beta2)?,
			float_repr(py, epsilon)?,
			python_bool(amsgrad),
			optional_float_repr(py, gradient_clip)?,
		);
		Ok(PySolver::init(
			DynSolver::Adam(Adam::new(config)),
			description,
		))
	}
}

/// Riemannian L-BFGS with a strong Wolfe line search.
///
/// Args:
///     memory: Number of curvature pairs kept.
#[pyclass(name = "LBFGS", module = "riemannopt", frozen, extends = PySolver)]
#[derive(Default)]
pub struct PyLbfgs;

#[pymethods]
impl PyLbfgs {
	#[new]
	#[pyo3(signature = (memory=10))]
	fn new(memory: usize) -> PyResult<PyClassInitializer<Self>> {
		if memory == 0 {
			return Err(value_error("memory must be at least 1"));
		}
		let config = LBFGSConfig {
			memory_size: memory,
			..LBFGSConfig::default()
		};
		Ok(PySolver::init(
			DynSolver::Lbfgs(LBFGS::new(config)),
			format!("LBFGS(memory={memory})"),
		))
	}
}

/// The β formulas of ``ConjugateGradient``, by their names in Python.
const BETA_RULES: [(&str, ConjugateGradientMethod); 6] = [
	("fletcher-reeves", ConjugateGradientMethod::FletcherReeves),
	("polak-ribiere", ConjugateGradientMethod::PolakRibiere),
	("hestenes-stiefel", ConjugateGradientMethod::HestenesStiefel),
	("dai-yuan", ConjugateGradientMethod::DaiYuan),
	("hager-zhang", ConjugateGradientMethod::HagerZhang),
	("liu-storey", ConjugateGradientMethod::LiuStorey),
];

/// Riemannian nonlinear conjugate gradient with the line search of Hager
/// and Zhang (CG_DESCENT), which reaches gradients at the rounding error of
/// the cost.
///
/// Args:
///     beta_rule: The formula for β: ``"hager-zhang"``, the default,
///         ``"fletcher-reeves"``, ``"polak-ribiere"`` (truncated at 0),
///         ``"hestenes-stiefel"``, ``"dai-yuan"`` or ``"liu-storey"``.
#[pyclass(
	name = "ConjugateGradient",
	module = "riemannopt",
	frozen,
	extends = PySolver
)]
#[derive(Default)]
pub struct PyConjugateGradient;

#[pymethods]
impl PyConjugateGradient {
	#[new]
	#[pyo3(signature = (beta_rule="hager-zhang"))]
	fn new(py: Python<'_>, beta_rule: &str) -> PyResult<PyClassInitializer<Self>> {
		let Some(&(_, method)) = BETA_RULES.iter().find(|(name, _)| *name == beta_rule) else {
			let names: Vec<String> = BETA_RULES
				.iter()
				.map(|(name, _)| format!("'{name}'"))
				.collect();
			return Err(value_error(format!(
				"beta_rule must be one of {}, got {}",
				names.join(", "),
				str_repr(py, beta_rule)?
			)));
		};
		Ok(PySolver::init(
			DynSolver::ConjugateGradient(ConjugateGradient::new(
				CGConfig::new().with_method(method),
			)),
			format!("ConjugateGradient(beta_rule={})", str_repr(py, beta_rule)?),
		))
	}
}

/// Riemannian trust regions with a truncated conjugate gradient inner
/// solver (Steihaug–Toint).
#[pyclass(name = "TrustRegion", module = "riemannopt", frozen, extends = PySolver)]
#[derive(Default)]
pub struct PyTrustRegion;

#[pymethods]
impl PyTrustRegion {
	#[new]
	fn new() -> PyClassInitializer<Self> {
		PySolver::init(
			DynSolver::TrustRegion(TrustRegion::new(TrustRegionConfig::default())),
			"TrustRegion()".to_owned(),
		)
	}
}

/// Inexact Riemannian Newton: a truncated conjugate gradient solves the
/// Newton equation, then an Armijo backtracking globalises the step.
#[pyclass(name = "Newton", module = "riemannopt", frozen, extends = PySolver)]
#[derive(Default)]
pub struct PyNewton;

#[pymethods]
impl PyNewton {
	#[new]
	fn new() -> PyClassInitializer<Self> {
		PySolver::init(
			DynSolver::Newton(Newton::new(NewtonConfig::default())),
			"Newton()".to_owned(),
		)
	}
}
