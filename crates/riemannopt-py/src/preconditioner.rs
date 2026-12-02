//! Preconditioners exposed to Python.
//!
//! A Python preconditioner is an immutable description: `minimize` builds a
//! [`TypedPreconditioner`] for the manifold of the solve, whose state (the
//! curvature pairs of L-BFGS) lives in the workspace of that solve. The
//! solvers are thus compiled once per manifold and problem, whichever
//! preconditioner is used: a preconditioner is applied a few times per
//! iteration, and the match on its kind is negligible next to the linear
//! algebra of the application.

use numpy::{AllowTypeChange, PyArrayLikeDyn, PyUntypedArrayMethods};
use pyo3::PyClass;
use pyo3::prelude::*;

use riemannopt_core::manifold::Manifold;
use riemannopt_core::preconditioner::{
	ElementWise, JacobiPreconditioner, LbfgsPreconditioner, Preconditioner,
};

use crate::convert::{Shape, float_repr, optional_float_repr, value_error};

#[derive(Debug, Clone)]
pub(crate) enum PreconditionerSpec {
	Lbfgs(LbfgsPreconditioner<f64>),
	Jacobi {
		/// Entries in column-major order, that of the tangent vectors.
		diagonal: Vec<f64>,
		shape: Shape,
		floor: f64,
	},
}

/// An approximation of the inverse Hessian, passed to ``minimize``.
///
/// The preconditioners are ``JacobiPreconditioner`` and
/// ``LBFGSPreconditioner``. ``SGD``, ``ConjugateGradient``, ``TrustRegion``
/// and ``Newton`` use them; ``Adam`` and ``LBFGS``, which build their own
/// scaling, ignore them.
#[pyclass(name = "Preconditioner", module = "riemannopt", frozen, subclass)]
pub struct PyPreconditioner {
	pub(crate) spec: PreconditionerSpec,
	/// The call that created the preconditioner.
	description: String,
}

#[pymethods]
impl PyPreconditioner {
	fn __repr__(&self) -> &str {
		&self.description
	}
}

impl PyPreconditioner {
	fn init<S>(spec: PreconditionerSpec, description: String) -> PyClassInitializer<S>
	where
		S: PyClass<BaseType = Self> + Default,
	{
		PyClassInitializer::from(Self { spec, description }).add_subclass(S::default())
	}

	/// Checks that the preconditioner applies to points of `shape`.
	pub(crate) fn check_shape(&self, shape: Shape) -> PyResult<()> {
		match self.spec {
			PreconditionerSpec::Jacobi {
				shape: diagonal, ..
			} if diagonal != shape => Err(value_error(format!(
				"the Jacobi diagonal has shape {diagonal}, but the points have shape {shape}"
			))),
			_ => Ok(()),
		}
	}
}

/// The L-BFGS approximation of the inverse Hessian built from the last
/// steps of the solver (two-loop recursion).
///
/// The curvature pairs are collected during a solve and start empty at the
/// next one.
///
/// Args:
///     memory: Number of curvature pairs kept (5 to 20 is typical).
///     initial_scale: Fixed scaling γ of H₀ = γI; by default the
///         Shanno–Phua scaling ⟨s, y⟩/⟨y, y⟩ of the newest pair.
#[pyclass(
	name = "LBFGSPreconditioner",
	module = "riemannopt",
	frozen,
	extends = PyPreconditioner
)]
#[derive(Default)]
pub struct PyLbfgsPreconditioner;

#[pymethods]
impl PyLbfgsPreconditioner {
	#[new]
	#[pyo3(signature = (memory=10, initial_scale=None))]
	fn new(
		py: Python<'_>,
		memory: usize,
		initial_scale: Option<f64>,
	) -> PyResult<PyClassInitializer<Self>> {
		if memory == 0 {
			return Err(value_error("memory must be at least 1"));
		}
		let mut pre = LbfgsPreconditioner::new(memory);
		if let Some(gamma) = initial_scale {
			if !(gamma > 0.0 && gamma.is_finite()) {
				return Err(value_error(format!(
					"initial_scale must be positive and finite, got {gamma}"
				)));
			}
			pre = pre.with_initial_scale(gamma);
		}
		let description = format!(
			"LBFGSPreconditioner(memory={memory}, initial_scale={})",
			optional_float_repr(py, initial_scale)?
		);
		Ok(PyPreconditioner::init(
			PreconditionerSpec::Lbfgs(pre),
			description,
		))
	}
}

/// The diagonal preconditioner v ↦ Proj(v ⊘ d), for an approximation d of
/// the diagonal of the Hessian such as ``np.abs(np.diag(A))``.
///
/// Args:
///     diagonal: Positive entries, with the shape of the points.
///     floor: Lower bound applied to the entries, against division by
///         nearly zero.
#[pyclass(
	name = "JacobiPreconditioner",
	module = "riemannopt",
	frozen,
	extends = PyPreconditioner
)]
#[derive(Default)]
pub struct PyJacobiPreconditioner;

#[pymethods]
impl PyJacobiPreconditioner {
	#[new]
	#[pyo3(signature = (diagonal, floor=1e-12))]
	fn new(
		py: Python<'_>,
		diagonal: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
		floor: f64,
	) -> PyResult<PyClassInitializer<Self>> {
		let shape = Shape::of_array(diagonal.shape()).ok_or_else(|| {
			value_error(format!(
				"the diagonal must be 1-D or 2-D, got {}-D",
				diagonal.ndim()
			))
		})?;
		if !(floor > 0.0 && floor.is_finite()) {
			return Err(value_error(format!(
				"floor must be positive and finite, got {floor}"
			)));
		}
		let view = diagonal.as_array();
		// Column-major order, that of the tangent vectors.
		let entries: Vec<f64> = view.t().iter().copied().collect();
		if entries.iter().any(|&d| !(d > 0.0 && d.is_finite())) {
			return Err(value_error(
				"the diagonal entries must be positive and finite",
			));
		}
		let description = format!(
			"JacobiPreconditioner(<array of shape {shape}>, floor={})",
			float_repr(py, floor)?
		);
		Ok(PyPreconditioner::init(
			PreconditionerSpec::Jacobi {
				diagonal: entries,
				shape,
				floor,
			},
			description,
		))
	}
}

// ════════════════════════════════════════════════════════════════════════
//  The preconditioner of a solve
// ════════════════════════════════════════════════════════════════════════

/// A preconditioner of any kind for the manifold `M`.
#[derive(Debug)]
pub(crate) enum TypedPreconditioner<M: Manifold<f64>> {
	Identity,
	Lbfgs(LbfgsPreconditioner<f64>),
	Jacobi(JacobiPreconditioner<f64, M>),
}

impl<M> TypedPreconditioner<M>
where
	M: Manifold<f64>,
	M::TangentVector: ElementWise<f64>,
{
	/// The preconditioner `spec` describes, the identity for `None`; a
	/// Jacobi diagonal has been checked against the points of `manifold`.
	pub(crate) fn new(spec: Option<&PreconditionerSpec>, manifold: &M) -> Self {
		match spec {
			None => Self::Identity,
			Some(PreconditionerSpec::Lbfgs(pre)) => Self::Lbfgs(pre.clone()),
			Some(PreconditionerSpec::Jacobi {
				diagonal, floor, ..
			}) => {
				let mut d = manifold.allocate_tangent();
				debug_assert_eq!(diagonal.len(), d.ew_len());
				d.ew_copy_from_slice(diagonal);
				Self::Jacobi(JacobiPreconditioner::fixed(d).with_floor(*floor))
			}
		}
	}
}

type LbfgsWorkspace<M> = <LbfgsPreconditioner<f64> as Preconditioner<f64, M>>::Workspace;
type JacobiWorkspace<M> = <JacobiPreconditioner<f64, M> as Preconditioner<f64, M>>::Workspace;

/// The workspace of a [`TypedPreconditioner`], of the same kind.
pub(crate) enum TypedWorkspace<M: Manifold<f64>>
where
	M::TangentVector: ElementWise<f64>,
{
	Identity,
	Lbfgs(LbfgsWorkspace<M>),
	Jacobi(JacobiWorkspace<M>),
}

const MISMATCH: &str = "a preconditioner only receives the workspace it created";

impl<M> Preconditioner<f64, M> for TypedPreconditioner<M>
where
	M: Manifold<f64>,
	M::TangentVector: ElementWise<f64>,
{
	type Workspace = TypedWorkspace<M>;

	fn create_workspace(&self, manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		match self {
			Self::Identity => TypedWorkspace::Identity,
			Self::Lbfgs(pre) => TypedWorkspace::Lbfgs(pre.create_workspace(manifold, proto_point)),
			Self::Jacobi(pre) => {
				TypedWorkspace::Jacobi(pre.create_workspace(manifold, proto_point))
			}
		}
	}

	fn apply(
		&self,
		manifold: &M,
		point: &M::Point,
		v: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		man_ws: &mut M::Workspace,
	) {
		match (self, ws) {
			(Self::Identity, TypedWorkspace::Identity) => manifold.copy_tangent(result, v),
			(Self::Lbfgs(pre), TypedWorkspace::Lbfgs(ws)) => {
				pre.apply(manifold, point, v, result, ws, man_ws);
			}
			(Self::Jacobi(pre), TypedWorkspace::Jacobi(ws)) => {
				pre.apply(manifold, point, v, result, ws, man_ws);
			}
			_ => unreachable!("{MISMATCH}"),
		}
	}

	fn update(
		&mut self,
		manifold: &M,
		old_point: &M::Point,
		new_point: &M::Point,
		step: &M::TangentVector,
		old_gradient: &M::TangentVector,
		new_gradient: &M::TangentVector,
		ws: &mut Self::Workspace,
		man_ws: &mut M::Workspace,
	) {
		match (self, ws) {
			(Self::Identity, TypedWorkspace::Identity) => {}
			(Self::Lbfgs(pre), TypedWorkspace::Lbfgs(ws)) => pre.update(
				manifold,
				old_point,
				new_point,
				step,
				old_gradient,
				new_gradient,
				ws,
				man_ws,
			),
			(Self::Jacobi(pre), TypedWorkspace::Jacobi(ws)) => pre.update(
				manifold,
				old_point,
				new_point,
				step,
				old_gradient,
				new_gradient,
				ws,
				man_ws,
			),
			_ => unreachable!("{MISMATCH}"),
		}
	}

	fn reset(&mut self, ws: &mut Self::Workspace) {
		match (self, ws) {
			(Self::Identity, TypedWorkspace::Identity) => {}
			(Self::Lbfgs(pre), TypedWorkspace::Lbfgs(ws)) => {
				Preconditioner::<f64, M>::reset(pre, ws);
			}
			(Self::Jacobi(pre), TypedWorkspace::Jacobi(ws)) => pre.reset(ws),
			_ => unreachable!("{MISMATCH}"),
		}
	}

	fn is_identity(&self) -> bool {
		matches!(self, Self::Identity)
	}
}
