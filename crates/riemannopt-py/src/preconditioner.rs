//! Preconditioners exposed to Python.
//!
//! The Jacobi preconditioner stores a tangent vector, whose type depends on
//! the manifold; `DynPreconditioner::Jacobi` keeps the diagonal untyped and
//! the typed preconditioner is built once per `solve`, when the manifold is
//! known.

use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;

use riemannopt_core::manifold::Manifold;
use riemannopt_core::preconditioner::{
	ElementWise, IdentityPreconditioner, JacobiPreconditioner, LbfgsPreconditioner,
};

use crate::convert::{Shape, float_repr, optional_float_repr, value_error};

#[derive(Debug)]
pub enum DynPreconditioner {
	Identity(IdentityPreconditioner),
	Lbfgs(LbfgsPreconditioner<f64>),
	Jacobi {
		/// Entries in column-major order.
		diagonal: Vec<f64>,
		shape: Shape,
		floor: f64,
	},
}

impl Default for DynPreconditioner {
	fn default() -> Self {
		Self::Identity(IdentityPreconditioner)
	}
}

/// The Jacobi preconditioner of `manifold` with the given diagonal, whose
/// shape `solve` has checked against the points of the manifold.
pub fn build_jacobi<M: Manifold<f64>>(
	manifold: &M,
	diagonal: &[f64],
	floor: f64,
) -> JacobiPreconditioner<f64, M>
where
	M::TangentVector: ElementWise<f64>,
{
	let mut d = manifold.allocate_tangent();
	debug_assert_eq!(diagonal.len(), d.ew_len());
	d.ew_copy_from_slice(diagonal);
	JacobiPreconditioner::fixed(d).with_floor(floor)
}

/// Runs `$body` with `$p` bound to the concrete preconditioner for the
/// manifold `$m`.
macro_rules! with_preconditioner {
	($pre:expr, $m:expr, |$p:ident| $body:expr) => {
		match $pre {
			DynPreconditioner::Identity($p) => $body,
			DynPreconditioner::Lbfgs($p) => $body,
			DynPreconditioner::Jacobi {
				diagonal, floor, ..
			} => {
				let mut jacobi = $crate::preconditioner::build_jacobi($m, diagonal, *floor);
				let $p = &mut jacobi;
				$body
			}
		}
	};
}

pub(crate) use with_preconditioner;

/// An approximation of the inverse Hessian, used by ``SGD``, ``CG`` and
/// ``TrustRegion`` (``Adam`` and ``LBFGS`` ignore it).
///
/// Created by ``Preconditioner.identity()``, ``Preconditioner.lbfgs()`` or
/// ``Preconditioner.jacobi(diagonal)``.
#[pyclass(name = "Preconditioner", module = "riemannopt")]
#[derive(Debug)]
pub struct PyPreconditioner {
	pub inner: DynPreconditioner,
	/// The call that created the preconditioner.
	description: String,
}

impl PyPreconditioner {
	/// Checks that the preconditioner applies to points of `shape`.
	pub(crate) fn check_shape(&self, shape: Shape) -> PyResult<()> {
		match self.inner {
			DynPreconditioner::Jacobi {
				shape: diagonal, ..
			} if diagonal != shape => Err(value_error(format!(
				"the Jacobi diagonal has shape {diagonal}, but the points have shape {shape}"
			))),
			_ => Ok(()),
		}
	}
}

#[pymethods]
impl PyPreconditioner {
	/// No preconditioning, the default.
	#[staticmethod]
	fn identity() -> Self {
		Self {
			inner: DynPreconditioner::Identity(IdentityPreconditioner),
			description: "Preconditioner.identity()".to_owned(),
		}
	}

	/// The L-BFGS approximation of the inverse Hessian built from the last
	/// `memory` steps of the solver (two-loop recursion).
	///
	/// The curvature pairs are collected during each ``solve`` and start
	/// empty at the next one.
	///
	/// Args:
	///     memory: Number of curvature pairs kept (5 to 20 is typical).
	///     initial_scale: Fixed scaling γ of H₀ = γI; by default the
	///         Shanno–Phua scaling ⟨s, y⟩/⟨y, y⟩ of the newest pair.
	#[staticmethod]
	#[pyo3(signature = (memory=10, initial_scale=None))]
	fn lbfgs(py: Python<'_>, memory: usize, initial_scale: Option<f64>) -> PyResult<Self> {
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
		Ok(Self {
			inner: DynPreconditioner::Lbfgs(pre),
			description: format!(
				"Preconditioner.lbfgs(memory={memory}, initial_scale={})",
				optional_float_repr(py, initial_scale)?
			),
		})
	}

	/// The diagonal preconditioner v ↦ Proj(v ⊘ d), for an approximation d
	/// of the diagonal of the Hessian such as ``np.abs(np.diag(A))``.
	///
	/// Args:
	///     diagonal: Positive entries, with the shape of the points.
	///     floor: Lower bound applied to the entries, against division by
	///         nearly zero.
	#[staticmethod]
	#[pyo3(signature = (diagonal, floor=1e-12))]
	fn jacobi(py: Python<'_>, diagonal: PyReadonlyArrayDyn<'_, f64>, floor: f64) -> PyResult<Self> {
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
		Ok(Self {
			inner: DynPreconditioner::Jacobi {
				diagonal: entries,
				shape,
				floor,
			},
			description: format!(
				"Preconditioner.jacobi(<array of shape {shape}>, floor={})",
				float_repr(py, floor)?
			),
		})
	}

	fn __repr__(&self) -> &str {
		&self.description
	}
}
