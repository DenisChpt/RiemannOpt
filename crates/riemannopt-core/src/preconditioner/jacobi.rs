//! Jacobi (diagonal) preconditioner.
//!
//! Approximates the inverse Hessian by a positive diagonal scaling of the
//! ambient coordinates followed by the orthogonal projection back onto the
//! tangent space:
//!
//! ```text
//! P⁻¹ v = Proj_x(v ⊘ d),     d > 0 element-wise.
//! ```
//!
//! The projection is required: an element-wise scaling does not preserve
//! T_x ℳ in general (on the sphere, `x ⊥ v` does not imply `x ⊥ v ⊘ d`).
//!
//! # Validity
//!
//! Preconditioned CG needs P⁻¹ to be self-adjoint and positive definite on
//! T_x ℳ for the Riemannian metric g_x. For u, v ∈ T_x ℳ and a metric that is a
//! positive multiple of the ambient Euclidean inner product (embedded
//! submanifolds with the induced metric, conformal metrics such as the
//! Poincaré ball), `Proj_x` is g_x-orthogonal, hence
//!
//! ```text
//! g_x(Proj_x(D⁻¹u), v) ∝ ⟨D⁻¹u, v⟩ = ⟨u, D⁻¹v⟩ ∝ g_x(u, Proj_x(D⁻¹v)),
//! g_x(Proj_x(D⁻¹u), u) ∝ ⟨D⁻¹u, u⟩ > 0 for u ≠ 0.
//! ```
//!
//! For other metrics (e.g. the affine-invariant SPD metric) the operator is
//! not self-adjoint and the preconditioned recurrences lose their guarantees.
//!
//! # Cost
//!
//! - **O(n) storage**: the diagonal and one scratch tangent vector.
//! - **O(n) apply**: one element-wise division and one tangent projection.
//!
//! # Diagonal source
//!
//! 1. **Fixed**: provided at construction, copied into every workspace.
//! 2. **Dynamic**: recomputed by a user callback at the initial point and
//!    after each accepted step, written into the pre-allocated workspace.

use std::fmt::{self, Debug};

use super::Preconditioner;
use crate::linalg::ElementWise;
use crate::{manifold::Manifold, types::Scalar};

/// Callback computing the diagonal at a point:
/// `(manifold, point, diagonal_out, manifold_workspace)`.
type DiagonalFn<T, M> = dyn Fn(
		&M,
		&<M as Manifold<T>>::Point,
		&mut <M as Manifold<T>>::TangentVector,
		&mut <M as Manifold<T>>::Workspace,
	) + Send
	+ Sync;

/// Strategy for obtaining the preconditioner diagonal.
enum DiagonalSource<T: Scalar, M: Manifold<T>> {
	/// Fixed diagonal, set once at construction.
	Fixed(M::TangentVector),
	/// Recomputed at the initial point and after each accepted step.
	///
	/// The closure must write strictly positive values into its output.
	Dynamic(Box<DiagonalFn<T, M>>),
}

impl<T: Scalar, M: Manifold<T>> Debug for DiagonalSource<T, M> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Fixed(d) => f.debug_tuple("Fixed").field(d).finish(),
			Self::Dynamic(_) => f.write_str("Dynamic(<closure>)"),
		}
	}
}

/// Jacobi (diagonal) preconditioner: P⁻¹ v = Proj_x(v ⊘ d).
pub struct JacobiPreconditioner<T: Scalar, M: Manifold<T>> {
	source: DiagonalSource<T, M>,
	/// Entries of d below this value are raised to it, so that the scaling
	/// stays bounded. Default: `1e6 · ε`.
	floor: T,
}

impl<T: Scalar, M: Manifold<T>> Debug for JacobiPreconditioner<T, M> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("JacobiPreconditioner")
			.field("source", &self.source)
			.field("floor", &self.floor)
			.finish()
	}
}

impl<T: Scalar, M: Manifold<T>> JacobiPreconditioner<T, M> {
	/// Creates a Jacobi preconditioner with a fixed diagonal `d`, given in the
	/// ambient representation of tangent vectors.
	pub fn fixed(diagonal: M::TangentVector) -> Self {
		Self {
			source: DiagonalSource::Fixed(diagonal),
			floor: Self::default_floor(),
		}
	}

	/// Creates a Jacobi preconditioner whose diagonal is recomputed by
	/// `compute_diagonal(manifold, point, diagonal_out, manifold_ws)` at the
	/// initial point and after every accepted step.
	pub fn dynamic<F>(compute_diagonal: F) -> Self
	where
		F: Fn(&M, &M::Point, &mut M::TangentVector, &mut M::Workspace) + Send + Sync + 'static,
	{
		Self {
			source: DiagonalSource::Dynamic(Box::new(compute_diagonal)),
			floor: Self::default_floor(),
		}
	}

	/// Sets the lower bound applied to every diagonal entry.
	#[must_use]
	pub const fn with_floor(mut self, floor: T) -> Self {
		self.floor = floor;
		self
	}

	fn default_floor() -> T {
		T::EPSILON * <T as Scalar>::from_f64(1e6)
	}
}

/// Pre-allocated workspace for [`JacobiPreconditioner`].
#[derive(Debug)]
pub struct JacobiWorkspace<TV> {
	/// The diagonal scaling d (every entry ≥ floor > 0).
	diagonal: TV,
	/// Holds v ⊘ d before the projection onto the tangent space.
	scaled: TV,
}

impl<T: Scalar, M: Manifold<T>> Preconditioner<T, M> for JacobiPreconditioner<T, M>
where
	M::TangentVector: ElementWise<T>,
{
	type Workspace = JacobiWorkspace<M::TangentVector>;

	fn create_workspace(&self, manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let mut diagonal = manifold.allocate_tangent();
		match &self.source {
			DiagonalSource::Fixed(d) => manifold.copy_tangent(&mut diagonal, d),
			DiagonalSource::Dynamic(compute) => {
				let mut man_ws = manifold.create_workspace(proto_point);
				compute(manifold, proto_point, &mut diagonal, &mut man_ws);
			}
		}
		diagonal.ew_clamp_min(self.floor);
		JacobiWorkspace {
			diagonal,
			scaled: manifold.allocate_tangent(),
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
		manifold.copy_tangent(&mut ws.scaled, v);
		ws.scaled.ew_div_assign(&ws.diagonal);
		manifold.project_tangent(point, &ws.scaled, result, man_ws);
	}

	fn update(
		&mut self,
		manifold: &M,
		_old_point: &M::Point,
		new_point: &M::Point,
		_step: &M::TangentVector,
		_old_gradient: &M::TangentVector,
		_new_gradient: &M::TangentVector,
		ws: &mut Self::Workspace,
		man_ws: &mut M::Workspace,
	) {
		if let DiagonalSource::Dynamic(compute) = &self.source {
			compute(manifold, new_point, &mut ws.diagonal, man_ws);
			ws.diagonal.ew_clamp_min(self.floor);
		}
	}
}

#[cfg(all(test, feature = "faer-backend"))]
mod tests {
	use super::*;
	use crate::linalg::{FaerBackend, VectorOps, VectorView};
	use crate::manifold::Sphere;

	type Vec64 = <FaerBackend as crate::linalg::LinAlgBackend<f64>>::Vector;

	fn sphere_setup() -> (Sphere<f64, FaerBackend>, Vec64, Vec64) {
		let sphere = Sphere::<f64, FaerBackend>::new(4);
		let x = Vec64::from_slice(&[0.5, 0.5, 0.5, 0.5]);
		// v ⊥ x
		let v = Vec64::from_slice(&[1.0, -1.0, 2.0, -2.0]);
		(sphere, x, v)
	}

	#[test]
	fn apply_stays_in_tangent_space() {
		let (sphere, x, v) = sphere_setup();
		let pre = JacobiPreconditioner::fixed(Vec64::from_slice(&[1.0, 2.0, 4.0, 8.0]));
		let mut ws = Preconditioner::<f64, _>::create_workspace(&pre, &sphere, &x);
		let mut man_ws = sphere.create_workspace(&x);
		let mut z = sphere.allocate_tangent();
		pre.apply(&sphere, &x, &v, &mut z, &mut ws, &mut man_ws);
		assert!(
			x.dot(&z).abs() < 1e-14,
			"P⁻¹v must be tangent, ⟨x, z⟩ = {}",
			x.dot(&z)
		);
	}

	#[test]
	fn apply_is_self_adjoint_and_positive() {
		let (sphere, x, u) = sphere_setup();
		let w = Vec64::from_slice(&[3.0, 1.0, -1.0, -3.0]);
		let pre = JacobiPreconditioner::fixed(Vec64::from_slice(&[1.0, 2.0, 4.0, 8.0]));
		let mut ws = Preconditioner::<f64, _>::create_workspace(&pre, &sphere, &x);
		let mut man_ws = sphere.create_workspace(&x);
		let (mut pu, mut pw) = (sphere.allocate_tangent(), sphere.allocate_tangent());
		pre.apply(&sphere, &x, &u, &mut pu, &mut ws, &mut man_ws);
		pre.apply(&sphere, &x, &w, &mut pw, &mut ws, &mut man_ws);
		assert!((pu.dot(&w) - u.dot(&pw)).abs() < 1e-13);
		assert!(pu.dot(&u) > 0.0);
	}

	#[test]
	fn fixed_diagonal_survives_repeated_workspaces() {
		let (sphere, x, v) = sphere_setup();
		let pre = JacobiPreconditioner::fixed(Vec64::from_slice(&[2.0, 2.0, 2.0, 2.0]));
		for _ in 0..2 {
			let mut ws = Preconditioner::<f64, _>::create_workspace(&pre, &sphere, &x);
			let mut man_ws = sphere.create_workspace(&x);
			let mut z = sphere.allocate_tangent();
			pre.apply(&sphere, &x, &v, &mut z, &mut ws, &mut man_ws);
			for i in 0..4 {
				assert!((z.get(i) - 0.5 * v.get(i)).abs() < 1e-15);
			}
		}
	}
}
