//! Hessian-vector products by finite differences of the Riemannian gradient.
//!
//! For problems whose Hessian has no convenient closed form,
//!
//! ```text
//! Hess f(x)[v] ≈ (T_{x₊→x} grad f(x₊) − T_{x₋→x} grad f(x₋)) / 2h,   x± = R_x(±h v),
//! ```
//!
//! with h = ε^{1/3}/‖v‖_x, which balances the O(h²) truncation error
//! against the O(ε/h) rounding error: about ε^{2/3} relative. The quotient
//! tends to the Riemannian Hessian ∇_v grad f only if the transport T
//! differentiates like the Levi-Civita connection: the parallel transport,
//! or on a Riemannian submanifold of a Euclidean space the orthogonal
//! projection. Other vector transports, such as the identity on the
//! symmetric positive definite matrices, give the Euclidean derivative of
//! the gradient field instead; [`FiniteDifferenceHessian::apply_with`]
//! takes the transport to use. Riemannian trust regions keep their
//! global convergence with such approximations (Boumal, *Riemannian trust
//! regions with finite-difference Hessian approximations are globally
//! convergent*, GSI 2015). Each product costs two gradients, two
//! retractions and two transports.

use crate::{manifold::Manifold, types::Scalar};

/// Buffers of a finite-difference Hessian-vector product on `M`.
#[derive(Debug)]
pub struct FiniteDifferenceHessian<T: Scalar, M: Manifold<T>> {
	shifted: M::Point,
	step: M::TangentVector,
	gradient: M::TangentVector,
	transported: M::TangentVector,
}

impl<T: Scalar, M: Manifold<T>> FiniteDifferenceHessian<T, M> {
	/// Allocates the buffers for points of `manifold`.
	pub fn new(manifold: &M) -> Self {
		Self {
			shifted: manifold.allocate_point(),
			step: manifold.allocate_tangent(),
			gradient: manifold.allocate_tangent(),
			transported: manifold.allocate_tangent(),
		}
	}

	/// `result ← Hess f(point)[vector]` by central differences, where
	/// `gradient(y, g, man_ws)` writes grad f(y) into `g`, transporting with
	/// the manifold's vector transport.
	pub fn apply(
		&mut self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		man_ws: &mut M::Workspace,
		gradient: impl FnMut(&M::Point, &mut M::TangentVector, &mut M::Workspace),
	) {
		self.apply_with(
			manifold,
			point,
			vector,
			result,
			man_ws,
			|from, to, v, out, ws| manifold.vector_transport(from, to, v, out, ws),
			gradient,
		);
	}

	/// As [`apply`](Self::apply), with `transport(from, to, v, out,
	/// man_ws)` in place of the manifold's vector transport.
	#[expect(
		clippy::too_many_arguments,
		reason = "buffers are passed in, so that the hot path does not allocate"
	)]
	pub fn apply_with(
		&mut self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		man_ws: &mut M::Workspace,
		mut transport: impl FnMut(
			&M::Point,
			&M::Point,
			&M::TangentVector,
			&mut M::TangentVector,
			&mut M::Workspace,
		),
		mut gradient: impl FnMut(&M::Point, &mut M::TangentVector, &mut M::Workspace),
	) {
		let norm = manifold.norm(point, vector, man_ws);
		manifold.copy_tangent(result, vector);
		if norm == T::zero() {
			// Hess f(x)[0] = 0.
			return;
		}
		let h = T::FD_CENTRAL_STEP / norm;

		manifold.copy_tangent(&mut self.step, vector);
		manifold.scale_tangent(h, &mut self.step);
		manifold.retract(point, &self.step, &mut self.shifted, man_ws);
		gradient(&self.shifted, &mut self.gradient, man_ws);
		transport(&self.shifted, point, &self.gradient, result, man_ws);

		manifold.scale_tangent(-T::one(), &mut self.step);
		manifold.retract(point, &self.step, &mut self.shifted, man_ws);
		gradient(&self.shifted, &mut self.gradient, man_ws);
		transport(
			&self.shifted,
			point,
			&self.gradient,
			&mut self.transported,
			man_ws,
		);

		manifold.axpy_tangent(-T::one(), &self.transported, result);
		manifold.scale_tangent((h + h).recip(), result);
	}
}

/// Workspace of a problem whose Hessian is computed by finite differences.
///
/// The problem's own buffers and those of the differences are kept apart,
/// so that the gradient can be evaluated while the differences are taken.
#[derive(Debug)]
pub struct FiniteDifferenceWorkspace<W, T: Scalar, M: Manifold<T>> {
	/// The buffers of the cost and gradient.
	pub problem: W,
	/// The buffers of the finite differences.
	pub hessian: FiniteDifferenceHessian<T, M>,
}
