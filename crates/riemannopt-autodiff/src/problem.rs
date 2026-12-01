//! `Problem<T, M>` adapters for autodiff-defined cost functions.
//!
//! Two concrete types bridge the gap between a user-provided closure
//! (operating on [`AdSession`] variables) and the solver-facing
//! [`Problem`] trait:
//!
//! * [`AutoDiffProblem`] — for manifolds whose `Point` is `B::Vector`
//!   (Euclidean, Sphere, Hyperbolic, Oblique).
//! * [`AutoDiffMatProblem`] — for manifolds whose `Point` is `B::Matrix`
//!   (Stiefel, Grassmann, SPD, PSD, FixedRank).
//!
//! Both compute Euclidean gradients via reverse-mode AD and then project
//! them to the Riemannian tangent space through the manifold.

use std::fmt::{self, Debug};
use std::marker::PhantomData;

use riemannopt_core::linalg::{LinAlgBackend, MatrixOps, MatrixView, VectorOps, VectorView};
use riemannopt_core::manifold::Manifold;
use riemannopt_core::problem::Problem;
use riemannopt_core::types::Scalar;

use crate::session::AdSession;
use crate::var::{MVar, SVar, VVar};

// ═══════════════════════════════════════════════════════════════════════
//  Vector-point variant
// ═══════════════════════════════════════════════════════════════════════

/// Autodiff problem for manifolds where `Point = B::Vector`.
///
/// The closure `F` receives the session and a `VVar` handle representing
/// the current point, and must return an `SVar` representing the scalar
/// cost.
///
/// # Example
///
/// ```
/// use riemannopt_autodiff::AutoDiffProblem;
/// use riemannopt_core::linalg::{DefaultBackend, Mat, MatrixOps};
///
/// // f(x) = xᵀAx; constants are recorded at every evaluation.
/// let a = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });
/// let problem = AutoDiffProblem::<f64, DefaultBackend, _>::new(move |s, x| {
///     let a = s.constant_matrix(&a);
///     let ax = s.mat_vec(a, x);
///     s.dot(x, ax)
/// });
/// ```
pub struct AutoDiffProblem<T, B, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	F: Fn(&mut AdSession<T, B>, VVar) -> SVar,
{
	f: F,
	_phantom: PhantomData<(T, B)>,
}

impl<T, B, F> Debug for AutoDiffProblem<T, B, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	F: Fn(&mut AdSession<T, B>, VVar) -> SVar,
{
	fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
		fmt.debug_struct("AutoDiffProblem").finish()
	}
}

impl<T, B, F> AutoDiffProblem<T, B, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	F: Fn(&mut AdSession<T, B>, VVar) -> SVar,
{
	/// Creates a new autodiff problem from a closure.
	pub const fn new(f: F) -> Self {
		Self {
			f,
			_phantom: PhantomData,
		}
	}
}

/// Workspace for [`AutoDiffProblem`].
pub struct AutoDiffWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	session: AdSession<T, B>,
	/// Euclidean gradient buffer.
	egrad: B::Vector,
	/// Euclidean Hessian-vector product buffer.
	ehvp: B::Vector,
	/// x ± h·v for the finite-difference Hessian.
	shifted: B::Vector,
}

impl<T, B, M, F> Problem<T, M> for AutoDiffProblem<T, B, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Vector, TangentVector = B::Vector>,
	F: Fn(&mut AdSession<T, B>, VVar) -> SVar + Send + Sync,
{
	type Workspace = AutoDiffWorkspace<T, B>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let n = proto_point.len();
		AutoDiffWorkspace {
			session: AdSession::new(),
			egrad: B::Vector::zeros(n),
			ehvp: B::Vector::zeros(n),
			shifted: B::Vector::zeros(n),
		}
	}

	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		ws.session.reset();
		let x = ws.session.input_vector(point);
		let loss = (self.f)(&mut ws.session, x);
		ws.session.scalar_value(loss)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		ws.session.reset();
		let x = ws.session.input_vector(point);
		let loss = (self.f)(&mut ws.session, x);
		ws.session.backward(loss);
		ws.egrad.copy_from(ws.session.gradient_vector(x));
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, result, manifold_ws);
	}

	fn cost_and_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		gradient: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) -> T {
		ws.session.reset();
		let x = ws.session.input_vector(point);
		let loss = (self.f)(&mut ws.session, x);
		let cost = ws.session.scalar_value(loss);
		ws.session.backward(loss);
		ws.egrad.copy_from(ws.session.gradient_vector(x));
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, gradient, manifold_ws);
		cost
	}

	/// Hess f(x)\[v\] from the Euclidean Hessian-vector product
	/// ∇²f(x)v ≈ (∇f(x + hv) − ∇f(x − hv)) / 2h, the AD gradient being
	/// exact; the error is O(h²) + O(ε/h), about ε^{2/3} relative.
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		// h = ε^{1/3}/max(1, ‖v‖) balances the O(h²) truncation error of
		// central differences against the O(ε/h) rounding error.
		let h = T::FD_CENTRAL_STEP / T::one().max(vector.norm());

		// 1) Euclidean gradient at x (for curvature correction).
		ws.session.reset();
		let x0 = ws.session.input_vector(point);
		let l0 = (self.f)(&mut ws.session, x0);
		ws.session.backward(l0);
		ws.egrad.copy_from(ws.session.gradient_vector(x0));

		// 2) Gradient at x + h·v
		ws.shifted.copy_from(point);
		ws.shifted.axpy(h, vector, T::one());
		ws.session.reset();
		let xp = ws.session.input_vector(&ws.shifted);
		let lp = (self.f)(&mut ws.session, xp);
		ws.session.backward(lp);
		ws.ehvp.copy_from(ws.session.gradient_vector(xp));

		// 3) Gradient at x - h·v
		ws.shifted.copy_from(point);
		ws.shifted.axpy(-h, vector, T::one());
		ws.session.reset();
		let xm = ws.session.input_vector(&ws.shifted);
		let lm = (self.f)(&mut ws.session, xm);
		ws.session.backward(lm);

		// ehvp = (grad_plus - grad_minus) / (2h)
		ws.ehvp.sub_assign(ws.session.gradient_vector(xm));
		let inv_2h = T::one() / (h + h);
		ws.ehvp.scale_mut(inv_2h);

		// 4) Riemannian correction.
		manifold.euclidean_to_riemannian_hessian(
			point,
			&ws.egrad,
			&ws.ehvp,
			vector,
			result,
			manifold_ws,
		);
	}
}

// ═══════════════════════════════════════════════════════════════════════
//  Matrix-point variant
// ═══════════════════════════════════════════════════════════════════════

/// Autodiff problem for manifolds where `Point = B::Matrix`.
pub struct AutoDiffMatProblem<T, B, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	F: Fn(&mut AdSession<T, B>, MVar) -> SVar,
{
	f: F,
	_phantom: PhantomData<(T, B)>,
}

impl<T, B, F> Debug for AutoDiffMatProblem<T, B, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	F: Fn(&mut AdSession<T, B>, MVar) -> SVar,
{
	fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
		fmt.debug_struct("AutoDiffMatProblem").finish()
	}
}

impl<T, B, F> AutoDiffMatProblem<T, B, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	F: Fn(&mut AdSession<T, B>, MVar) -> SVar,
{
	/// Creates the problem from a closure recording the cost of a matrix
	/// point.
	pub const fn new(f: F) -> Self {
		Self {
			f,
			_phantom: PhantomData,
		}
	}
}

/// Workspace for [`AutoDiffMatProblem`].
pub struct AutoDiffMatWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	session: AdSession<T, B>,
	egrad: B::Matrix,
	ehvp: B::Matrix,
	/// X ± h·V for the finite-difference Hessian.
	shifted: B::Matrix,
}

impl<T, B, M, F> Problem<T, M> for AutoDiffMatProblem<T, B, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Matrix, TangentVector = B::Matrix>,
	F: Fn(&mut AdSession<T, B>, MVar) -> SVar + Send + Sync,
{
	type Workspace = AutoDiffMatWorkspace<T, B>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let (r, c) = (proto_point.nrows(), proto_point.ncols());
		AutoDiffMatWorkspace {
			session: AdSession::new(),
			egrad: B::Matrix::zeros(r, c),
			ehvp: B::Matrix::zeros(r, c),
			shifted: B::Matrix::zeros(r, c),
		}
	}

	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		ws.session.reset();
		let x = ws.session.input_matrix(point);
		let loss = (self.f)(&mut ws.session, x);
		ws.session.scalar_value(loss)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		ws.session.reset();
		let x = ws.session.input_matrix(point);
		let loss = (self.f)(&mut ws.session, x);
		ws.session.backward(loss);
		ws.egrad.copy_from(ws.session.gradient_matrix(x));
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, result, manifold_ws);
	}

	fn cost_and_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		gradient: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) -> T {
		ws.session.reset();
		let x = ws.session.input_matrix(point);
		let loss = (self.f)(&mut ws.session, x);
		let cost = ws.session.scalar_value(loss);
		ws.session.backward(loss);
		ws.egrad.copy_from(ws.session.gradient_matrix(x));
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, gradient, manifold_ws);
		cost
	}

	/// Hess f(x)\[v\] from the Euclidean Hessian-vector product
	/// ∇²f(x)v ≈ (∇f(x + hv) − ∇f(x − hv)) / 2h, the AD gradient being
	/// exact; the error is O(h²) + O(ε/h), about ε^{2/3} relative.
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		// h = ε^{1/3}/max(1, ‖V‖_F), as for the vector variant.
		let h = T::FD_CENTRAL_STEP / T::one().max(vector.norm());

		// Euclidean gradient at x
		ws.session.reset();
		let x0 = ws.session.input_matrix(point);
		let l0 = (self.f)(&mut ws.session, x0);
		ws.session.backward(l0);
		ws.egrad.copy_from(ws.session.gradient_matrix(x0));

		// Gradient at x + h·v
		ws.shifted.copy_from(point);
		ws.shifted.mat_axpy(h, vector, T::one());
		ws.session.reset();
		let xp = ws.session.input_matrix(&ws.shifted);
		let lp = (self.f)(&mut ws.session, xp);
		ws.session.backward(lp);
		ws.ehvp.copy_from(ws.session.gradient_matrix(xp));

		// Gradient at x - h·v
		ws.shifted.copy_from(point);
		ws.shifted.mat_axpy(-h, vector, T::one());
		ws.session.reset();
		let xm = ws.session.input_matrix(&ws.shifted);
		let lm = (self.f)(&mut ws.session, xm);
		ws.session.backward(lm);

		// ehvp = (grad_plus - grad_minus) / (2h)
		ws.ehvp.sub_assign(ws.session.gradient_matrix(xm));
		let inv_2h = T::one() / (h + h);
		ws.ehvp.scale_mut(inv_2h);

		manifold.euclidean_to_riemannian_hessian(
			point,
			&ws.egrad,
			&ws.ehvp,
			vector,
			result,
			manifold_ws,
		);
	}
}
