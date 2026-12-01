//! Optimization problems on the PSD cone S⁺(n).
//!
//! Points are `svec`-packed symmetric matrices (see
//! [`crate::manifold::psd_cone`]); `svec` is an isometry, so every formula
//! below is written for matrices and applied to their packed coordinates.
//!
//! Both problems handle the unit-diagonal constraint `diag(X) = 1`, which
//! the cone itself does not enforce, through the quadratic penalty
//!
//! ```text
//! π(X) = (μ/2) ‖diag(X) − 1‖²,   ∇π(X) = μ Diag(diag(X) − 1),   ∇²π[V] = μ Diag(diag(V)).
//! ```
//!
//! # Problems
//!
//! - [`NearestCorrelation`]: penalised nearest correlation matrix.
//! - [`MaxCutSDP`]: penalised semidefinite relaxation of Max-Cut.

use crate::{
	linalg::{LinAlgBackend, MatrixOps, MatrixView, VectorOps, VectorView},
	manifold::{
		Manifold,
		psd_cone::{svec, svec_diagonal_index},
	},
	problem::Problem,
	types::Scalar,
};

/// Adds μ (xᵢᵢ − 1) to the diagonal coordinates of `grad`.
fn add_diagonal_penalty_gradient<T: Scalar, V: VectorOps<T>>(
	n: usize,
	mu: T,
	point: &V,
	grad: &mut V,
) {
	for i in 0..n {
		let d = svec_diagonal_index(n, i);
		*grad.get_mut(d) += mu * (point.get(d) - T::one());
	}
}

/// (μ/2) Σᵢ (xᵢᵢ − 1)².
fn diagonal_penalty<T: Scalar, V: VectorView<T>>(n: usize, mu: T, point: &V) -> T {
	let mut sum = T::zero();
	for i in 0..n {
		let r = point.get(svec_diagonal_index(n, i)) - T::one();
		sum += r * r;
	}
	<T as Scalar>::from_f64(0.5) * mu * sum
}

/// Adds μ vᵢᵢ to the diagonal coordinates of `result`.
fn add_diagonal_penalty_hessian<T: Scalar, V: VectorOps<T>>(
	n: usize,
	mu: T,
	vector: &V,
	result: &mut V,
) {
	for i in 0..n {
		let d = svec_diagonal_index(n, i);
		*result.get_mut(d) += mu * vector.get(d);
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Nearest correlation matrix
// ════════════════════════════════════════════════════════════════════════════

/// Penalised nearest correlation matrix (Higham, 2002):
///
/// ```text
/// min_{X ⪰ 0}  ½ ‖X − C‖²_F + (μ/2) ‖diag(X) − 1‖².
/// ```
///
/// As μ → ∞ the minimiser tends to the nearest correlation matrix to C;
/// with μ = 0 the problem is the projection of C onto the PSD cone.
#[derive(Debug, Clone)]
pub struct NearestCorrelation<T: Scalar, B: LinAlgBackend<T>> {
	n: usize,
	/// svec(C).
	target: B::Vector,
	/// Penalty weight μ ≥ 0 of the unit-diagonal constraint.
	pub mu: T,
}

impl<T: Scalar, B: LinAlgBackend<T>> NearestCorrelation<T, B> {
	/// Creates the problem for the symmetric target matrix `target`.
	///
	/// # Panics
	///
	/// Panics if `target` is not square or `mu < 0`.
	pub fn new(target: &B::Matrix, mu: T) -> Self {
		let n = target.nrows();
		assert_eq!(
			target.ncols(),
			n,
			"NearestCorrelation: target must be square"
		);
		assert!(
			mu >= T::zero(),
			"NearestCorrelation: μ must be non-negative"
		);
		let mut packed = B::Vector::zeros(n * (n + 1) / 2);
		svec::<T, B>(target, &mut packed);
		Self {
			n,
			target: packed,
			mu,
		}
	}
}

/// Workspace for [`NearestCorrelation`].
#[derive(Debug)]
pub struct NearestCorrelationWorkspace<V> {
	egrad: V,
	ehvp: V,
}

impl<T, B, M> Problem<T, M> for NearestCorrelation<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Vector, TangentVector = B::Vector>,
{
	type Workspace = NearestCorrelationWorkspace<B::Vector>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let len = VectorView::len(proto_point);
		NearestCorrelationWorkspace {
			egrad: B::Vector::zeros(len),
			ehvp: B::Vector::zeros(len),
		}
	}

	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		ws.egrad.copy_from(point);
		ws.egrad.sub_assign(&self.target);
		<T as Scalar>::from_f64(0.5) * ws.egrad.norm_squared()
			+ diagonal_penalty(self.n, self.mu, point)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		// ∇f(X) = (X − C) + μ Diag(diag(X) − 1)
		ws.egrad.copy_from(point);
		ws.egrad.sub_assign(&self.target);
		add_diagonal_penalty_gradient(self.n, self.mu, point, &mut ws.egrad);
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
		ws.egrad.copy_from(point);
		ws.egrad.sub_assign(&self.target);
		let cost = <T as Scalar>::from_f64(0.5) * ws.egrad.norm_squared()
			+ diagonal_penalty(self.n, self.mu, point);
		add_diagonal_penalty_gradient(self.n, self.mu, point, &mut ws.egrad);
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, gradient, manifold_ws);
		cost
	}

	fn riemannian_hessian_vector_product(
		&self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		// ∇²f(X)[V] = V + μ Diag(diag(V)); the gradient enters the curvature
		// correction of curved manifolds.
		ws.ehvp.copy_from(vector);
		add_diagonal_penalty_hessian(self.n, self.mu, vector, &mut ws.ehvp);
		ws.egrad.copy_from(point);
		ws.egrad.sub_assign(&self.target);
		add_diagonal_penalty_gradient(self.n, self.mu, point, &mut ws.egrad);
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

// ════════════════════════════════════════════════════════════════════════════
//  Max-Cut SDP relaxation
// ════════════════════════════════════════════════════════════════════════════

/// Penalised semidefinite relaxation of Max-Cut (Goemans & Williamson, 1995):
///
/// ```text
/// min_{X ⪰ 0}  −¼ ⟨L, X⟩_F + (μ/2) ‖diag(X) − 1‖²,
/// ```
///
/// with L the graph Laplacian. The penalty is what makes the problem
/// bounded below: without it, X = tI drives the cost to −∞, which is why
/// μ must be positive.
#[derive(Debug, Clone)]
pub struct MaxCutSDP<T: Scalar, B: LinAlgBackend<T>> {
	n: usize,
	/// svec(L).
	laplacian: B::Vector,
	/// Penalty weight μ > 0 of the unit-diagonal constraint.
	pub mu: T,
}

impl<T: Scalar, B: LinAlgBackend<T>> MaxCutSDP<T, B> {
	/// Creates the problem from the graph Laplacian `laplacian`.
	///
	/// # Panics
	///
	/// Panics if `laplacian` is not square or `mu ≤ 0`.
	pub fn new(laplacian: &B::Matrix, mu: T) -> Self {
		let n = laplacian.nrows();
		assert_eq!(laplacian.ncols(), n, "MaxCutSDP: Laplacian must be square");
		assert!(
			mu > T::zero(),
			"MaxCutSDP: μ must be positive (the relaxation is unbounded otherwise)"
		);
		let mut packed = B::Vector::zeros(n * (n + 1) / 2);
		svec::<T, B>(laplacian, &mut packed);
		Self {
			n,
			laplacian: packed,
			mu,
		}
	}

	/// Creates the problem from a symmetric weighted adjacency matrix W,
	/// using the Laplacian L = Diag(W·1) − W.
	pub fn from_adjacency(w: &B::Matrix, mu: T) -> Self {
		let n = w.nrows();
		let ones = B::Vector::from_fn(n, |_| T::one());
		let mut laplacian = B::Matrix::from_diagonal(&w.mat_vec(&ones));
		laplacian.sub_assign(w);
		Self::new(&laplacian, mu)
	}
}

/// Workspace for [`MaxCutSDP`].
#[derive(Debug)]
pub struct MaxCutSDPWorkspace<V> {
	egrad: V,
	ehvp: V,
}

impl<T, B, M> Problem<T, M> for MaxCutSDP<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Vector, TangentVector = B::Vector>,
{
	type Workspace = MaxCutSDPWorkspace<B::Vector>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let len = VectorView::len(proto_point);
		MaxCutSDPWorkspace {
			egrad: B::Vector::zeros(len),
			ehvp: B::Vector::zeros(len),
		}
	}

	fn cost(
		&self,
		point: &M::Point,
		_ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		-<T as Scalar>::from_f64(0.25) * self.laplacian.dot(point)
			+ diagonal_penalty(self.n, self.mu, point)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		// ∇f(X) = −¼ L + μ Diag(diag(X) − 1)
		self.euclidean_gradient(point, &mut ws.egrad);
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, result, manifold_ws);
	}

	fn riemannian_hessian_vector_product(
		&self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		// ∇²f(X)[V] = μ Diag(diag(V))
		ws.ehvp.fill(T::zero());
		add_diagonal_penalty_hessian(self.n, self.mu, vector, &mut ws.ehvp);
		self.euclidean_gradient(point, &mut ws.egrad);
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

impl<T: Scalar, B: LinAlgBackend<T>> MaxCutSDP<T, B> {
	fn euclidean_gradient(&self, point: &B::Vector, egrad: &mut B::Vector) {
		egrad.copy_from(&self.laplacian);
		egrad.scale_mut(-<T as Scalar>::from_f64(0.25));
		add_diagonal_penalty_gradient(self.n, self.mu, point, egrad);
	}
}
