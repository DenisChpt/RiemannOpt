//! Optimization problems on the unit sphere S^{n-1}.
//!
//! # Problems
//!
//! - [`RayleighQuotient`]: extreme eigenpairs of a symmetric matrix.
//! - [`MaxCutSphere`]: spectral relaxation of Max-Cut.
//! - [`SphericalKMeans`]: centroid (mean direction) of one spherical k-means
//!   cluster.

use std::marker::PhantomData;

use crate::{
	linalg::{LinAlgBackend, MatrixOps, MatrixView, RealScalar, VectorOps, VectorView},
	manifold::Manifold,
	problem::Problem,
	types::Scalar,
};

// ════════════════════════════════════════════════════════════════════════════
//  Rayleigh Quotient
// ════════════════════════════════════════════════════════════════════════════

/// Rayleigh quotient f(x) = xᵀAx on the sphere, for a symmetric A.
///
/// grad f(x) = 2 P_x(Ax), and the minimum λ_min(A) is attained at the
/// corresponding unit eigenvectors.
#[derive(Debug, Clone)]
pub struct RayleighQuotient<T: Scalar, B: LinAlgBackend<T>> {
	/// The symmetric matrix A (only symmetric matrices give the stated
	/// gradient).
	pub a: B::Matrix,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> RayleighQuotient<T, B> {
	/// Creates the problem for a symmetric matrix `a`.
	pub fn new(a: B::Matrix) -> Self {
		debug_assert_eq!(a.nrows(), a.ncols(), "A must be square");
		Self {
			a,
			_phantom: PhantomData,
		}
	}
}

/// Workspace of [`RayleighQuotient`] and [`MaxCutSphere`].
pub struct RayleighWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	ax: B::Vector,
	axi: B::Vector,
	_phantom: PhantomData<T>,
}

impl<T, B, M> Problem<T, M> for RayleighQuotient<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Vector, TangentVector = B::Vector>,
{
	type Workspace = RayleighWorkspace<T, B>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let n = VectorView::len(proto_point);
		RayleighWorkspace {
			ax: B::Vector::zeros(n),
			axi: B::Vector::zeros(n),
			_phantom: PhantomData,
		}
	}

	/// **Zero allocation** — uses ws.ax for A·x.
	#[inline]
	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		self.a.mat_vec_into(point, &mut ws.ax);
		point.dot(&ws.ax)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		self.a.mat_vec_into(point, &mut ws.ax);
		ws.ax.scale_mut(<T as Scalar>::from_f64(2.0));
		manifold.euclidean_to_riemannian_gradient(point, &ws.ax, result, manifold_ws);
	}

	fn cost_and_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		gradient: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) -> T {
		self.a.mat_vec_into(point, &mut ws.ax);
		let cost = point.dot(&ws.ax);
		ws.ax.scale_mut(<T as Scalar>::from_f64(2.0));
		manifold.euclidean_to_riemannian_gradient(point, &ws.ax, gradient, manifold_ws);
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
		let two = <T as Scalar>::from_f64(2.0);
		self.a.mat_vec_into(point, &mut ws.ax);
		ws.ax.scale_mut(two);
		self.a.mat_vec_into(vector, &mut ws.axi);
		ws.axi.scale_mut(two);
		manifold.euclidean_to_riemannian_hessian(
			point,
			&ws.ax,
			&ws.axi,
			vector,
			result,
			manifold_ws,
		);
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Max-Cut (Burer-Monteiro, rank-1 relaxation)
// ════════════════════════════════════════════════════════════════════════════

/// Spectral relaxation of Max-Cut on a graph with Laplacian L.
///
/// The cut of a partition encoded by s ∈ {±1}ⁿ is ¼ sᵀLs. Relaxing s to the
/// sphere of radius √n and minimising the negated cut gives
///
/// ```text
/// min_{‖x‖ = 1}  f(x) = −(n/4) xᵀLx,
/// ```
///
/// whose minimisers are the eigenvectors of λ_max(L): −f* = n λ_max(L)/4 is
/// an upper bound on the maximum cut, and sign(x) a rounded partition.
#[derive(Debug, Clone)]
pub struct MaxCutSphere<T: Scalar, B: LinAlgBackend<T>> {
	inner: RayleighQuotient<T, B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> MaxCutSphere<T, B> {
	/// Creates the problem from the graph Laplacian.
	pub fn from_laplacian(laplacian: B::Matrix) -> Self {
		let n = laplacian.nrows();
		let mut a = laplacian;
		a.scale_mut(-<T as RealScalar>::from_usize(n) / <T as Scalar>::from_f64(4.0));
		Self {
			inner: RayleighQuotient::new(a),
		}
	}

	/// Creates the problem from a symmetric weighted adjacency matrix W,
	/// using the Laplacian L = Diag(W·1) − W.
	pub fn from_adjacency(w: &B::Matrix) -> Self {
		let n = w.nrows();
		debug_assert_eq!(n, w.ncols(), "Adjacency matrix must be square");
		let ones = B::Vector::from_fn(n, |_| T::one());
		let degree = w.mat_vec(&ones);
		let mut laplacian = B::Matrix::from_diagonal(&degree);
		laplacian.sub_assign(w);
		Self::from_laplacian(laplacian)
	}
}

impl<T, B, M> Problem<T, M> for MaxCutSphere<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Vector, TangentVector = B::Vector>,
{
	type Workspace = RayleighWorkspace<T, B>;

	fn create_workspace(&self, manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		<RayleighQuotient<T, B> as Problem<T, M>>::create_workspace(
			&self.inner,
			manifold,
			proto_point,
		)
	}

	#[inline]
	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) -> T {
		<RayleighQuotient<T, B> as Problem<T, M>>::cost(&self.inner, point, ws, manifold_ws)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		<RayleighQuotient<T, B> as Problem<T, M>>::riemannian_gradient(
			&self.inner,
			manifold,
			point,
			result,
			ws,
			manifold_ws,
		);
	}

	fn cost_and_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		gradient: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) -> T {
		<RayleighQuotient<T, B> as Problem<T, M>>::cost_and_gradient(
			&self.inner,
			manifold,
			point,
			gradient,
			ws,
			manifold_ws,
		)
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
		<RayleighQuotient<T, B> as Problem<T, M>>::riemannian_hessian_vector_product(
			&self.inner,
			manifold,
			point,
			vector,
			result,
			ws,
			manifold_ws,
		);
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Spherical K-Means
// ════════════════════════════════════════════════════════════════════════════

/// Workspace for [`SphericalKMeans`].
pub struct SphericalKMeansWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	egrad: B::Vector,
	/// The Euclidean Hessian of a linear cost: always zero.
	zero: B::Vector,
	_phantom: PhantomData<T>,
}

/// Centroid update of one spherical k-means cluster (mean direction).
///
/// For unit data points xᵢ, maximising the cosine similarity Σᵢ ⟨xᵢ, c⟩
/// over unit c gives f(c) = −⟨s, c⟩ with s = Σᵢ xᵢ, minimised by
/// c* = s/‖s‖ with f* = −‖s‖. Although linear in ℝⁿ, f has a non-zero
/// Riemannian Hessian: Hess f(c)\[ξ\] = ⟨s, c⟩ ξ.
#[derive(Debug, Clone)]
pub struct SphericalKMeans<T: Scalar, B: LinAlgBackend<T>> {
	data_sum: B::Vector,
	_phantom: PhantomData<T>,
}

impl<T: Scalar, B: LinAlgBackend<T>> SphericalKMeans<T, B> {
	/// Creates the problem from the cluster's points, stored as the rows of
	/// `data`.
	pub fn new(data: &B::Matrix) -> Self {
		let ones = B::Vector::from_fn(data.nrows(), |_| T::one());
		let mut data_sum = B::Vector::zeros(data.ncols());
		data.mat_t_vec_axpy(T::one(), &ones, T::zero(), &mut data_sum);
		Self {
			data_sum,
			_phantom: PhantomData,
		}
	}

	/// Creates the problem from the sum s of the cluster's points.
	pub const fn from_data_sum(data_sum: B::Vector) -> Self {
		Self {
			data_sum,
			_phantom: PhantomData,
		}
	}
}

impl<T, B, M> Problem<T, M> for SphericalKMeans<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Vector, TangentVector = B::Vector>,
{
	type Workspace = SphericalKMeansWorkspace<T, B>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let n = VectorView::len(proto_point);
		SphericalKMeansWorkspace {
			egrad: B::Vector::zeros(n),
			zero: B::Vector::zeros(n),
			_phantom: PhantomData,
		}
	}

	/// Pure dot product — no allocation needed.
	#[inline]
	fn cost(
		&self,
		point: &M::Point,
		_ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		-self.data_sum.dot(point)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		ws.egrad.copy_from(&self.data_sum);
		ws.egrad.scale_mut(-T::one());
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
		let cost = -self.data_sum.dot(point);
		ws.egrad.copy_from(&self.data_sum);
		ws.egrad.scale_mut(-T::one());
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
		ws.egrad.copy_from(&self.data_sum);
		ws.egrad.scale_mut(-T::one());
		manifold.euclidean_to_riemannian_hessian(
			point,
			&ws.egrad,
			&ws.zero,
			vector,
			result,
			manifold_ws,
		);
	}
}
