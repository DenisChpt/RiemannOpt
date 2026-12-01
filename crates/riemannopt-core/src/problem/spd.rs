//! Optimization problems on the SPD manifold S⁺⁺(n).
//!
//! - [`FrechetMean`]: Karcher mean for the affine-invariant distance.
//! - [`MetricLearning`]: Mahalanobis metric learning from pairs.
//! - [`GaussianMixtureCovariance`]: covariance update of one Gaussian
//!   mixture component.

use std::marker::PhantomData;

use super::finite_difference::{FiniteDifferenceHessian, FiniteDifferenceWorkspace};
use crate::{
	linalg::{
		DecompositionOps, LinAlgBackend, MatrixOps, MatrixView, RealScalar, VectorOps, VectorView,
	},
	manifold::{
		Manifold,
		spd::{SPD, SPDWorkspace},
	},
	problem::Problem,
	types::Scalar,
};

// ════════════════════════════════════════════════════════════════════════════
//  Fréchet Mean
// ════════════════════════════════════════════════════════════════════════════

/// Weighted Fréchet (Karcher) mean of SPD matrices for the affine-invariant
/// distance:
///
/// ```text
/// f(P) = ½ Σᵢ wᵢ d²(P, Pᵢ),   d(P, Q) = ‖log(P^{-½} Q P^{-½})‖_F,
/// grad f(P) = −Σᵢ wᵢ Log_P(Pᵢ).
/// ```
///
/// The cost is geodesically convex and has a unique minimiser, the matrix
/// geometric mean (Bhatia, *Positive Definite Matrices*, 2007, ch. 6).
#[derive(Debug, Clone)]
pub struct FrechetMean<T: Scalar, B: LinAlgBackend<T>> {
	/// The matrices Pᵢ.
	pub matrices: Vec<B::Matrix>,
	/// Their non-negative weights wᵢ.
	pub weights: Vec<T>,
}

impl<T: Scalar, B: LinAlgBackend<T>> FrechetMean<T, B> {
	/// Equal weights 1/k.
	pub fn uniform(matrices: Vec<B::Matrix>) -> Self {
		let k = matrices.len();
		let w = T::one() / <T as RealScalar>::from_usize(k);
		Self {
			matrices,
			weights: vec![w; k],
		}
	}

	/// Arbitrary non-negative weights.
	///
	/// # Panics
	///
	/// Panics if the lengths differ.
	pub fn weighted(matrices: Vec<B::Matrix>, weights: Vec<T>) -> Self {
		assert_eq!(
			matrices.len(),
			weights.len(),
			"FrechetMean: one weight per matrix"
		);
		Self { matrices, weights }
	}
}

/// Workspace for [`FrechetMean`].
pub struct FrechetMeanWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	log: B::Matrix,
	_phantom: PhantomData<T>,
}

impl<T, B> Problem<T, SPD<T, B>> for FrechetMean<T, B>
where
	T: Scalar + num_traits::Float,
	B: LinAlgBackend<T>,
{
	type Workspace = FiniteDifferenceWorkspace<FrechetMeanWorkspace<T, B>, T, SPD<T, B>>;

	fn create_workspace(&self, manifold: &SPD<T, B>, proto_point: &B::Matrix) -> Self::Workspace {
		let n = MatrixView::nrows(proto_point);
		FiniteDifferenceWorkspace {
			problem: FrechetMeanWorkspace {
				log: B::Matrix::zeros(n, n),
				_phantom: PhantomData,
			},
			hessian: FiniteDifferenceHessian::new(manifold),
		}
	}

	fn cost(
		&self,
		point: &B::Matrix,
		_ws: &mut Self::Workspace,
		manifold_ws: &mut SPDWorkspace<T, B>,
	) -> T {
		let manifold = SPD::<T, B>::new(MatrixView::nrows(point));
		manifold.load_frame(point, manifold_ws);
		let half = <T as Scalar>::from_f64(0.5);
		self.matrices
			.iter()
			.zip(&self.weights)
			.fold(T::zero(), |acc, (pi, &wi)| {
				acc + half * wi * manifold.squared_distance_in_frame(pi, manifold_ws)
			})
	}

	fn riemannian_gradient(
		&self,
		manifold: &SPD<T, B>,
		point: &B::Matrix,
		result: &mut B::Matrix,
		ws: &mut Self::Workspace,
		manifold_ws: &mut SPDWorkspace<T, B>,
	) {
		self.gradient_into(manifold, point, result, &mut ws.problem.log, manifold_ws);
	}

	/// By central differences of the gradient, transported in parallel (the
	/// identity vector transport of SPD would give the Euclidean derivative
	/// of the gradient field): the closed form needs the Fréchet derivative
	/// of the matrix logarithm.
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &SPD<T, B>,
		point: &B::Matrix,
		vector: &B::Matrix,
		result: &mut B::Matrix,
		ws: &mut Self::Workspace,
		manifold_ws: &mut SPDWorkspace<T, B>,
	) {
		let FiniteDifferenceWorkspace { problem, hessian } = ws;
		hessian.apply_with(
			manifold,
			point,
			vector,
			result,
			manifold_ws,
			|from, to, v, out, mws| manifold.parallel_transport(from, to, v, out, mws),
			|x, g, mws| self.gradient_into(manifold, x, g, &mut problem.log, mws),
		);
	}
}

impl<T, B> FrechetMean<T, B>
where
	T: Scalar + num_traits::Float,
	B: LinAlgBackend<T>,
{
	/// grad f(P) = −Σᵢ wᵢ Log_P(Pᵢ), with `log` as scratch.
	fn gradient_into(
		&self,
		manifold: &SPD<T, B>,
		point: &B::Matrix,
		result: &mut B::Matrix,
		log: &mut B::Matrix,
		manifold_ws: &mut SPDWorkspace<T, B>,
	) {
		manifold.load_frame(point, manifold_ws);
		result.fill(T::zero());
		for (pi, &wi) in self.matrices.iter().zip(&self.weights) {
			manifold.log_in_frame(pi, log, manifold_ws);
			result.mat_axpy(-wi, log, T::one());
		}
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Metric Learning
// ════════════════════════════════════════════════════════════════════════════

/// Mahalanobis metric learning (Xing et al., NIPS 2002, with a logarithmic
/// barrier on the dissimilar pairs):
///
/// ```text
/// f(M) = Σ_{(i,j) similar} dᵢⱼᵀ M dᵢⱼ − α Σ_{(i,j) dissimilar} log(dᵢⱼᵀ M dᵢⱼ),   dᵢⱼ = xᵢ − xⱼ.
/// ```
#[derive(Debug, Clone)]
pub struct MetricLearning<T: Scalar, B: LinAlgBackend<T>> {
	similar_sum: B::Matrix,
	dissimilar_diffs: Vec<B::Vector>,
	/// Weight α > 0 of the barrier on the dissimilar pairs.
	pub alpha: T,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> MetricLearning<T, B> {
	/// Creates the problem for samples stored as the columns of `data`
	/// (n×m) and pairs of column indices.
	///
	/// # Panics
	///
	/// Panics if a pair refers to a column outside `data`.
	pub fn new(
		data: &B::Matrix,
		similar_pairs: &[(usize, usize)],
		dissimilar_pairs: &[(usize, usize)],
		alpha: T,
	) -> Self {
		let n = MatrixView::nrows(data);
		let m = MatrixView::ncols(data);
		assert!(
			similar_pairs
				.iter()
				.chain(dissimilar_pairs)
				.all(|&(i, j)| i < m && j < m),
			"MetricLearning: pair index out of range (samples are the {m} columns of data)"
		);
		let mut similar_sum = B::Matrix::zeros(n, n);
		for &(i, j) in similar_pairs {
			for r in 0..n {
				let dr = data.get(r, i) - data.get(r, j);
				for c in 0..n {
					let dc = data.get(c, i) - data.get(c, j);
					*similar_sum.get_mut(r, c) = similar_sum.get(r, c) + dr * dc;
				}
			}
		}
		let dissimilar_diffs: Vec<_> = dissimilar_pairs
			.iter()
			.map(|&(i, j)| B::Vector::from_fn(n, |r| data.get(r, i) - data.get(r, j)))
			.collect();
		Self {
			similar_sum,
			dissimilar_diffs,
			alpha,
			_phantom: PhantomData,
		}
	}
}

/// Workspace for [`MetricLearning`].
pub struct MetricLearningWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	egrad: B::Matrix,
	ehvp: B::Matrix,
	md: B::Vector,
	_phantom: PhantomData<T>,
}

impl<T, B, M> Problem<T, M> for MetricLearning<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Matrix, TangentVector = B::Matrix>,
{
	type Workspace = MetricLearningWorkspace<T, B>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let n = MatrixView::nrows(proto_point);
		MetricLearningWorkspace {
			egrad: B::Matrix::zeros(n, n),
			ehvp: B::Matrix::zeros(n, n),
			md: B::Vector::zeros(n),
			_phantom: PhantomData,
		}
	}

	/// **Zero allocation** — uses ws.md for M·d.
	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		let mut cost = point.frobenius_dot(&self.similar_sum);
		if self.alpha > T::zero() {
			for d in &self.dissimilar_diffs {
				point.mat_vec_into(d, &mut ws.md);
				let quad = d.dot(&ws.md);
				cost -= self.alpha * quad.max(T::EPSILON).ln();
			}
		}
		cost
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		self.euclidean_gradient(point, ws);
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, result, manifold_ws);
	}

	/// ∇²f(M)\[ξ\] = α Σ_dissimilar (dᵀξd)/(dᵀMd)² · ddᵀ.
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		ws.ehvp.fill(T::zero());
		for d in &self.dissimilar_diffs {
			point.mat_vec_into(d, &mut ws.md);
			let quad = d.dot(&ws.md).max(T::EPSILON);
			vector.mat_vec_into(d, &mut ws.md);
			ws.ehvp
				.ger(self.alpha * d.dot(&ws.md) / (quad * quad), d, d);
		}
		self.euclidean_gradient(point, ws);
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

impl<T: Scalar, B: LinAlgBackend<T>> MetricLearning<T, B> {
	/// ∇f(M) = S_similar − α Σ_dissimilar ddᵀ/(dᵀMd), into `ws.egrad`.
	fn euclidean_gradient(&self, point: &B::Matrix, ws: &mut MetricLearningWorkspace<T, B>) {
		ws.egrad.copy_from(&self.similar_sum);
		for d in &self.dissimilar_diffs {
			point.mat_vec_into(d, &mut ws.md);
			let quad = d.dot(&ws.md).max(T::EPSILON);
			ws.egrad.ger(-self.alpha / quad, d, d);
		}
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Gaussian Mixture Model Covariance
// ════════════════════════════════════════════════════════════════════════════

/// Covariance update of one Gaussian mixture component (M-step), as the
/// negative log-likelihood normalised by the effective sample count:
///
/// ```text
/// f(Σ) = ½ log det Σ + ½ tr(Σ⁻¹ S) / n_eff,   ∇f(Σ) = ½ Σ⁻¹ − ½ Σ⁻¹ S Σ⁻¹ / n_eff,
/// ```
///
/// with S the responsibility-weighted scatter matrix; the minimiser is
/// Σ = S / n_eff.
#[derive(Debug, Clone)]
pub struct GaussianMixtureCovariance<T: Scalar, B: LinAlgBackend<T>> {
	/// The responsibility-weighted scatter matrix S.
	pub scatter: B::Matrix,
	/// The effective sample count n_eff = Σⱼ γⱼ > 0.
	pub n_eff: T,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> GaussianMixtureCovariance<T, B> {
	/// Creates the problem for a scatter matrix S and n_eff > 0.
	pub fn new(scatter: B::Matrix, n_eff: T) -> Self {
		debug_assert!(n_eff > T::zero());
		Self {
			scatter,
			n_eff,
			_phantom: PhantomData,
		}
	}

	/// Creates the problem from samples (the columns of `data`), the
	/// component mean μ and the responsibilities γⱼ:
	/// S = Σⱼ γⱼ (xⱼ − μ)(xⱼ − μ)ᵀ and n_eff = Σⱼ γⱼ.
	pub fn from_data(data: &B::Matrix, mean: &B::Vector, responsibilities: &[T]) -> Self {
		let n = MatrixView::nrows(data);
		let m = MatrixView::ncols(data);
		debug_assert_eq!(responsibilities.len(), m);
		let mut scatter = B::Matrix::zeros(n, n);
		let mut n_eff = T::zero();
		for (j, &gamma) in responsibilities[..m].iter().enumerate() {
			n_eff += gamma;
			for r in 0..n {
				let dr = data.get(r, j) - mean.get(r);
				for c in 0..n {
					let dc = data.get(c, j) - mean.get(c);
					*scatter.get_mut(r, c) = scatter.get(r, c) + gamma * dr * dc;
				}
			}
		}
		Self::new(scatter, n_eff)
	}
}

/// Workspace for [`GaussianMixtureCovariance`].
pub struct GMMWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	sigma_inv: B::Matrix,
	ehvp: B::Matrix,
	axa: B::Matrix,
	egrad: B::Matrix,
	inv_scatter: B::Matrix,
	tmp: B::Matrix,
	/// Cholesky factor L of Σ.
	factor: B::Matrix,
	identity: B::Matrix,
	scratch: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
}

impl<T, B, M> Problem<T, M> for GaussianMixtureCovariance<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Matrix, TangentVector = B::Matrix>,
{
	type Workspace = GMMWorkspace<T, B>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let n = MatrixView::nrows(proto_point);
		GMMWorkspace {
			sigma_inv: B::Matrix::zeros(n, n),
			ehvp: B::Matrix::zeros(n, n),
			axa: B::Matrix::zeros(n, n),
			egrad: B::Matrix::zeros(n, n),
			inv_scatter: B::Matrix::zeros(n, n),
			tmp: B::Matrix::zeros(n, n),
			factor: B::Matrix::zeros(n, n),
			identity: B::Matrix::identity(n),
			scratch: B::Matrix::create_cholesky_scratch(n, n),
		}
	}

	/// **Zero allocation** — eigenvalues + inverse via workspace.
	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		let n = MatrixView::nrows(point);
		let half = <T as Scalar>::from_f64(0.5);

		// log det Σ = 2 Σᵢ ln Lᵢᵢ for Σ = L Lᵀ.
		let factored = point.cholesky(&mut ws.factor, &mut ws.scratch);
		debug_assert!(
			factored,
			"GaussianMixtureCovariance: Σ is not positive definite"
		);
		let mut log_det = T::zero();
		for i in 0..n {
			log_det += ws.factor.get(i, i).ln();
		}
		log_det = log_det + log_det;

		Self::invert(point, ws);
		let trace_inv_scatter = ws.sigma_inv.frobenius_dot(&self.scatter);

		half * log_det + half * trace_inv_scatter / self.n_eff
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		self.euclidean_gradient(point, ws);
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, result, manifold_ws);
	}

	/// With A = Σ⁻¹ and dA\[ξ\] = −AξA:
	/// ∇²f(Σ)\[ξ\] = −½ AξA + (AξA·SA + AS·AξA) / (2 n_eff).
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		let half = <T as Scalar>::from_f64(0.5);
		self.euclidean_gradient(point, ws);
		// axa = A ξ A, inv_scatter = A S (set by euclidean_gradient)
		ws.tmp.gemm(
			T::one(),
			ws.sigma_inv.as_view(),
			vector.as_view(),
			T::zero(),
		);
		ws.axa.gemm(
			T::one(),
			ws.tmp.as_view(),
			ws.sigma_inv.as_view(),
			T::zero(),
		);
		ws.ehvp.copy_from(&ws.axa);
		ws.ehvp.scale_mut(-half);
		let scale = half / self.n_eff;
		// AξA·SA = AξA·(AS)ᵀ and AS·AξA
		ws.ehvp
			.gemm_bt(scale, ws.axa.as_view(), ws.inv_scatter.as_view(), T::one());
		ws.ehvp
			.gemm(scale, ws.inv_scatter.as_view(), ws.axa.as_view(), T::one());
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

impl<T: Scalar, B: LinAlgBackend<T>> GaussianMixtureCovariance<T, B> {
	/// Σ⁻¹ into `ws.sigma_inv`, by Cholesky.
	fn invert(point: &B::Matrix, ws: &mut GMMWorkspace<T, B>) {
		let solved = point.cholesky_solve(&ws.identity, &mut ws.sigma_inv, &mut ws.scratch);
		debug_assert!(
			solved,
			"GaussianMixtureCovariance: Σ is not positive definite"
		);
	}

	/// ∇f(Σ) = ½ A − ½ A S A / n_eff with A = Σ⁻¹, into `ws.egrad`; leaves
	/// A in `ws.sigma_inv` and A S in `ws.inv_scatter`.
	fn euclidean_gradient(&self, point: &B::Matrix, ws: &mut GMMWorkspace<T, B>) {
		let half = <T as Scalar>::from_f64(0.5);
		Self::invert(point, ws);
		ws.inv_scatter.gemm(
			T::one(),
			ws.sigma_inv.as_view(),
			self.scatter.as_view(),
			T::zero(),
		);
		ws.egrad.copy_from(&ws.sigma_inv);
		ws.egrad.scale_mut(half);
		ws.egrad.gemm(
			-half / self.n_eff,
			ws.inv_scatter.as_view(),
			ws.sigma_inv.as_view(),
			T::one(),
		);
	}
}
