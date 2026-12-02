//! Optimization problems on product manifolds M₁ × M₂.
//!
//! # Problems
//!
//! - [`PoseEstimation`] — Wahba's problem with translation
//! - [`CoupledFactorization`] — Coupled matrix-tensor factorization

use std::marker::PhantomData;

use crate::{
	linalg::{LinAlgBackend, MatrixOps, MatrixView, RealScalar, VectorOps, VectorView},
	manifold::{Manifold, product::Product},
	problem::Problem,
	types::Scalar,
};

// ════════════════════════════════════════════════════════════════════════════
//  Pose Estimation
// ════════════════════════════════════════════════════════════════════════════

/// Rigid registration of point sets (Wahba's problem with a translation):
///
/// ```text
/// min_{(R, t) ∈ M₁ × ℝ³}  ½ Σⱼ wⱼ ‖R sⱼ + t − tⱼ‖²,
/// ```
///
/// for source points sⱼ, target points tⱼ and weights wⱼ ≥ 0, R ranging
/// over a manifold of 3×3 matrices (St(3, 3), the orthogonal group).
#[derive(Debug, Clone)]
pub struct PoseEstimation<T: Scalar, B: LinAlgBackend<T>> {
	/// Source points sⱼ, the columns of a 3×m matrix.
	pub sources: B::Matrix,
	/// Target points tⱼ, the columns of a 3×m matrix.
	pub targets: B::Matrix,
	/// Weights wⱼ ≥ 0.
	pub weights: B::Vector,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> PoseEstimation<T, B> {
	/// Creates the problem for 3×m point sets and m weights.
	pub fn new(sources: B::Matrix, targets: B::Matrix, weights: B::Vector) -> Self {
		debug_assert_eq!(MatrixView::nrows(&sources), 3);
		debug_assert_eq!(MatrixView::nrows(&targets), 3);
		debug_assert_eq!(MatrixView::ncols(&sources), MatrixView::ncols(&targets));
		debug_assert_eq!(MatrixView::ncols(&sources), VectorView::len(&weights));
		Self {
			sources,
			targets,
			weights,
			_phantom: PhantomData,
		}
	}

	/// Creates the problem with the weights 1/m.
	pub fn uniform(sources: B::Matrix, targets: B::Matrix) -> Self {
		let m = MatrixView::ncols(&sources);
		let w = T::one() / <T as RealScalar>::from_usize(m);
		let weights = B::Vector::from_fn(m, |_| w);
		Self::new(sources, targets, weights)
	}
}

/// Workspace of [`PoseEstimation`].
pub struct PoseWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	rp: B::Matrix,
	residuals: B::Matrix,
	egrad_r: B::Matrix,
	egrad_t: B::Vector,
	ehvp_r: B::Matrix,
	ehvp_t: B::Vector,
	_phantom: PhantomData<T>,
}

impl<T, B, M1, M2> Problem<T, Product<M1, M2>> for PoseEstimation<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M1: Manifold<T, Point = B::Matrix, TangentVector = B::Matrix>,
	M2: Manifold<T, Point = B::Vector, TangentVector = B::Vector>,
{
	type Workspace = PoseWorkspace<T, B>;

	fn create_workspace(
		&self,
		_manifold: &Product<M1, M2>,
		_proto_point: &(B::Matrix, B::Vector),
	) -> Self::Workspace {
		let m = MatrixView::ncols(&self.sources);
		PoseWorkspace {
			rp: B::Matrix::zeros(3, m),
			residuals: B::Matrix::zeros(3, m),
			egrad_r: B::Matrix::zeros(3, 3),
			egrad_t: B::Vector::zeros(3),
			ehvp_r: B::Matrix::zeros(3, 3),
			ehvp_t: B::Vector::zeros(3),
			_phantom: PhantomData,
		}
	}

	/// **Zero allocation** — uses ws.rp for R·P.
	fn cost(
		&self,
		point: &(B::Matrix, B::Vector),
		ws: &mut Self::Workspace,
		_manifold_ws: &mut (M1::Workspace, M2::Workspace),
	) -> T {
		let (r, t) = point;
		let m = MatrixView::ncols(&self.sources);
		let half = <T as Scalar>::from_f64(0.5);

		ws.rp
			.gemm(T::one(), r.as_view(), self.sources.as_view(), T::zero());

		let mut cost = T::zero();
		for j in 0..m {
			let w = self.weights.get(j);
			let mut sq = T::zero();
			for i in 0..3 {
				let residual = ws.rp.get(i, j) + t.get(i) - self.targets.get(i, j);
				sq += residual * residual;
			}
			cost += w * sq;
		}
		half * cost
	}

	fn riemannian_gradient(
		&self,
		manifold: &Product<M1, M2>,
		point: &(B::Matrix, B::Vector),
		result: &mut (B::Matrix, B::Vector),
		ws: &mut Self::Workspace,
		manifold_ws: &mut (M1::Workspace, M2::Workspace),
	) {
		let (r, t) = point;
		self.euclidean_gradient(r, t, ws);
		manifold.manifold1.euclidean_to_riemannian_gradient(
			r,
			&ws.egrad_r,
			&mut result.0,
			&mut manifold_ws.0,
		);
		manifold.manifold2.euclidean_to_riemannian_gradient(
			t,
			&ws.egrad_t,
			&mut result.1,
			&mut manifold_ws.1,
		);
	}

	fn cost_and_gradient(
		&self,
		manifold: &Product<M1, M2>,
		point: &(B::Matrix, B::Vector),
		gradient: &mut (B::Matrix, B::Vector),
		ws: &mut Self::Workspace,
		manifold_ws: &mut (M1::Workspace, M2::Workspace),
	) -> T {
		let (r, t) = point;
		let m = MatrixView::ncols(&self.sources);
		let half = <T as Scalar>::from_f64(0.5);

		ws.rp
			.gemm(T::one(), r.as_view(), self.sources.as_view(), T::zero());

		let mut cost = T::zero();
		for j in 0..m {
			let w = self.weights.get(j);
			let mut sq = T::zero();
			for i in 0..3 {
				let res = ws.rp.get(i, j) + t.get(i) - self.targets.get(i, j);
				*ws.residuals.get_mut(i, j) = w * res;
				sq += res * res;
			}
			cost += w * sq;
		}

		ws.egrad_r.gemm_bt(
			T::one(),
			ws.residuals.as_view(),
			self.sources.as_view(),
			T::zero(),
		);

		ws.egrad_t.fill(T::zero());
		for j in 0..m {
			for i in 0..3 {
				*ws.egrad_t.get_mut(i) = ws.egrad_t.get(i) + ws.residuals.get(i, j);
			}
		}

		manifold.manifold1.euclidean_to_riemannian_gradient(
			r,
			&ws.egrad_r,
			&mut gradient.0,
			&mut manifold_ws.0,
		);
		manifold.manifold2.euclidean_to_riemannian_gradient(
			t,
			&ws.egrad_t,
			&mut gradient.1,
			&mut manifold_ws.1,
		);

		half * cost
	}

	/// The cost is quadratic: ∇²f\[(V, u)\] = (Σⱼ wⱼ (V sⱼ + u) sⱼᵀ, Σⱼ wⱼ (V sⱼ + u)).
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &Product<M1, M2>,
		point: &(B::Matrix, B::Vector),
		vector: &(B::Matrix, B::Vector),
		result: &mut (B::Matrix, B::Vector),
		ws: &mut Self::Workspace,
		manifold_ws: &mut (M1::Workspace, M2::Workspace),
	) {
		let (r, t) = point;
		let (v, u) = vector;
		self.euclidean_gradient(r, t, ws);
		// Weighted residual variations wⱼ (V sⱼ + u), in `residuals`.
		ws.rp
			.gemm(T::one(), v.as_view(), self.sources.as_view(), T::zero());
		for j in 0..MatrixView::ncols(&self.sources) {
			let w = self.weights.get(j);
			for i in 0..3 {
				*ws.residuals.get_mut(i, j) = w * (ws.rp.get(i, j) + u.get(i));
			}
		}
		ws.ehvp_r.gemm_bt(
			T::one(),
			ws.residuals.as_view(),
			self.sources.as_view(),
			T::zero(),
		);
		ws.ehvp_t.fill(T::zero());
		for j in 0..MatrixView::ncols(&self.sources) {
			for i in 0..3 {
				*ws.ehvp_t.get_mut(i) = ws.ehvp_t.get(i) + ws.residuals.get(i, j);
			}
		}
		manifold.manifold1.euclidean_to_riemannian_hessian(
			r,
			&ws.egrad_r,
			&ws.ehvp_r,
			v,
			&mut result.0,
			&mut manifold_ws.0,
		);
		manifold.manifold2.euclidean_to_riemannian_hessian(
			t,
			&ws.egrad_t,
			&ws.ehvp_t,
			u,
			&mut result.1,
			&mut manifold_ws.1,
		);
	}
}

impl<T: Scalar, B: LinAlgBackend<T>> PoseEstimation<T, B> {
	/// The Euclidean gradient (Σⱼ wⱼ rⱼ sⱼᵀ, Σⱼ wⱼ rⱼ), rⱼ = R sⱼ + t − tⱼ,
	/// into `ws.egrad_r` and `ws.egrad_t`.
	fn euclidean_gradient(&self, r: &B::Matrix, t: &B::Vector, ws: &mut PoseWorkspace<T, B>) {
		let m = MatrixView::ncols(&self.sources);
		ws.rp
			.gemm(T::one(), r.as_view(), self.sources.as_view(), T::zero());
		for j in 0..m {
			let w = self.weights.get(j);
			for i in 0..3 {
				let res = ws.rp.get(i, j) + t.get(i) - self.targets.get(i, j);
				*ws.residuals.get_mut(i, j) = w * res;
			}
		}
		ws.egrad_r.gemm_bt(
			T::one(),
			ws.residuals.as_view(),
			self.sources.as_view(),
			T::zero(),
		);
		ws.egrad_t.fill(T::zero());
		for j in 0..m {
			for i in 0..3 {
				*ws.egrad_t.get_mut(i) = ws.egrad_t.get(i) + ws.residuals.get(i, j);
			}
		}
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Coupled Matrix-Tensor Factorization
// ════════════════════════════════════════════════════════════════════════════

/// Factorisation of a matrix with a fixed diagonal core:
///
/// ```text
/// min_{(A, B) ∈ M₁ × M₂}  ½ ‖D − A diag(c) Bᵀ‖²_F,
/// ```
///
/// A and B ranging over manifolds of matrices, such as Stiefel manifolds
/// for an SVD-like factorisation.
#[derive(Debug, Clone)]
pub struct CoupledFactorization<T: Scalar, B: LinAlgBackend<T>> {
	/// The matrix D (m×n).
	pub data: B::Matrix,
	/// The diagonal c of the core (length r).
	pub core_diag: B::Vector,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> CoupledFactorization<T, B> {
	/// Creates the problem for D (m×n) and c (length r), with A m×r and
	/// B n×r.
	pub const fn new(data: B::Matrix, core_diag: B::Vector) -> Self {
		Self {
			data,
			core_diag,
			_phantom: PhantomData,
		}
	}
}

/// Workspace of [`CoupledFactorization`].
pub struct CoupledWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	a_scaled: B::Matrix,
	approx: B::Matrix,
	residual: B::Matrix,
	egrad_a: B::Matrix,
	egrad_b: B::Matrix,
	tmp_a: B::Matrix,
	tmp_b: B::Matrix,
	/// Variation dR of the residual.
	d_residual: B::Matrix,
	ehvp_a: B::Matrix,
	ehvp_b: B::Matrix,
	_phantom: PhantomData<T>,
}

impl<T, B, M1, M2> Problem<T, Product<M1, M2>> for CoupledFactorization<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M1: Manifold<T, Point = B::Matrix, TangentVector = B::Matrix>,
	M2: Manifold<T, Point = B::Matrix, TangentVector = B::Matrix>,
{
	type Workspace = CoupledWorkspace<T, B>;

	fn create_workspace(
		&self,
		_manifold: &Product<M1, M2>,
		proto_point: &(B::Matrix, B::Matrix),
	) -> Self::Workspace {
		let (a, b) = proto_point;
		let n = MatrixView::nrows(a);
		let m = MatrixView::nrows(b);
		let p = MatrixView::ncols(a);
		CoupledWorkspace {
			a_scaled: B::Matrix::zeros(n, p),
			approx: B::Matrix::zeros(n, m),
			residual: B::Matrix::zeros(n, m),
			egrad_a: B::Matrix::zeros(n, p),
			egrad_b: B::Matrix::zeros(m, p),
			tmp_a: B::Matrix::zeros(n, p),
			tmp_b: B::Matrix::zeros(m, p),
			d_residual: B::Matrix::zeros(n, m),
			ehvp_a: B::Matrix::zeros(n, p),
			ehvp_b: B::Matrix::zeros(m, p),
			_phantom: PhantomData,
		}
	}

	/// **Zero allocation** — uses ws.a_scaled, ws.residual via compute_residual.
	fn cost(
		&self,
		point: &(B::Matrix, B::Matrix),
		ws: &mut Self::Workspace,
		_manifold_ws: &mut (M1::Workspace, M2::Workspace),
	) -> T {
		let (a, b) = point;
		let half = <T as Scalar>::from_f64(0.5);
		self.compute_residual(a, b, ws);
		half * ws.residual.frobenius_dot(&ws.residual)
	}

	fn riemannian_gradient(
		&self,
		manifold: &Product<M1, M2>,
		point: &(B::Matrix, B::Matrix),
		result: &mut (B::Matrix, B::Matrix),
		ws: &mut Self::Workspace,
		manifold_ws: &mut (M1::Workspace, M2::Workspace),
	) {
		let (a, b) = point;
		self.compute_residual(a, b, ws);

		ws.egrad_a
			.gemm(-T::one(), ws.residual.as_view(), b.as_view(), T::zero());
		ws.tmp_a.copy_from(&ws.egrad_a);
		ws.egrad_a.scale_columns(&ws.tmp_a, &self.core_diag);

		ws.egrad_b
			.gemm_at(-T::one(), ws.residual.as_view(), a.as_view(), T::zero());
		ws.tmp_b.copy_from(&ws.egrad_b);
		ws.egrad_b.scale_columns(&ws.tmp_b, &self.core_diag);

		manifold.manifold1.euclidean_to_riemannian_gradient(
			a,
			&ws.egrad_a,
			&mut result.0,
			&mut manifold_ws.0,
		);
		manifold.manifold2.euclidean_to_riemannian_gradient(
			b,
			&ws.egrad_b,
			&mut result.1,
			&mut manifold_ws.1,
		);
	}

	fn cost_and_gradient(
		&self,
		manifold: &Product<M1, M2>,
		point: &(B::Matrix, B::Matrix),
		gradient: &mut (B::Matrix, B::Matrix),
		ws: &mut Self::Workspace,
		manifold_ws: &mut (M1::Workspace, M2::Workspace),
	) -> T {
		let (a, b) = point;
		let half = <T as Scalar>::from_f64(0.5);
		self.compute_residual(a, b, ws);
		let cost = half * ws.residual.frobenius_dot(&ws.residual);

		ws.egrad_a
			.gemm(-T::one(), ws.residual.as_view(), b.as_view(), T::zero());
		ws.tmp_a.copy_from(&ws.egrad_a);
		ws.egrad_a.scale_columns(&ws.tmp_a, &self.core_diag);

		ws.egrad_b
			.gemm_at(-T::one(), ws.residual.as_view(), a.as_view(), T::zero());
		ws.tmp_b.copy_from(&ws.egrad_b);
		ws.egrad_b.scale_columns(&ws.tmp_b, &self.core_diag);

		manifold.manifold1.euclidean_to_riemannian_gradient(
			a,
			&ws.egrad_a,
			&mut gradient.0,
			&mut manifold_ws.0,
		);
		manifold.manifold2.euclidean_to_riemannian_gradient(
			b,
			&ws.egrad_b,
			&mut gradient.1,
			&mut manifold_ws.1,
		);
		cost
	}

	/// With R = D − A C Bᵀ, C = diag(c), and dR = −(V_A C Bᵀ + A C V_Bᵀ):
	/// ∇²f\[(V_A, V_B)\] = (−(dR B + R V_B) C, −(dRᵀ A + Rᵀ V_A) C).
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &Product<M1, M2>,
		point: &(B::Matrix, B::Matrix),
		vector: &(B::Matrix, B::Matrix),
		result: &mut (B::Matrix, B::Matrix),
		ws: &mut Self::Workspace,
		manifold_ws: &mut (M1::Workspace, M2::Workspace),
	) {
		let (a, b) = point;
		let (va, vb) = vector;
		self.compute_residual(a, b, ws);
		// Euclidean gradient (−R B C, −Rᵀ A C).
		ws.tmp_a
			.gemm(-T::one(), ws.residual.as_view(), b.as_view(), T::zero());
		ws.egrad_a.scale_columns(&ws.tmp_a, &self.core_diag);
		ws.tmp_b
			.gemm_at(-T::one(), ws.residual.as_view(), a.as_view(), T::zero());
		ws.egrad_b.scale_columns(&ws.tmp_b, &self.core_diag);
		// dR = −(V_A C Bᵀ + (A C) V_Bᵀ).
		ws.tmp_a.scale_columns(va, &self.core_diag);
		ws.d_residual
			.gemm_bt(-T::one(), ws.tmp_a.as_view(), b.as_view(), T::zero());
		ws.d_residual
			.gemm_bt(-T::one(), ws.a_scaled.as_view(), vb.as_view(), T::one());
		// −(dR B + R V_B) C.
		ws.tmp_a
			.gemm(T::one(), ws.d_residual.as_view(), b.as_view(), T::zero());
		ws.tmp_a
			.gemm(T::one(), ws.residual.as_view(), vb.as_view(), T::one());
		ws.ehvp_a.scale_columns(&ws.tmp_a, &self.core_diag);
		ws.ehvp_a.scale_mut(-T::one());
		// −(dRᵀ A + Rᵀ V_A) C.
		ws.tmp_b
			.gemm_at(T::one(), ws.d_residual.as_view(), a.as_view(), T::zero());
		ws.tmp_b
			.gemm_at(T::one(), ws.residual.as_view(), va.as_view(), T::one());
		ws.ehvp_b.scale_columns(&ws.tmp_b, &self.core_diag);
		ws.ehvp_b.scale_mut(-T::one());
		manifold.manifold1.euclidean_to_riemannian_hessian(
			a,
			&ws.egrad_a,
			&ws.ehvp_a,
			va,
			&mut result.0,
			&mut manifold_ws.0,
		);
		manifold.manifold2.euclidean_to_riemannian_hessian(
			b,
			&ws.egrad_b,
			&ws.ehvp_b,
			vb,
			&mut result.1,
			&mut manifold_ws.1,
		);
	}
}

impl<T: Scalar, B: LinAlgBackend<T>> CoupledFactorization<T, B> {
	fn compute_residual(&self, a: &B::Matrix, b: &B::Matrix, ws: &mut CoupledWorkspace<T, B>) {
		ws.a_scaled.scale_columns(a, &self.core_diag);
		ws.approx
			.gemm_bt(T::one(), ws.a_scaled.as_view(), b.as_view(), T::zero());
		ws.residual.copy_from(&self.data);
		ws.residual.sub_assign(&ws.approx);
	}
}
