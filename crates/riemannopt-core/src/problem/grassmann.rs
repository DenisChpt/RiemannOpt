//! Optimization problems on the Grassmann manifold Gr(n,p).
//!
//! # Problems
//!
//! - [`BrockettCost`] — PCA / Eigenspace computation
//! - [`RobustPCA`] — Principal Component Pursuit (low-rank + sparse)

use std::marker::PhantomData;

use crate::{
	linalg::{LinAlgBackend, MatrixOps, MatrixView},
	manifold::Manifold,
	problem::Problem,
	types::Scalar,
};

// ════════════════════════════════════════════════════════════════════════════
//  Brockett Cost (PCA / Eigenspace)
// ════════════════════════════════════════════════════════════════════════════

/// Brockett cost function for eigenspace computation on Gr(n,p).
///
/// f(Y) = −tr(YᵀAY)
#[derive(Debug, Clone)]
pub struct BrockettCost<T: Scalar, B: LinAlgBackend<T>> {
	/// The symmetric matrix A.
	pub a: B::Matrix,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> BrockettCost<T, B> {
	/// Creates the cost for a symmetric `a`.
	pub fn new(a: B::Matrix) -> Self {
		debug_assert_eq!(a.nrows(), a.ncols(), "A must be square");
		Self {
			a,
			_phantom: PhantomData,
		}
	}
}

/// Workspace of [`BrockettCost`].
pub struct BrockettWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	ay: B::Matrix,
	egrad: B::Matrix,
	ehvp: B::Matrix,
	_phantom: PhantomData<T>,
}

impl<T, B, M> Problem<T, M> for BrockettCost<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Matrix, TangentVector = B::Matrix>,
{
	type Workspace = BrockettWorkspace<T, B>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let n = proto_point.nrows();
		let p = proto_point.ncols();
		BrockettWorkspace {
			ay: B::Matrix::zeros(n, p),
			egrad: B::Matrix::zeros(n, p),
			ehvp: B::Matrix::zeros(n, p),
			_phantom: PhantomData,
		}
	}

	/// **Zero allocation** — uses ws.ay for A·Y.
	#[inline]
	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		ws.ay
			.gemm(T::one(), self.a.as_view(), point.as_view(), T::zero());
		-point.frobenius_dot(&ws.ay)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		ws.ay
			.gemm(T::one(), self.a.as_view(), point.as_view(), T::zero());
		ws.egrad.copy_from(&ws.ay);
		ws.egrad.scale_mut(<T as Scalar>::from_f64(-2.0));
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
		ws.ay
			.gemm(T::one(), self.a.as_view(), point.as_view(), T::zero());
		let cost = -point.frobenius_dot(&ws.ay);
		ws.egrad.copy_from(&ws.ay);
		ws.egrad.scale_mut(<T as Scalar>::from_f64(-2.0));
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
		let two = <T as Scalar>::from_f64(2.0);
		ws.ay
			.gemm(T::one(), self.a.as_view(), point.as_view(), T::zero());
		ws.egrad.copy_from(&ws.ay);
		ws.egrad.scale_mut(-two);
		ws.ehvp
			.gemm(T::one(), self.a.as_view(), vector.as_view(), T::zero());
		ws.ehvp.scale_mut(-two);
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
//  Robust PCA
// ════════════════════════════════════════════════════════════════════════════

/// Robust PCA / Principal Component Pursuit on Gr(n,p).
///
/// f(Y) = ½ ‖D − YYᵀD‖² + μ Σ ψ_δ(R_{ij})
#[derive(Debug, Clone)]
pub struct RobustPCA<T: Scalar, B: LinAlgBackend<T>> {
	/// The data D (n×m), one sample per column.
	pub data: B::Matrix,
	/// Weight μ ≥ 0 of the robust penalty.
	pub mu: T,
	/// Threshold δ > 0 of the Huber function ψ_δ.
	pub huber_delta: T,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> RobustPCA<T, B> {
	/// Creates the problem for data D, μ ≥ 0 and δ > 0.
	pub fn new(data: B::Matrix, mu: T, huber_delta: T) -> Self {
		debug_assert!(mu >= T::zero());
		debug_assert!(huber_delta > T::zero());
		Self {
			data,
			mu,
			huber_delta,
			_phantom: PhantomData,
		}
	}

	/// Plain PCA, μ = 0: the dominant p-dimensional subspace of DDᵀ.
	pub fn pca(data: B::Matrix) -> Self {
		Self::new(data, T::zero(), T::one())
	}
}

/// Workspace of [`RobustPCA`].
pub struct RobustPCAWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	ytd: B::Matrix,
	yytd: B::Matrix,
	residual: B::Matrix,
	egrad: B::Matrix,
	tmp_np: B::Matrix,
	wty: B::Matrix,
	vtd: B::Matrix,
	d_residual: B::Matrix,
	ehvp: B::Matrix,
	_phantom: PhantomData<T>,
}

#[inline]
fn huber<T: Scalar>(t: T, delta: T) -> T {
	let abs_t = t.abs();
	if abs_t <= delta {
		t * t / (delta + delta)
	} else {
		abs_t - delta * <T as Scalar>::from_f64(0.5)
	}
}

#[inline]
fn huber_deriv<T: Scalar>(t: T, delta: T) -> T {
	let abs_t = t.abs();
	if abs_t <= delta {
		t / delta
	} else if t > T::zero() {
		T::one()
	} else {
		-T::one()
	}
}

impl<T, B, M> Problem<T, M> for RobustPCA<T, B>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	M: Manifold<T, Point = B::Matrix, TangentVector = B::Matrix>,
{
	type Workspace = RobustPCAWorkspace<T, B>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let n = proto_point.nrows();
		let p = proto_point.ncols();
		let m = self.data.ncols();
		RobustPCAWorkspace {
			ytd: B::Matrix::zeros(p, m),
			yytd: B::Matrix::zeros(n, m),
			residual: B::Matrix::zeros(n, m),
			egrad: B::Matrix::zeros(n, p),
			tmp_np: B::Matrix::zeros(n, p),
			wty: B::Matrix::zeros(m, p),
			vtd: B::Matrix::zeros(p, m),
			d_residual: B::Matrix::zeros(n, m),
			ehvp: B::Matrix::zeros(n, p),
			_phantom: PhantomData,
		}
	}

	/// **Zero allocation** — uses ws.ytd, ws.yytd, ws.residual.
	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		self.compute_residual(point, ws);

		self.residual_cost(ws)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		self.compute_residual(point, ws);
		self.compute_egrad(point, ws);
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
		self.compute_residual(point, ws);

		let cost = self.residual_cost(ws);

		self.compute_egrad(point, ws);
		manifold.euclidean_to_riemannian_gradient(point, &ws.egrad, gradient, manifold_ws);
		cost
	}

	/// Hessian of the extension ½‖D‖² − ½ tr(YᵀDDᵀY) + μ Σ ψ_δ(R), whose
	/// gradient is the one above: with R = D − YYᵀD, Ψ' = ψ'_δ(R) and
	/// dΨ' = ψ''_δ(R) ⊙ dR, dR = −(V YᵀD + Y VᵀD),
	///
	/// ```text
	/// ∇²f[V] = −DDᵀV − μ (dΨ' DᵀY + Ψ' DᵀV + D dΨ'ᵀ Y + D Ψ'ᵀ V).
	/// ```
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		self.compute_residual(point, ws);
		// Leaves Ψ' in ws.residual when μ > 0.
		self.compute_egrad(point, ws);
		ws.vtd
			.gemm_at(T::one(), vector.as_view(), self.data.as_view(), T::zero());
		ws.ehvp
			.gemm_bt(-T::one(), self.data.as_view(), ws.vtd.as_view(), T::zero());
		if self.mu > T::zero() {
			let inv_delta = self.huber_delta.recip();
			ws.d_residual
				.gemm(-T::one(), vector.as_view(), ws.ytd.as_view(), T::zero());
			ws.d_residual
				.gemm(-T::one(), point.as_view(), ws.vtd.as_view(), T::one());
			// ψ''_δ(R) = 1/δ where |R| < δ, that is where |Ψ'| < 1, else 0.
			for j in 0..ws.d_residual.ncols() {
				let slopes = ws.residual.column_as_slice(j);
				let d = ws.d_residual.column_as_mut_slice(j);
				for (d, &slope) in d.iter_mut().zip(slopes) {
					*d = if slope.abs() < T::one() {
						*d * inv_delta
					} else {
						T::zero()
					};
				}
			}
			let mu = self.mu;
			ws.ehvp
				.gemm_bt(-mu, ws.d_residual.as_view(), ws.ytd.as_view(), T::one());
			ws.ehvp
				.gemm_bt(-mu, ws.residual.as_view(), ws.vtd.as_view(), T::one());
			ws.wty.gemm_at(
				T::one(),
				ws.d_residual.as_view(),
				point.as_view(),
				T::zero(),
			);
			ws.ehvp
				.gemm(-mu, self.data.as_view(), ws.wty.as_view(), T::one());
			ws.wty
				.gemm_at(T::one(), ws.residual.as_view(), vector.as_view(), T::zero());
			ws.ehvp
				.gemm(-mu, self.data.as_view(), ws.wty.as_view(), T::one());
		}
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

impl<T: Scalar, B: LinAlgBackend<T>> RobustPCA<T, B> {
	/// ½‖R‖²_F + μ Σᵢⱼ huber(Rᵢⱼ) for the residual stored in the workspace.
	fn residual_cost(&self, ws: &RobustPCAWorkspace<T, B>) -> T {
		let half = <T as Scalar>::from_f64(0.5);
		let quadratic = half * ws.residual.frobenius_dot(&ws.residual);
		if self.mu > T::zero() {
			let delta = self.huber_delta;
			let robust = ws.residual.fold(T::zero(), |acc, r| acc + huber(r, delta));
			quadratic + self.mu * robust
		} else {
			quadratic
		}
	}

	fn compute_residual(&self, point: &B::Matrix, ws: &mut RobustPCAWorkspace<T, B>) {
		ws.ytd
			.gemm_at(T::one(), point.as_view(), self.data.as_view(), T::zero());
		ws.yytd
			.gemm(T::one(), point.as_view(), ws.ytd.as_view(), T::zero());
		ws.residual.copy_from(&self.data);
		ws.residual.sub_assign(&ws.yytd);
	}

	fn compute_egrad(&self, point: &B::Matrix, ws: &mut RobustPCAWorkspace<T, B>) {
		ws.egrad
			.gemm_bt(-T::one(), self.data.as_view(), ws.ytd.as_view(), T::zero());

		if self.mu > T::zero() {
			let delta = self.huber_delta;
			ws.residual.map_mut(|r| huber_deriv(r, delta));

			ws.tmp_np
				.gemm_bt(-self.mu, ws.residual.as_view(), ws.ytd.as_view(), T::zero());
			ws.egrad.add_assign(&ws.tmp_np);

			ws.wty
				.gemm_at(T::one(), ws.residual.as_view(), point.as_view(), T::zero());
			ws.tmp_np
				.gemm(-self.mu, self.data.as_view(), ws.wty.as_view(), T::zero());
			ws.egrad.add_assign(&ws.tmp_np);
		}
	}
}
