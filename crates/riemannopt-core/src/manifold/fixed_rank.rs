//! # Fixed-rank matrices M_k(m, n)
//!
//! M_k(m, n) = {X ∈ ℝᵐˣⁿ : rank X = k}, a Riemannian submanifold of ℝᵐˣⁿ with
//! the Frobenius inner product (Vandereycken, "Low-rank matrix completion
//! by Riemannian optimization", SIAM J. Optim. 2013; Manopt's
//! `fixedrankembeddedfactory`).
//!
//! A point is a thin SVD X = U diag(σ) Vᵀ with U ∈ St(m, k), V ∈ St(n, k)
//! and σ > 0. A tangent vector is a triple (M, U_p, V_p) with M ∈ ℝᵏˣᵏ,
//! UᵀU_p = 0 and VᵀV_p = 0, representing the m×n matrix
//!
//! ```text
//! Z = U M Vᵀ + U_p Vᵀ + U V_pᵀ.
//! ```
//!
//! The three terms are mutually orthogonal, so the metric is
//! ⟨Z₁, Z₂⟩ = ⟨M₁, M₂⟩ + ⟨U_p₁, U_p₂⟩ + ⟨V_p₁, V_p₂⟩, and nothing of size m×n
//! is ever formed.
//!
//! | Object | Formula |
//! |---|---|
//! | Dimension | k(m + n − k) |
//! | Projection of an ambient Z | M = Uᵀ(ZV), U_p = ZV − UM, V_p = ZᵀU − VMᵀ |
//! | Hessian | P_X(∇²f\[Z\]) + ((G V_p σ⁻¹)_⊥U, (Gᵀ U_p σ⁻¹)_⊥V) |
//! | Retraction | rank-k truncated SVD of X + Z |
//! | Vector transport | projection onto the target tangent space |
//!
//! Since a tangent triple cannot hold an arbitrary ambient matrix, problems
//! on M_k build their Riemannian gradient and Hessian from the products
//! GV and GᵀU of their Euclidean derivatives with the factors, through
//! [`FixedRank::project_from_products`] and
//! [`FixedRank::hessian_from_products`].

use num_traits::Float;
use std::marker::PhantomData;

use crate::{
	linalg::{DecompositionOps, LinAlgBackend, MatrixOps, MatrixView, VectorOps, VectorView},
	manifold::{Manifold, Stiefel, utils},
	types::Scalar,
};

/// A point X = U diag(σ) Vᵀ of M_k(m, n).
#[derive(Clone, Debug)]
pub struct FixedRankPoint<T: Scalar, B: LinAlgBackend<T>> {
	/// U ∈ St(m, k), left singular vectors.
	pub u: B::Matrix,
	/// σ ∈ ℝᵏ, positive singular values.
	pub s: B::Vector,
	/// V ∈ St(n, k), right singular vectors.
	pub v: B::Matrix,
}

/// A tangent vector Z = U M Vᵀ + U_p Vᵀ + U V_pᵀ at X = U diag(σ) Vᵀ.
#[derive(Clone, Debug)]
pub struct FixedRankTangent<T: Scalar, B: LinAlgBackend<T>> {
	/// M ∈ ℝᵏˣᵏ.
	pub m: B::Matrix,
	/// U_p ∈ ℝᵐˣᵏ with UᵀU_p = 0.
	pub up: B::Matrix,
	/// V_p ∈ ℝⁿˣᵏ with VᵀV_p = 0.
	pub vp: B::Matrix,
}

/// The manifold M_k(m, n) of m×n matrices of rank k.
#[derive(Clone, Debug)]
pub struct FixedRank<T: Scalar = f64, B: LinAlgBackend<T> = crate::linalg::DefaultBackend> {
	m: usize,
	n: usize,
	k: usize,
	_phantom: PhantomData<(T, B)>,
}

impl<T: Scalar, B: LinAlgBackend<T>> FixedRank<T, B> {
	/// Creates M_k(m, n).
	///
	/// # Panics
	///
	/// Panics unless 0 < k ≤ min(m, n).
	pub fn new(m: usize, n: usize, k: usize) -> Self {
		assert!(k > 0 && k <= m.min(n), "Invalid rank k={k} for ({m}×{n})");
		Self {
			m,
			n,
			k,
			_phantom: PhantomData,
		}
	}

	/// (m, n, k).
	pub const fn matrix_dimensions(&self) -> (usize, usize, usize) {
		(self.m, self.n, self.k)
	}

	/// The rank k.
	pub const fn rank(&self) -> usize {
		self.k
	}
}

/// Pre-allocated buffers for fixed-rank operations.
pub struct FixedRankWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	left: B::Matrix,
	right: B::Matrix,
	qu: B::Matrix,
	ru: B::Matrix,
	hu: B::Matrix,
	scratch_u: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
	qv: B::Matrix,
	rv: B::Matrix,
	hv: B::Matrix,
	scratch_v: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
	block: B::Matrix,
	ru_block: B::Matrix,
	core: B::Matrix,
	core_u: B::Matrix,
	core_s: B::Vector,
	core_vt: B::Matrix,
	scratch_core: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
	inv_s: B::Vector,
	mk_a: B::Matrix,
	mk_b: B::Matrix,
	nk_a: B::Matrix,
	nk_b: B::Matrix,
	kk_a: B::Matrix,
	kk_b: B::Matrix,
}

/// Copies the columns of `a` (r×k) then of `b` (r×k) into `out` (r×2k).
fn hcat<T: Scalar, M: MatrixOps<T>>(a: &M, b: &M, out: &mut M) {
	let k = a.ncols();
	for j in 0..k {
		out.column_as_mut_slice(j)
			.copy_from_slice(a.column_as_slice(j));
		out.column_as_mut_slice(k + j)
			.copy_from_slice(b.column_as_slice(j));
	}
}

impl<T, B> FixedRank<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// `out ← out − Q(Qᵀ out)`, removing the component in span(Q), with
	/// `kk` (k×k) as scratch.
	fn remove_span(q: &B::Matrix, out: &mut B::Matrix, kk: &mut B::Matrix) {
		kk.gemm_at(T::one(), q.as_view(), out.as_view(), T::zero());
		out.gemm(-T::one(), q.as_view(), kk.as_view(), T::one());
	}

	/// Projection onto T_X M_k of an ambient matrix Z given through ZV
	/// (m×k) and ZᵀU (n×k):
	/// M = Uᵀ(ZV), U_p = ZV − UM, V_p = ZᵀU − VMᵀ.
	pub fn project_from_products(
		&self,
		point: &FixedRankPoint<T, B>,
		zv: &B::Matrix,
		ztu: &B::Matrix,
		result: &mut FixedRankTangent<T, B>,
	) {
		result
			.m
			.gemm_at(T::one(), point.u.as_view(), zv.as_view(), T::zero());
		result.up.copy_from(zv);
		result
			.up
			.gemm(-T::one(), point.u.as_view(), result.m.as_view(), T::one());
		result.vp.copy_from(ztu);
		result
			.vp
			.gemm_bt(-T::one(), point.v.as_view(), result.m.as_view(), T::one());
	}

	/// Riemannian Hessian Hess f(X)\[ξ\] from products of the Euclidean
	/// derivatives with the factors (Vandereycken, 2013):
	///
	/// - `hv` = ∇²f(X)\[Z\]·V and `htu` = ∇²f(X)\[Z\]ᵀ·U, Z the ambient form of ξ;
	/// - `gvp` = G·V_p and `gtup` = Gᵀ·U_p, G = ∇f(X).
	///
	/// Hess = P_X(∇²f\[Z\]) + ((G V_p σ⁻¹)_⊥U, (Gᵀ U_p σ⁻¹)_⊥V), where the
	/// curvature terms are added to U_p and V_p.
	#[expect(
		clippy::too_many_arguments,
		reason = "one argument per product of the Euclidean derivatives with the factors"
	)]
	pub fn hessian_from_products(
		&self,
		point: &FixedRankPoint<T, B>,
		hv: &B::Matrix,
		htu: &B::Matrix,
		gvp: &B::Matrix,
		gtup: &B::Matrix,
		result: &mut FixedRankTangent<T, B>,
		ws: &mut FixedRankWorkspace<T, B>,
	) {
		self.project_from_products(point, hv, htu, result);
		ws.inv_s.copy_from(&point.s);
		ws.inv_s.map_mut(Float::recip);
		ws.mk_a.scale_columns(gvp, &ws.inv_s);
		Self::remove_span(&point.u, &mut ws.mk_a, &mut ws.kk_a);
		result.up.add_assign(&ws.mk_a);
		ws.nk_a.scale_columns(gtup, &ws.inv_s);
		Self::remove_span(&point.v, &mut ws.nk_a, &mut ws.kk_a);
		result.vp.add_assign(&ws.nk_a);
	}

	/// The m×n matrix U diag(σ) Vᵀ. Allocates.
	pub fn to_matrix(&self, point: &FixedRankPoint<T, B>) -> B::Matrix {
		let mut us = B::Matrix::zeros(self.m, self.k);
		us.scale_columns(&point.u, &point.s);
		let mut x = B::Matrix::zeros(self.m, self.n);
		x.gemm_bt(T::one(), us.as_view(), point.v.as_view(), T::zero());
		x
	}

	/// The best rank-k approximation of `a` (truncated SVD). Allocates.
	pub fn point_from_matrix(&self, a: &B::Matrix) -> FixedRankPoint<T, B> {
		let r = self.m.min(self.n);
		let (mut u, mut s, mut vt) = (
			B::Matrix::zeros(self.m, r),
			B::Vector::zeros(r),
			B::Matrix::zeros(r, self.n),
		);
		a.svd(
			&mut u,
			&mut s,
			&mut vt,
			&mut B::Matrix::create_svd_scratch(self.m, self.n),
		);
		FixedRankPoint {
			u: u.columns_to_owned(0, self.k),
			s: B::Vector::from_fn(self.k, |i| s.get(i)),
			v: vt.rows_to_owned(0, self.k).transpose_to_owned(),
		}
	}

	/// Rank-k truncated SVD of left · block · rightᵀ, through the thin QR
	/// factors of `ws.left` and `ws.right`, into `result`.
	fn truncated_svd_into(
		&self,
		result: &mut FixedRankPoint<T, B>,
		ws: &mut FixedRankWorkspace<T, B>,
	) {
		ws.left
			.qr(&mut ws.qu, &mut ws.ru, &mut ws.hu, &mut ws.scratch_u);
		ws.right
			.qr(&mut ws.qv, &mut ws.rv, &mut ws.hv, &mut ws.scratch_v);
		ws.ru_block
			.gemm(T::one(), ws.ru.as_view(), ws.block.as_view(), T::zero());
		ws.core
			.gemm_bt(T::one(), ws.ru_block.as_view(), ws.rv.as_view(), T::zero());
		ws.core.svd(
			&mut ws.core_u,
			&mut ws.core_s,
			&mut ws.core_vt,
			&mut ws.scratch_core,
		);
		let k = self.k;
		result.u.gemm(
			T::one(),
			ws.qu.as_view(),
			ws.core_u.columns(0, k),
			T::zero(),
		);
		result
			.v
			.gemm_bt(T::one(), ws.qv.as_view(), ws.core_vt.rows(0, k), T::zero());
		for i in 0..k {
			*result.s.get_mut(i) = ws.core_s.get(i);
		}
	}
}

impl<T, B> Manifold<T> for FixedRank<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Point = FixedRankPoint<T, B>;
	type TangentVector = FixedRankTangent<T, B>;
	type Workspace = FixedRankWorkspace<T, B>;

	fn create_workspace(&self, _proto: &Self::Point) -> Self::Workspace {
		let (m, n, k) = (self.m, self.n, self.k);
		let (ru, rv) = (m.min(2 * k), n.min(2 * k));
		let q = ru.min(rv);
		let (bu, _) = B::Matrix::qr_h_factor_shape(m, 2 * k);
		let (bv, _) = B::Matrix::qr_h_factor_shape(n, 2 * k);
		FixedRankWorkspace {
			left: B::Matrix::zeros(m, 2 * k),
			right: B::Matrix::zeros(n, 2 * k),
			qu: B::Matrix::zeros(m, ru),
			ru: B::Matrix::zeros(ru, 2 * k),
			hu: B::Matrix::zeros(bu, ru),
			scratch_u: B::Matrix::create_qr_scratch(m, 2 * k),
			qv: B::Matrix::zeros(n, rv),
			rv: B::Matrix::zeros(rv, 2 * k),
			hv: B::Matrix::zeros(bv, rv),
			scratch_v: B::Matrix::create_qr_scratch(n, 2 * k),
			block: B::Matrix::zeros(2 * k, 2 * k),
			ru_block: B::Matrix::zeros(ru, 2 * k),
			core: B::Matrix::zeros(ru, rv),
			core_u: B::Matrix::zeros(ru, q),
			core_s: B::Vector::zeros(q),
			core_vt: B::Matrix::zeros(q, rv),
			scratch_core: B::Matrix::create_svd_scratch(ru, rv),
			inv_s: B::Vector::zeros(k),
			mk_a: B::Matrix::zeros(m, k),
			mk_b: B::Matrix::zeros(m, k),
			nk_a: B::Matrix::zeros(n, k),
			nk_b: B::Matrix::zeros(n, k),
			kk_a: B::Matrix::zeros(k, k),
			kk_b: B::Matrix::zeros(k, k),
		}
	}

	fn name(&self) -> &'static str {
		"FixedRank"
	}

	fn dimension(&self) -> usize {
		self.k * (self.m + self.n - self.k)
	}

	/// Orthonormal U and V (up to `tol`) and positive σ. Cold path.
	fn is_point_on_manifold(&self, point: &Self::Point, tol: T) -> bool {
		let stiefel_u = Stiefel::<T, B>::new(self.m, self.k);
		let stiefel_v = Stiefel::<T, B>::new(self.n, self.k);
		VectorView::len(&point.s) == self.k
			&& stiefel_u.is_point_on_manifold(&point.u, tol)
			&& stiefel_v.is_point_on_manifold(&point.v, tol)
			&& VectorView::iter(&point.s).all(|s| s > T::zero())
	}

	/// ‖UᵀU_p‖_F ≤ tol and ‖VᵀV_p‖_F ≤ tol. Cold path.
	fn is_vector_in_tangent_space(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		tol: T,
	) -> bool {
		if (vector.m.nrows(), vector.m.ncols()) != (self.k, self.k)
			|| (vector.up.nrows(), vector.up.ncols()) != (self.m, self.k)
			|| (vector.vp.nrows(), vector.vp.ncols()) != (self.n, self.k)
		{
			return false;
		}
		let mut kk = B::Matrix::zeros(self.k, self.k);
		kk.gemm_at(T::one(), point.u.as_view(), vector.up.as_view(), T::zero());
		let left = kk.norm();
		kk.gemm_at(T::one(), point.v.as_view(), vector.vp.as_view(), T::zero());
		left <= tol && kk.norm() <= tol
	}

	/// Re-factorises U diag(σ) Vᵀ as a proper thin SVD (orthonormal
	/// factors, positive decreasing σ). Cold path: allocates.
	fn project_point(&self, point: &Self::Point, result: &mut Self::Point) {
		let mut ws = self.create_workspace(point);
		let k = self.k;
		// left = [U | 0], right = [V | 0], block = diag(σ) in the top-left.
		hcat(&point.u, &B::Matrix::zeros(self.m, k), &mut ws.left);
		hcat(&point.v, &B::Matrix::zeros(self.n, k), &mut ws.right);
		ws.block.fill(T::zero());
		for i in 0..k {
			*ws.block.get_mut(i, i) = point.s.get(i);
		}
		self.truncated_svd_into(result, &mut ws);
	}

	/// Makes U_p and V_p orthogonal to U and V; M is unconstrained.
	fn project_tangent(
		&self,
		point: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		result.m.copy_from(&vector.m);
		result.up.copy_from(&vector.up);
		Self::remove_span(&point.u, &mut result.up, &mut ws.kk_a);
		result.vp.copy_from(&vector.vp);
		Self::remove_span(&point.v, &mut result.vp, &mut ws.kk_a);
	}

	/// ⟨M₁, M₂⟩ + ⟨U_p₁, U_p₂⟩ + ⟨V_p₁, V_p₂⟩, the Frobenius inner product of
	/// the ambient forms.
	#[inline]
	fn inner_product(
		&self,
		_point: &Self::Point,
		u: &Self::TangentVector,
		v: &Self::TangentVector,
		_ws: &mut Self::Workspace,
	) -> T {
		u.m.frobenius_dot(&v.m) + u.up.frobenius_dot(&v.up) + u.vp.frobenius_dot(&v.vp)
	}

	/// Metric projection retraction: the rank-k truncated SVD of X + Z.
	///
	/// X + Z = \[U U_p\] [[diag(σ) + M, I], \[I, 0\]] \[V V_p\]ᵀ, so with the thin
	/// QR factors \[U U_p\] = Q_u R_u and \[V V_p\] = Q_v R_v only the 2k×2k
	/// core R_u [[σ + M, I], \[I, 0\]] R_vᵀ needs an SVD (Vandereycken, 2013,
	/// §3; Manopt). O((m + n)k² + k³).
	fn retract(
		&self,
		point: &Self::Point,
		tangent: &Self::TangentVector,
		result: &mut Self::Point,
		ws: &mut Self::Workspace,
	) {
		let k = self.k;
		hcat(&point.u, &tangent.up, &mut ws.left);
		hcat(&point.v, &tangent.vp, &mut ws.right);
		ws.block.fill(T::zero());
		for j in 0..k {
			for i in 0..k {
				*ws.block.get_mut(i, j) = tangent.m.get(i, j);
			}
			*ws.block.get_mut(j, j) += point.s.get(j);
			*ws.block.get_mut(j, k + j) = T::one();
			*ws.block.get_mut(k + j, j) = T::one();
		}
		self.truncated_svd_into(result, ws);
	}

	/// Projection of Y − X onto T_X M_k: an inverse retraction to first
	/// order only (the truncated SVD has no closed-form inverse).
	///
	/// (Y − X)V_x = U_y σ_y (V_yᵀV_x) − U_x σ_x and
	/// (Y − X)ᵀU_x = V_y σ_y (U_yᵀU_x) − V_x σ_x.
	fn inverse_retract(
		&self,
		point: &Self::Point,
		other: &Self::Point,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		ws.mk_a.scale_columns(&other.u, &other.s);
		ws.kk_a
			.gemm_at(T::one(), other.v.as_view(), point.v.as_view(), T::zero());
		ws.mk_b
			.gemm(T::one(), ws.mk_a.as_view(), ws.kk_a.as_view(), T::zero());
		ws.mk_a.scale_columns(&point.u, &point.s);
		ws.mk_b.sub_assign(&ws.mk_a);

		ws.nk_b.scale_columns(&other.v, &other.s);
		ws.kk_b
			.gemm_at(T::one(), other.u.as_view(), point.u.as_view(), T::zero());
		ws.nk_a
			.gemm(T::one(), ws.nk_b.as_view(), ws.kk_b.as_view(), T::zero());
		ws.nk_b.scale_columns(&point.v, &point.s);
		ws.nk_a.sub_assign(&ws.nk_b);

		self.project_from_products(point, &ws.mk_b, &ws.nk_a, result);
	}

	/// Projection of the triple: an ambient gradient cannot be stored in a
	/// tangent triple, so problems on M_k build Riemannian gradients with
	/// [`project_from_products`](FixedRank::project_from_products).
	fn euclidean_to_riemannian_gradient(
		&self,
		point: &Self::Point,
		euclidean_grad: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		self.project_tangent(point, euclidean_grad, result, ws);
	}

	/// Projection of the Hessian triple. The curvature term of the
	/// Riemannian Hessian only involves the component of the Euclidean
	/// gradient normal to T_X M_k, which a tangent triple does not have, so
	/// the projection is exact for the arguments this signature can carry.
	/// Problems with a general ambient gradient G build the Hessian with
	/// [`hessian_from_products`](FixedRank::hessian_from_products).
	fn euclidean_to_riemannian_hessian(
		&self,
		point: &Self::Point,
		_euclidean_grad: &Self::TangentVector,
		euclidean_hvp: &Self::TangentVector,
		_tangent_vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		self.project_tangent(point, euclidean_hvp, result, ws);
	}

	/// Vector transport by projection (Manopt's `transp`): the ambient form
	/// Z = (U₁M + U_p₁)V₁ᵀ + U₁V_p₁ᵀ projected onto T_{X₂} M_k, computed on
	/// the factors:
	///
	/// ```text
	/// Z V₂  = (U₁M + U_p₁)(V₁ᵀV₂) + U₁(V_p₁ᵀV₂),
	/// ZᵀU₂ = V₁((U₁M + U_p₁)ᵀU₂) + V_p₁(U₁ᵀU₂).
	/// ```
	fn vector_transport(
		&self,
		from: &Self::Point,
		to: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		// mk_a = U₁M + U_p₁
		ws.mk_a.copy_from(&vector.up);
		ws.mk_a
			.gemm(T::one(), from.u.as_view(), vector.m.as_view(), T::one());
		// mk_b = Z V₂
		ws.kk_a
			.gemm_at(T::one(), from.v.as_view(), to.v.as_view(), T::zero());
		ws.kk_b
			.gemm_at(T::one(), vector.vp.as_view(), to.v.as_view(), T::zero());
		ws.mk_b
			.gemm(T::one(), ws.mk_a.as_view(), ws.kk_a.as_view(), T::zero());
		ws.mk_b
			.gemm(T::one(), from.u.as_view(), ws.kk_b.as_view(), T::one());
		// nk_a = Zᵀ U₂
		ws.kk_a
			.gemm_at(T::one(), ws.mk_a.as_view(), to.u.as_view(), T::zero());
		ws.kk_b
			.gemm_at(T::one(), from.u.as_view(), to.u.as_view(), T::zero());
		ws.nk_a
			.gemm(T::one(), from.v.as_view(), ws.kk_a.as_view(), T::zero());
		ws.nk_a
			.gemm(T::one(), vector.vp.as_view(), ws.kk_b.as_view(), T::one());
		self.project_from_products(to, &ws.mk_b, &ws.nk_a, result);
	}

	/// U, V Haar-distributed and σ log-normal around 1, sorted decreasingly.
	fn random_point<R: rand::Rng + ?Sized>(&self, rng: &mut R, result: &mut Self::Point) {
		Stiefel::<T, B>::new(self.m, self.k).random_point(rng, &mut result.u);
		Stiefel::<T, B>::new(self.n, self.k).random_point(rng, &mut result.v);
		let mut values: Vec<T> = (0..self.k)
			.map(|_| Float::exp(<T as Scalar>::from_f64(0.5) * utils::standard_normal::<T, R>(rng)))
			.collect();
		values.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
		for (i, v) in values.into_iter().enumerate() {
			*result.s.get_mut(i) = v;
		}
	}

	fn random_tangent<R: rand::Rng + ?Sized>(
		&self,
		point: &Self::Point,
		rng: &mut R,
		result: &mut Self::TangentVector,
	) {
		let mut ws = self.create_workspace(point);
		utils::fill_normal_matrix(&mut result.m, rng);
		utils::fill_normal_matrix(&mut result.up, rng);
		utils::fill_normal_matrix(&mut result.vp, rng);
		Self::remove_span(&point.u, &mut result.up, &mut ws.kk_a);
		Self::remove_span(&point.v, &mut result.vp, &mut ws.kk_a);
		let norm = self.norm(point, result, &mut ws);
		self.scale_tangent(norm.recip(), result);
	}

	/// Frobenius distance ‖X − Y‖_F, a first-order approximation of the
	/// geodesic distance. Computed on the factors without cancellation:
	/// X − Y = [U_x U_y] diag(σ_x, −σ_y) [V_x V_y]ᵀ, whose norm is that of the
	/// core R_u diag(σ_x, −σ_y) R_vᵀ. Cold path: allocates.
	fn distance(&self, x: &Self::Point, y: &Self::Point) -> T {
		let mut ws = self.create_workspace(x);
		let k = self.k;
		hcat(&x.u, &y.u, &mut ws.left);
		hcat(&x.v, &y.v, &mut ws.right);
		ws.left
			.qr(&mut ws.qu, &mut ws.ru, &mut ws.hu, &mut ws.scratch_u);
		ws.right
			.qr(&mut ws.qv, &mut ws.rv, &mut ws.hv, &mut ws.scratch_v);
		ws.block.fill(T::zero());
		for i in 0..k {
			*ws.block.get_mut(i, i) = x.s.get(i);
			*ws.block.get_mut(k + i, k + i) = -y.s.get(i);
		}
		ws.ru_block
			.gemm(T::one(), ws.ru.as_view(), ws.block.as_view(), T::zero());
		ws.core
			.gemm_bt(T::one(), ws.ru_block.as_view(), ws.rv.as_view(), T::zero());
		ws.core.norm()
	}

	#[inline]
	fn scale_tangent(&self, scalar: T, v: &mut Self::TangentVector) {
		v.m.scale_mut(scalar);
		v.up.scale_mut(scalar);
		v.vp.scale_mut(scalar);
	}

	#[inline]
	fn add_tangents(&self, v1: &mut Self::TangentVector, v2: &Self::TangentVector) {
		v1.m.add_assign(&v2.m);
		v1.up.add_assign(&v2.up);
		v1.vp.add_assign(&v2.vp);
	}

	#[inline]
	fn axpy_tangent(&self, alpha: T, x: &Self::TangentVector, y: &mut Self::TangentVector) {
		y.m.mat_axpy(alpha, &x.m, T::one());
		y.up.mat_axpy(alpha, &x.up, T::one());
		y.vp.mat_axpy(alpha, &x.vp, T::one());
	}

	fn copy_point(&self, dst: &mut Self::Point, src: &Self::Point) {
		dst.u.copy_from(&src.u);
		dst.s.copy_from(&src.s);
		dst.v.copy_from(&src.v);
	}

	fn copy_tangent(&self, dst: &mut Self::TangentVector, src: &Self::TangentVector) {
		dst.m.copy_from(&src.m);
		dst.up.copy_from(&src.up);
		dst.vp.copy_from(&src.vp);
	}

	fn allocate_point(&self) -> Self::Point {
		FixedRankPoint {
			u: B::Matrix::zeros(self.m, self.k),
			s: B::Vector::zeros(self.k),
			v: B::Matrix::zeros(self.n, self.k),
		}
	}

	fn allocate_tangent(&self) -> Self::TangentVector {
		FixedRankTangent {
			m: B::Matrix::zeros(self.k, self.k),
			up: B::Matrix::zeros(self.m, self.k),
			vp: B::Matrix::zeros(self.n, self.k),
		}
	}
}
