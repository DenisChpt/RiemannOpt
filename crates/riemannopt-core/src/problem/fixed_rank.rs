//! Optimization problems on the fixed-rank manifold M_k(m, n).
//!
//! Both problems express their Euclidean gradient G and Hessian ∇²f\[Z\]
//! through their products with the factors of the current point, which
//! [`FixedRank::project_from_products`] and
//! [`FixedRank::hessian_from_products`] turn into Riemannian quantities.
//!
//! # Problems
//!
//! - [`MatrixCompletion`]: low-rank completion from observed entries.
//! - [`MatrixSensing`]: low-rank recovery from linear measurements.

use std::marker::PhantomData;

use num_traits::Float;

use crate::{
	linalg::{LinAlgBackend, MatrixOps, MatrixView},
	manifold::{
		FixedRank,
		fixed_rank::{FixedRankPoint, FixedRankTangent, FixedRankWorkspace},
	},
	problem::Problem,
	types::Scalar,
};

// ════════════════════════════════════════════════════════════════════════════
//  Matrix completion
// ════════════════════════════════════════════════════════════════════════════

/// Low-rank matrix completion (Vandereycken, 2013):
///
/// ```text
/// f(X) = ½ Σ_{(i,j) ∈ Ω} (X_ij − A_ij)²,   ∇f(X) = P_Ω(X − A),   ∇²f(X)[Z] = P_Ω(Z).
/// ```
///
/// Every product with the sparse P_Ω(·) costs O(|Ω| k): nothing of size m×n
/// is formed.
#[derive(Debug, Clone)]
pub struct MatrixCompletion<T: Scalar, B: LinAlgBackend<T>> {
	/// Row index of each observed entry.
	pub rows: Vec<usize>,
	/// Column index of each observed entry.
	pub cols: Vec<usize>,
	/// Value A_ij of each observed entry.
	pub values: Vec<T>,
	_phantom: PhantomData<B>,
}

impl<T: Scalar, B: LinAlgBackend<T>> MatrixCompletion<T, B> {
	/// Creates the problem from the observed entries (rows\[t\], cols\[t\]) =
	/// values\[t\].
	///
	/// # Panics
	///
	/// Panics if the three lists have different lengths.
	pub fn new(rows: Vec<usize>, cols: Vec<usize>, values: Vec<T>) -> Self {
		assert!(
			rows.len() == cols.len() && cols.len() == values.len(),
			"MatrixCompletion: one row, column and value per observed entry"
		);
		Self {
			rows,
			cols,
			values,
			_phantom: PhantomData,
		}
	}

	/// Σ_l a\[i,l\] b\[j,l\], the (i, j) entry of a·bᵀ.
	#[inline]
	fn row_dot(a: &B::Matrix, i: usize, b: &B::Matrix, j: usize) -> T {
		(0..a.ncols()).fold(T::zero(), |acc, l| acc + a.get(i, l) * b.get(j, l))
	}

	/// `out[i,:] += w · src[j,:]` for every observed (i, j) with weight w.
	fn sparse_product(&self, weights: &[T], src: &B::Matrix, out: &mut B::Matrix, transpose: bool) {
		out.fill(T::zero());
		for ((&i, &j), &w) in self.rows.iter().zip(&self.cols).zip(weights) {
			let (dst_row, src_row) = if transpose { (j, i) } else { (i, j) };
			for l in 0..src.ncols() {
				*out.get_mut(dst_row, l) += w * src.get(src_row, l);
			}
		}
	}

	/// Residuals X_ij − A_ij into `ws.residuals`, with U diag(σ) in `ws.us`.
	fn residuals(&self, point: &FixedRankPoint<T, B>, ws: &mut MatrixCompletionWorkspace<T, B>) {
		ws.us.scale_columns(&point.u, &point.s);
		for (t, ((&i, &j), &a)) in self
			.rows
			.iter()
			.zip(&self.cols)
			.zip(&self.values)
			.enumerate()
		{
			ws.residuals[t] = Self::row_dot(&ws.us, i, &point.v, j) - a;
		}
	}
}

/// Workspace for [`MatrixCompletion`].
pub struct MatrixCompletionWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	residuals: Vec<T>,
	ambient: Vec<T>,
	us: B::Matrix,
	left: B::Matrix,
	gv: B::Matrix,
	gtu: B::Matrix,
	gvp: B::Matrix,
	gtup: B::Matrix,
}

impl<T, B> Problem<T, FixedRank<T, B>> for MatrixCompletion<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Workspace = MatrixCompletionWorkspace<T, B>;

	fn create_workspace(
		&self,
		manifold: &FixedRank<T, B>,
		_proto: &FixedRankPoint<T, B>,
	) -> Self::Workspace {
		let (m, n, k) = manifold.matrix_dimensions();
		let count = self.values.len();
		MatrixCompletionWorkspace {
			residuals: vec![T::zero(); count],
			ambient: vec![T::zero(); count],
			us: B::Matrix::zeros(m, k),
			left: B::Matrix::zeros(m, k),
			gv: B::Matrix::zeros(m, k),
			gtu: B::Matrix::zeros(n, k),
			gvp: B::Matrix::zeros(m, k),
			gtup: B::Matrix::zeros(n, k),
		}
	}

	fn cost(
		&self,
		point: &FixedRankPoint<T, B>,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut FixedRankWorkspace<T, B>,
	) -> T {
		self.residuals(point, ws);
		<T as Scalar>::from_f64(0.5) * ws.residuals.iter().fold(T::zero(), |acc, &r| acc + r * r)
	}

	fn riemannian_gradient(
		&self,
		manifold: &FixedRank<T, B>,
		point: &FixedRankPoint<T, B>,
		result: &mut FixedRankTangent<T, B>,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut FixedRankWorkspace<T, B>,
	) {
		self.residuals(point, ws);
		self.sparse_product(&ws.residuals, &point.v, &mut ws.gv, false);
		self.sparse_product(&ws.residuals, &point.u, &mut ws.gtu, true);
		manifold.project_from_products(point, &ws.gv, &ws.gtu, result);
	}

	fn riemannian_hessian_vector_product(
		&self,
		manifold: &FixedRank<T, B>,
		point: &FixedRankPoint<T, B>,
		vector: &FixedRankTangent<T, B>,
		result: &mut FixedRankTangent<T, B>,
		ws: &mut Self::Workspace,
		manifold_ws: &mut FixedRankWorkspace<T, B>,
	) {
		// Z_ij = (UM + U_p)[i,:]·V[j,:] + U[i,:]·V_p[j,:] on Ω.
		ws.left.copy_from(&vector.up);
		ws.left
			.gemm(T::one(), point.u.as_view(), vector.m.as_view(), T::one());
		for (t, (&i, &j)) in self.rows.iter().zip(&self.cols).enumerate() {
			ws.ambient[t] =
				Self::row_dot(&ws.left, i, &point.v, j) + Self::row_dot(&point.u, i, &vector.vp, j);
		}
		// P_Ω(Z)·V and P_Ω(Z)ᵀ·U into gv, gtu.
		self.sparse_product(&ws.ambient, &point.v, &mut ws.gv, false);
		self.sparse_product(&ws.ambient, &point.u, &mut ws.gtu, true);
		// G·V_p and Gᵀ·U_p, G = P_Ω(X − A).
		self.residuals(point, ws);
		self.sparse_product(&ws.residuals, &vector.vp, &mut ws.gvp, false);
		self.sparse_product(&ws.residuals, &vector.up, &mut ws.gtup, true);
		manifold.hessian_from_products(
			point,
			&ws.gv,
			&ws.gtu,
			&ws.gvp,
			&ws.gtup,
			result,
			manifold_ws,
		);
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Matrix sensing
// ════════════════════════════════════════════════════════════════════════════

/// Low-rank matrix sensing from linear measurements bᵢ = ⟨Aᵢ, X*⟩:
///
/// ```text
/// f(X) = ½ Σᵢ (⟨Aᵢ, X⟩ − bᵢ)²,   ∇f(X) = Σᵢ rᵢ Aᵢ,   ∇²f(X)[Z] = Σᵢ ⟨Aᵢ, Z⟩ Aᵢ.
/// ```
#[derive(Debug, Clone)]
pub struct MatrixSensing<T: Scalar, B: LinAlgBackend<T>> {
	/// Measurement matrices Aᵢ (m×n).
	pub measurements: Vec<B::Matrix>,
	/// Observations bᵢ.
	pub observations: Vec<T>,
}

impl<T: Scalar, B: LinAlgBackend<T>> MatrixSensing<T, B> {
	/// Creates the problem.
	///
	/// # Panics
	///
	/// Panics if the counts of measurements and observations differ.
	pub fn new(measurements: Vec<B::Matrix>, observations: Vec<T>) -> Self {
		assert_eq!(
			measurements.len(),
			observations.len(),
			"MatrixSensing: one observation per measurement"
		);
		Self {
			measurements,
			observations,
		}
	}
}

/// Workspace for [`MatrixSensing`].
pub struct MatrixSensingWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	residuals: Vec<T>,
	us: B::Matrix,
	left: B::Matrix,
	av: B::Matrix,
	atu: B::Matrix,
	g: B::Matrix,
	h: B::Matrix,
	gv: B::Matrix,
	gtu: B::Matrix,
	gvp: B::Matrix,
	gtup: B::Matrix,
	_phantom: PhantomData<T>,
}

impl<T, B> MatrixSensing<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// Residuals ⟨Aᵢ, X⟩ − bᵢ, with ⟨Aᵢ, X⟩ = ⟨AᵢV, U diag(σ)⟩, and
	/// G = Σ rᵢAᵢ into `ws.g`.
	fn residuals(&self, point: &FixedRankPoint<T, B>, ws: &mut MatrixSensingWorkspace<T, B>) {
		ws.us.scale_columns(&point.u, &point.s);
		ws.g.fill(T::zero());
		for (t, (a, &b)) in self.measurements.iter().zip(&self.observations).enumerate() {
			ws.av
				.gemm(T::one(), a.as_view(), point.v.as_view(), T::zero());
			let r = ws.av.frobenius_dot(&ws.us) - b;
			ws.residuals[t] = r;
			ws.g.mat_axpy(r, a, T::one());
		}
	}
}

impl<T, B> Problem<T, FixedRank<T, B>> for MatrixSensing<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Workspace = MatrixSensingWorkspace<T, B>;

	fn create_workspace(
		&self,
		manifold: &FixedRank<T, B>,
		_proto: &FixedRankPoint<T, B>,
	) -> Self::Workspace {
		let (m, n, k) = manifold.matrix_dimensions();
		MatrixSensingWorkspace {
			residuals: vec![T::zero(); self.observations.len()],
			us: B::Matrix::zeros(m, k),
			left: B::Matrix::zeros(m, k),
			av: B::Matrix::zeros(m, k),
			atu: B::Matrix::zeros(n, k),
			g: B::Matrix::zeros(m, n),
			h: B::Matrix::zeros(m, n),
			gv: B::Matrix::zeros(m, k),
			gtu: B::Matrix::zeros(n, k),
			gvp: B::Matrix::zeros(m, k),
			gtup: B::Matrix::zeros(n, k),
			_phantom: PhantomData,
		}
	}

	fn cost(
		&self,
		point: &FixedRankPoint<T, B>,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut FixedRankWorkspace<T, B>,
	) -> T {
		self.residuals(point, ws);
		<T as Scalar>::from_f64(0.5) * ws.residuals.iter().fold(T::zero(), |acc, &r| acc + r * r)
	}

	fn riemannian_gradient(
		&self,
		manifold: &FixedRank<T, B>,
		point: &FixedRankPoint<T, B>,
		result: &mut FixedRankTangent<T, B>,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut FixedRankWorkspace<T, B>,
	) {
		self.residuals(point, ws);
		ws.gv
			.gemm(T::one(), ws.g.as_view(), point.v.as_view(), T::zero());
		ws.gtu
			.gemm_at(T::one(), ws.g.as_view(), point.u.as_view(), T::zero());
		manifold.project_from_products(point, &ws.gv, &ws.gtu, result);
	}

	fn riemannian_hessian_vector_product(
		&self,
		manifold: &FixedRank<T, B>,
		point: &FixedRankPoint<T, B>,
		vector: &FixedRankTangent<T, B>,
		result: &mut FixedRankTangent<T, B>,
		ws: &mut Self::Workspace,
		manifold_ws: &mut FixedRankWorkspace<T, B>,
	) {
		// ⟨Aᵢ, Z⟩ = ⟨AᵢV, UM + U_p⟩ + ⟨AᵢᵀU, V_p⟩, H = Σ ⟨Aᵢ, Z⟩ Aᵢ.
		ws.left.copy_from(&vector.up);
		ws.left
			.gemm(T::one(), point.u.as_view(), vector.m.as_view(), T::one());
		ws.h.fill(T::zero());
		for a in &self.measurements {
			ws.av
				.gemm(T::one(), a.as_view(), point.v.as_view(), T::zero());
			ws.atu
				.gemm_at(T::one(), a.as_view(), point.u.as_view(), T::zero());
			let c = ws.av.frobenius_dot(&ws.left) + ws.atu.frobenius_dot(&vector.vp);
			ws.h.mat_axpy(c, a, T::one());
		}
		ws.gv
			.gemm(T::one(), ws.h.as_view(), point.v.as_view(), T::zero());
		ws.gtu
			.gemm_at(T::one(), ws.h.as_view(), point.u.as_view(), T::zero());
		self.residuals(point, ws);
		ws.gvp
			.gemm(T::one(), ws.g.as_view(), vector.vp.as_view(), T::zero());
		ws.gtup
			.gemm_at(T::one(), ws.g.as_view(), vector.up.as_view(), T::zero());
		manifold.hessian_from_products(
			point,
			&ws.gv,
			&ws.gtu,
			&ws.gvp,
			&ws.gtup,
			result,
			manifold_ws,
		);
	}
}
