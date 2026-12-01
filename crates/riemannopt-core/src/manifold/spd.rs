//! # Symmetric positive definite matrices S⁺⁺(n), affine-invariant metric
//!
//! S⁺⁺(n) = {P ∈ ℝⁿˣⁿ : P = Pᵀ, P ≻ 0} is an open subset of the symmetric
//! matrices, so T_P S⁺⁺ = Sym(n). It carries the affine-invariant metric
//!
//! ```text
//! ⟨U, V⟩_P = tr(P⁻¹ U P⁻¹ V),
//! ```
//!
//! for which S⁺⁺(n) is complete with non-positive curvature, and which is
//! invariant under P ↦ APAᵀ for every invertible A.
//!
//! | Object | Formula |
//! |---|---|
//! | Dimension | n(n + 1)/2 |
//! | Projection | sym(Z) = (Z + Zᵀ)/2 |
//! | Riemannian gradient | P sym(G) P |
//! | Hessian | P sym(∇²f\[ξ\]) P + sym(ξ sym(G) P) |
//! | Retraction (second order) | R_P(V) = P + V + ½ V P⁻¹ V |
//! | Inverse retraction | P^{½} (P^{-½}(2Q − P)P^{-½})^{½} P^{½} − P |
//! | Vector transport | identity (every tangent space is Sym(n)) |
//! | Exponential map | P^{½} exp(P^{-½} V P^{-½}) P^{½} |
//! | Logarithm | P^{½} log(P^{-½} Q P^{-½}) P^{½} |
//! | Parallel transport | E V Eᵀ, E = (QP⁻¹)^{½} |
//! | Distance | ‖log(P^{-½} Q P^{-½})‖_F |
//!
//! References: Pennec, Fillard & Ayache, "A Riemannian framework for tensor
//! computing", IJCV (2006); Bhatia, *Positive Definite Matrices* (2007),
//! ch. 6; Jeuris, Vandebril & Vandereycken, "A survey and comparison of
//! contemporary algorithms for computing the matrix geometric mean", ETNA
//! (2012), for the retraction; Manopt's `sympositivedefinitefactory`.
//!
//! Operations that need a spectral function (inverse retraction, exp, log,
//! parallel transport, distance) call the backend's symmetric eigensolver,
//! which allocates; the metric, gradient, Hessian and retraction only need
//! Cholesky solves.

use num_traits::Float;
use std::fmt::{self, Debug};
use std::marker::PhantomData;

use crate::{
	linalg::{DecompositionOps, LinAlgBackend, MatrixOps, MatrixView, VectorOps, VectorView},
	manifold::{Manifold, Stiefel, utils},
	types::Scalar,
};

/// The manifold S⁺⁺(n) of symmetric positive definite matrices with the
/// affine-invariant metric.
#[derive(Clone)]
pub struct SPD<T: Scalar = f64, B: LinAlgBackend<T> = crate::linalg::DefaultBackend> {
	n: usize,
	_phantom: PhantomData<(T, B)>,
}

impl<T: Scalar, B: LinAlgBackend<T>> Debug for SPD<T, B> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "SPD S⁺⁺({})", self.n)
	}
}

/// Pre-allocated n×n buffers for SPD operations.
pub struct SPDWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	/// P^{½} of the loaded frame.
	sqrt: B::Matrix,
	/// P^{-½} of the loaded frame.
	inv_sqrt: B::Matrix,
	buf_a: B::Matrix,
	buf_b: B::Matrix,
	buf_c: B::Matrix,
	buf_d: B::Matrix,
	eigenvectors: B::Matrix,
	eigenvalues: B::Vector,
	eigen_scratch: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
	cholesky_scratch: <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
}

impl<T: Scalar, B: LinAlgBackend<T>> SPD<T, B> {
	/// Creates S⁺⁺(n).
	///
	/// # Panics
	///
	/// Panics if n = 0.
	pub fn new(n: usize) -> Self {
		assert!(n > 0, "SPD manifold requires n ≥ 1");
		Self {
			n,
			_phantom: PhantomData,
		}
	}

	/// Matrix size n.
	pub const fn matrix_dim(&self) -> usize {
		self.n
	}
}

impl<T, B> SPD<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// `out ← sym(z) = (z + zᵀ)/2`.
	fn sym_into(z: &B::Matrix, out: &mut B::Matrix) {
		let half = <T as Scalar>::from_f64(0.5);
		z.transpose_into(out);
		out.mat_axpy(half, z, half);
	}

	/// `out ← P⁻¹ rhs` by Cholesky.
	fn solve(
		point: &B::Matrix,
		rhs: &B::Matrix,
		out: &mut B::Matrix,
		scratch: &mut <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
	) {
		let solved = point.cholesky_solve(rhs, out, scratch);
		debug_assert!(solved, "SPD: point is not positive definite");
	}

	/// `out ← Q diag(f(λ)) Qᵀ` for the symmetric matrix `a = Q diag(λ) Qᵀ`,
	/// using `vecs`, `vals`, `scratch` and `decomposition` as buffers.
	fn spectral(
		a: &B::Matrix,
		f: impl FnMut(T) -> T,
		vals: &mut B::Vector,
		vecs: &mut B::Matrix,
		scratch: &mut B::Matrix,
		decomposition: &mut <B::Matrix as DecompositionOps<T>>::ScratchBuffer,
		out: &mut B::Matrix,
	) {
		a.symmetric_eigen(vals, vecs, decomposition);
		vals.map_mut(f);
		scratch.scale_columns(vecs, vals);
		out.gemm_bt(T::one(), scratch.as_view(), vecs.as_view(), T::zero());
		utils::symmetrize_in_place(out, a.nrows());
	}

	/// `out ← A M A` for symmetric A and M (a congruence), with `tmp` as
	/// scratch.
	fn congruence(a: &B::Matrix, m: &B::Matrix, tmp: &mut B::Matrix, out: &mut B::Matrix) {
		tmp.gemm(T::one(), a.as_view(), m.as_view(), T::zero());
		out.gemm(T::one(), tmp.as_view(), a.as_view(), T::zero());
		utils::symmetrize_in_place(out, a.nrows());
	}

	/// Loads the frame of P, i.e. P^{½} and P^{-½}, into `ws`, for the
	/// `*_in_frame` methods. Two symmetric eigendecompositions.
	pub fn load_frame(&self, point: &B::Matrix, ws: &mut SPDWorkspace<T, B>) {
		Self::spectral(
			point,
			Float::sqrt,
			&mut ws.eigenvalues,
			&mut ws.eigenvectors,
			&mut ws.buf_c,
			&mut ws.eigen_scratch,
			&mut ws.sqrt,
		);
		Self::spectral(
			point,
			|l| Float::sqrt(l).recip(),
			&mut ws.eigenvalues,
			&mut ws.eigenvectors,
			&mut ws.buf_c,
			&mut ws.eigen_scratch,
			&mut ws.inv_sqrt,
		);
	}

	/// `result ← P^{½} f(P^{-½} M P^{-½}) P^{½}`, the matrix function `f`
	/// applied in the frame of P loaded by [`load_frame`](Self::load_frame).
	fn apply_in_frame(
		m: &B::Matrix,
		f: impl FnMut(T) -> T,
		result: &mut B::Matrix,
		ws: &mut SPDWorkspace<T, B>,
	) {
		Self::congruence(&ws.inv_sqrt, m, &mut ws.buf_c, &mut ws.buf_d);
		Self::spectral(
			&ws.buf_d,
			f,
			&mut ws.eigenvalues,
			&mut ws.eigenvectors,
			&mut ws.buf_c,
			&mut ws.eigen_scratch,
			&mut ws.buf_a,
		);
		Self::congruence(&ws.sqrt, &ws.buf_a, &mut ws.buf_c, result);
	}

	/// `result ← Log_P(Q)`, with the frame of P loaded by
	/// [`load_frame`](Self::load_frame).
	pub fn log_in_frame(
		&self,
		other: &B::Matrix,
		result: &mut B::Matrix,
		ws: &mut SPDWorkspace<T, B>,
	) {
		Self::apply_in_frame(other, Float::ln, result, ws);
	}

	/// d²(P, Q) = Σᵢ log² μᵢ with μ the eigenvalues of P^{-½} Q P^{-½}, with
	/// the frame of P loaded by [`load_frame`](Self::load_frame).
	pub fn squared_distance_in_frame(&self, other: &B::Matrix, ws: &mut SPDWorkspace<T, B>) -> T {
		Self::congruence(&ws.inv_sqrt, other, &mut ws.buf_c, &mut ws.buf_d);
		ws.buf_d.symmetric_eigen(
			&mut ws.eigenvalues,
			&mut ws.eigenvectors,
			&mut ws.eigen_scratch,
		);
		VectorView::iter(&ws.eigenvalues)
			.map(|m| Float::powi(Float::ln(m), 2))
			.fold(T::zero(), |a, b| a + b)
	}

	/// Exponential map `result ← Exp_P(V) = P^{½} exp(P^{-½} V P^{-½}) P^{½}`.
	pub fn exp_map(
		&self,
		point: &B::Matrix,
		tangent: &B::Matrix,
		result: &mut B::Matrix,
		ws: &mut SPDWorkspace<T, B>,
	) {
		self.load_frame(point, ws);
		Self::apply_in_frame(tangent, Float::exp, result, ws);
	}

	/// Logarithm `result ← Log_P(Q) = P^{½} log(P^{-½} Q P^{-½}) P^{½}`.
	pub fn log_map(
		&self,
		point: &B::Matrix,
		other: &B::Matrix,
		result: &mut B::Matrix,
		ws: &mut SPDWorkspace<T, B>,
	) {
		self.load_frame(point, ws);
		self.log_in_frame(other, result, ws);
	}

	/// Parallel transport along the geodesic from P to Q:
	/// Γ(V) = E V Eᵀ with E = (QP⁻¹)^{½} = P^{½} (P^{-½} Q P^{-½})^{½} P^{-½}.
	pub fn parallel_transport(
		&self,
		from: &B::Matrix,
		to: &B::Matrix,
		vector: &B::Matrix,
		result: &mut B::Matrix,
		ws: &mut SPDWorkspace<T, B>,
	) {
		self.load_frame(from, ws);
		Self::congruence(&ws.inv_sqrt, to, &mut ws.buf_c, &mut ws.buf_d);
		Self::spectral(
			&ws.buf_d,
			Float::sqrt,
			&mut ws.eigenvalues,
			&mut ws.eigenvectors,
			&mut ws.buf_c,
			&mut ws.eigen_scratch,
			&mut ws.buf_a,
		);
		// E = P^{½} S^{½} P^{-½} in buf_d.
		ws.buf_c
			.gemm(T::one(), ws.sqrt.as_view(), ws.buf_a.as_view(), T::zero());
		ws.buf_d.gemm(
			T::one(),
			ws.buf_c.as_view(),
			ws.inv_sqrt.as_view(),
			T::zero(),
		);
		// result = E V Eᵀ
		ws.buf_c
			.gemm(T::one(), ws.buf_d.as_view(), vector.as_view(), T::zero());
		result.gemm_bt(T::one(), ws.buf_c.as_view(), ws.buf_d.as_view(), T::zero());
		utils::symmetrize_in_place(result, self.n);
	}
}

impl<T, B> Manifold<T> for SPD<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Point = B::Matrix;
	type TangentVector = B::Matrix;
	type Workspace = SPDWorkspace<T, B>;

	fn create_workspace(&self, _proto_point: &Self::Point) -> Self::Workspace {
		let n = self.n;
		SPDWorkspace {
			sqrt: B::Matrix::zeros(n, n),
			inv_sqrt: B::Matrix::zeros(n, n),
			buf_a: B::Matrix::zeros(n, n),
			buf_b: B::Matrix::zeros(n, n),
			buf_c: B::Matrix::zeros(n, n),
			buf_d: B::Matrix::zeros(n, n),
			eigenvectors: B::Matrix::zeros(n, n),
			eigenvalues: B::Vector::zeros(n),
			eigen_scratch: B::Matrix::create_eigen_scratch(n),
			cholesky_scratch: B::Matrix::create_cholesky_scratch(n, n),
		}
	}

	fn name(&self) -> &'static str {
		"SPD"
	}

	fn dimension(&self) -> usize {
		self.n * (self.n + 1) / 2
	}

	/// Symmetric up to `tol` (relative to ‖P‖_F) with a positive smallest
	/// eigenvalue. Cold path: allocates.
	fn is_point_on_manifold(&self, point: &Self::Point, tol: T) -> bool {
		if point.nrows() != self.n || point.ncols() != self.n {
			return false;
		}
		let mut skew = point.clone();
		skew.add_transpose_of(-T::one(), point);
		if skew.norm() > tol * point.norm().max(T::one()) {
			return false;
		}
		let mut vals = B::Vector::zeros(self.n);
		let mut vecs = B::Matrix::zeros(self.n, self.n);
		point.symmetric_eigen(
			&mut vals,
			&mut vecs,
			&mut B::Matrix::create_eigen_scratch(self.n),
		);
		vals.get(0) > T::zero()
	}

	/// Symmetric up to `tol`.
	fn is_vector_in_tangent_space(
		&self,
		_point: &Self::Point,
		vector: &Self::TangentVector,
		tol: T,
	) -> bool {
		if vector.nrows() != self.n || vector.ncols() != self.n {
			return false;
		}
		let mut skew = vector.clone();
		skew.add_transpose_of(-T::one(), vector);
		skew.norm() <= tol
	}

	/// Nearest SPD matrix in Frobenius norm (Higham, 1988): symmetrise and
	/// raise the eigenvalues to ε·max(1, λ_max). Cold path: allocates.
	fn project_point(&self, point: &Self::Point, result: &mut Self::Point) {
		let mut ws = self.create_workspace(point);
		Self::sym_into(point, &mut ws.buf_d);
		ws.buf_d.symmetric_eigen(
			&mut ws.eigenvalues,
			&mut ws.eigenvectors,
			&mut ws.eigen_scratch,
		);
		let floor = T::EPSILON * ws.eigenvalues.get(self.n - 1).max(T::one());
		ws.eigenvalues.map_mut(|l| l.max(floor));
		ws.buf_a.scale_columns(&ws.eigenvectors, &ws.eigenvalues);
		result.gemm_bt(
			T::one(),
			ws.buf_a.as_view(),
			ws.eigenvectors.as_view(),
			T::zero(),
		);
		utils::symmetrize_in_place(result, self.n);
	}

	/// sym(Z) = (Z + Zᵀ)/2, the orthogonal projection onto Sym(n) for the
	/// affine-invariant metric as well.
	#[inline]
	fn project_tangent(
		&self,
		_point: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut Self::Workspace,
	) {
		Self::sym_into(vector, result);
	}

	/// ⟨U, V⟩_P = tr(P⁻¹U P⁻¹V) = ⟨(P⁻¹U)ᵀ, P⁻¹V⟩_F.
	#[inline]
	fn inner_product(
		&self,
		point: &Self::Point,
		u: &Self::TangentVector,
		v: &Self::TangentVector,
		ws: &mut Self::Workspace,
	) -> T {
		Self::solve(point, u, &mut ws.buf_a, &mut ws.cholesky_scratch);
		Self::solve(point, v, &mut ws.buf_b, &mut ws.cholesky_scratch);
		ws.buf_a.transpose_into(&mut ws.buf_c);
		ws.buf_c.frobenius_dot(&ws.buf_b)
	}

	/// Second-order retraction R_P(V) = P + V + ½ V P⁻¹ V
	/// = ½ P + ½ (P + V) P⁻¹ (P + V) ≻ 0.
	#[inline]
	fn retract(
		&self,
		point: &Self::Point,
		tangent: &Self::TangentVector,
		result: &mut Self::Point,
		ws: &mut Self::Workspace,
	) {
		Self::solve(point, tangent, &mut ws.buf_a, &mut ws.cholesky_scratch);
		result.copy_from(point);
		result.add_assign(tangent);
		result.gemm(
			<T as Scalar>::from_f64(0.5),
			tangent.as_view(),
			ws.buf_a.as_view(),
			T::one(),
		);
		utils::symmetrize_in_place(result, self.n);
	}

	/// Exact inverse of [`retract`](Self::retract), for Q in its image with
	/// P + V ≻ 0.
	///
	/// With W = P^{-½}(P + V)P^{-½} = I + P^{-½}VP^{-½}, the retraction gives
	/// P^{-½}(2Q − P)P^{-½} = W², and W ≻ 0 is its principal square root:
	/// V = P^{½} W P^{½} − P.
	fn inverse_retract(
		&self,
		point: &Self::Point,
		other: &Self::Point,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		// result = 2Q − P
		result.copy_from(point);
		result.mat_axpy(<T as Scalar>::from_f64(2.0), other, -T::one());
		self.load_frame(point, ws);
		ws.buf_b.copy_from(result);
		Self::congruence(&ws.inv_sqrt, &ws.buf_b, &mut ws.buf_c, &mut ws.buf_d);
		Self::spectral(
			&ws.buf_d,
			|l| Float::sqrt(l.max(T::zero())),
			&mut ws.eigenvalues,
			&mut ws.eigenvectors,
			&mut ws.buf_c,
			&mut ws.eigen_scratch,
			&mut ws.buf_a,
		);
		Self::congruence(&ws.sqrt, &ws.buf_a, &mut ws.buf_c, result);
		result.sub_assign(point);
	}

	/// grad f(P) = P sym(G) P.
	#[inline]
	fn euclidean_to_riemannian_gradient(
		&self,
		point: &Self::Point,
		egrad: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		Self::sym_into(egrad, &mut ws.buf_d);
		Self::congruence(point, &ws.buf_d, &mut ws.buf_c, result);
	}

	/// Hess f(P)\[ξ\] = P sym(∇²f\[ξ\]) P + sym(ξ sym(G) P).
	#[inline]
	fn euclidean_to_riemannian_hessian(
		&self,
		point: &Self::Point,
		euclidean_grad: &Self::TangentVector,
		euclidean_hvp: &Self::TangentVector,
		tangent_vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		ws: &mut Self::Workspace,
	) {
		Self::sym_into(euclidean_hvp, &mut ws.buf_d);
		Self::congruence(point, &ws.buf_d, &mut ws.buf_c, result);
		// buf_a = ξ sym(G) P
		Self::sym_into(euclidean_grad, &mut ws.buf_d);
		ws.buf_c.gemm(
			T::one(),
			tangent_vector.as_view(),
			ws.buf_d.as_view(),
			T::zero(),
		);
		ws.buf_a
			.gemm(T::one(), ws.buf_c.as_view(), point.as_view(), T::zero());
		// result += sym(buf_a)
		let half = <T as Scalar>::from_f64(0.5);
		result.mat_axpy(half, &ws.buf_a, T::one());
		result.add_transpose_of(half, &ws.buf_a);
	}

	/// Identity: every tangent space is Sym(n), so this is a valid (and
	/// free) vector transport, though not the parallel transport (see
	/// [`SPD::parallel_transport`]).
	#[inline]
	fn vector_transport(
		&self,
		_from: &Self::Point,
		_to: &Self::Point,
		vector: &Self::TangentVector,
		result: &mut Self::TangentVector,
		_ws: &mut Self::Workspace,
	) {
		result.copy_from(vector);
	}

	/// Q diag(eᵍ) Qᵀ with Q Haar-distributed and g ~ N(0, ¼) entry-wise:
	/// log-normal eigenvalues around 1.
	fn random_point<R: rand::Rng + ?Sized>(&self, rng: &mut R, result: &mut Self::Point) {
		let mut ws = self.create_workspace(result);
		Stiefel::<T, B>::new(self.n, self.n).random_point(rng, &mut ws.eigenvectors);
		utils::fill_normal_vector(&mut ws.eigenvalues, rng);
		ws.eigenvalues
			.map_mut(|g| Float::exp(<T as Scalar>::from_f64(0.5) * g));
		ws.buf_a.scale_columns(&ws.eigenvectors, &ws.eigenvalues);
		result.gemm_bt(
			T::one(),
			ws.buf_a.as_view(),
			ws.eigenvectors.as_view(),
			T::zero(),
		);
		utils::symmetrize_in_place(result, self.n);
	}

	/// Symmetric Gaussian matrix normalised in the affine-invariant metric.
	fn random_tangent<R: rand::Rng + ?Sized>(
		&self,
		point: &Self::Point,
		rng: &mut R,
		result: &mut Self::TangentVector,
	) {
		let mut ws = self.create_workspace(point);
		utils::fill_normal_matrix(&mut ws.buf_d, rng);
		Self::sym_into(&ws.buf_d, result);
		let norm = self.norm(point, result, &mut ws);
		result.scale_mut(norm.recip());
	}

	/// Geodesic distance ‖log(P^{-½} Q P^{-½})‖_F = (Σᵢ log² μᵢ)^{½}, with μ
	/// the eigenvalues of P⁻¹Q. Cold path: allocates.
	fn distance(&self, x: &Self::Point, y: &Self::Point) -> T {
		let mut ws = self.create_workspace(x);
		self.load_frame(x, &mut ws);
		Float::sqrt(self.squared_distance_in_frame(y, &mut ws))
	}

	#[inline]
	fn scale_tangent(&self, scalar: T, v: &mut Self::TangentVector) {
		v.scale_mut(scalar);
	}

	#[inline]
	fn add_tangents(&self, v1: &mut Self::TangentVector, v2: &Self::TangentVector) {
		v1.add_assign(v2);
	}

	#[inline]
	fn axpy_tangent(&self, alpha: T, x: &Self::TangentVector, y: &mut Self::TangentVector) {
		y.mat_axpy(alpha, x, T::one());
	}

	#[inline]
	fn copy_point(&self, dst: &mut Self::Point, src: &Self::Point) {
		dst.copy_from(src);
	}

	#[inline]
	fn copy_tangent(&self, dst: &mut Self::TangentVector, src: &Self::TangentVector) {
		dst.copy_from(src);
	}

	fn allocate_point(&self) -> Self::Point {
		B::Matrix::zeros(self.n, self.n)
	}

	fn allocate_tangent(&self) -> Self::TangentVector {
		B::Matrix::zeros(self.n, self.n)
	}
}
