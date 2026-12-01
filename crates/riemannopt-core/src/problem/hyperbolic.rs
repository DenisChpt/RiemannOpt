//! Optimization problems on hyperbolic space (Poincaré ball model).
//!
//! Both problems are defined with the geometry of the [`Hyperbolic`]
//! manifold they are solved on (its curvature in particular).
//!
//! # Problems
//!
//! - [`PoincareEmbedding`]: placement of one node of a hierarchy
//!   (Nickel & Kiela, 2017).
//! - [`HyperbolicLogisticRegression`]: binary logistic regression with a
//!   hyperbolic hyperplane (Ganea, Bécigneul & Hofmann, 2018).

use num_traits::Float;

use super::finite_difference::{FiniteDifferenceHessian, FiniteDifferenceWorkspace};
use crate::{
	linalg::{LinAlgBackend, RealScalar, VectorOps, VectorView},
	manifold::{Hyperbolic, Manifold},
	problem::Problem,
	types::Scalar,
};

// ════════════════════════════════════════════════════════════════════════════
//  Poincaré embedding
// ════════════════════════════════════════════════════════════════════════════

/// Position of one node u of a Poincaré embedding, the others being fixed
/// (Nickel & Kiela, "Poincaré embeddings for learning hierarchical
/// representations", NeurIPS 2017):
///
/// ```text
/// f(u) = Σ_{v ∈ P} −log( e^{−d(u,v)} / (e^{−d(u,v)} + Σ_{w ∈ N} e^{−d(u,w)}) ),
/// ```
///
/// a softmax ranking loss that pulls u towards its neighbours P and pushes
/// it away from the negative samples N.
#[derive(Debug, Clone)]
pub struct PoincareEmbedding<T: Scalar, B: LinAlgBackend<T>> {
	/// The hyperbolic space of the embedding.
	pub space: Hyperbolic<T, B>,
	/// Embeddings of the neighbours P.
	pub positives: Vec<B::Vector>,
	/// Embeddings of the negative samples N.
	pub negatives: Vec<B::Vector>,
}

impl<T: Scalar, B: LinAlgBackend<T>> PoincareEmbedding<T, B> {
	/// Creates the problem.
	///
	/// # Panics
	///
	/// Panics if there is no positive sample.
	pub fn new(
		space: Hyperbolic<T, B>,
		positives: Vec<B::Vector>,
		negatives: Vec<B::Vector>,
	) -> Self {
		assert!(
			!positives.is_empty(),
			"PoincareEmbedding needs at least one neighbour"
		);
		Self {
			space,
			positives,
			negatives,
		}
	}
}

/// Workspace for [`PoincareEmbedding`].
pub struct PoincareWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	egrad: B::Vector,
	dist_grad: B::Vector,
	/// d(u, w) for every negative sample w.
	negative_distances: Vec<T>,
}

impl<T, B> PoincareEmbedding<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// log(e^{−d_v} + Σ_w e^{−d_w}), shifted by the largest exponent.
	fn log_partition(d_v: T, negatives: &[T]) -> T {
		let shift = negatives.iter().fold(-d_v, |m, &d| m.max(-d));
		let sum = negatives
			.iter()
			.fold(Float::exp(-d_v - shift), |s, &d| s + Float::exp(-d - shift));
		shift + Float::ln(sum)
	}
}

impl<T, B> Problem<T, Hyperbolic<T, B>> for PoincareEmbedding<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Workspace = FiniteDifferenceWorkspace<PoincareWorkspace<T, B>, T, Hyperbolic<T, B>>;

	fn create_workspace(
		&self,
		manifold: &Hyperbolic<T, B>,
		proto_point: &B::Vector,
	) -> Self::Workspace {
		let n = VectorView::len(proto_point);
		FiniteDifferenceWorkspace {
			problem: PoincareWorkspace {
				egrad: B::Vector::zeros(n),
				dist_grad: B::Vector::zeros(n),
				negative_distances: vec![T::zero(); self.negatives.len()],
			},
			hessian: FiniteDifferenceHessian::new(manifold),
		}
	}

	fn cost(&self, point: &B::Vector, ws: &mut Self::Workspace, _manifold_ws: &mut B::Vector) -> T {
		self.evaluate(point, &mut ws.problem, false)
	}

	fn riemannian_gradient(
		&self,
		manifold: &Hyperbolic<T, B>,
		point: &B::Vector,
		result: &mut B::Vector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut B::Vector,
	) {
		let _ = self.cost_and_gradient(manifold, point, result, ws, manifold_ws);
	}

	/// With pᵥ = e^{−dᵥ}/Zᵥ and p_w = e^{−d_w}/Zᵥ the softmax weights,
	/// ∇f = Σᵥ ((1 − pᵥ)∇dᵥ − Σ_w p_w ∇d_w).
	fn cost_and_gradient(
		&self,
		manifold: &Hyperbolic<T, B>,
		point: &B::Vector,
		gradient: &mut B::Vector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut B::Vector,
	) -> T {
		debug_assert_eq!(
			manifold.curvature(),
			self.space.curvature(),
			"solved on another space"
		);
		let cost = self.evaluate(point, &mut ws.problem, true);
		manifold.euclidean_to_riemannian_gradient(point, &ws.problem.egrad, gradient, manifold_ws);
		cost
	}

	/// By central differences of the gradient.
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &Hyperbolic<T, B>,
		point: &B::Vector,
		vector: &B::Vector,
		result: &mut B::Vector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut B::Vector,
	) {
		let FiniteDifferenceWorkspace { problem, hessian } = ws;
		hessian.apply(manifold, point, vector, result, manifold_ws, |x, g, mws| {
			self.evaluate(x, problem, true);
			manifold.euclidean_to_riemannian_gradient(x, &problem.egrad, g, mws);
		});
	}
}

impl<T, B> PoincareEmbedding<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// Cost, and if requested its Euclidean gradient in `ws.egrad`.
	fn evaluate(
		&self,
		point: &B::Vector,
		ws: &mut PoincareWorkspace<T, B>,
		with_gradient: bool,
	) -> T {
		let space = &self.space;
		for (d, w) in ws.negative_distances.iter_mut().zip(&self.negatives) {
			*d = space.distance(point, w);
		}
		ws.egrad.fill(T::zero());
		let mut cost = T::zero();
		for v in &self.positives {
			let d_v = space.distance(point, v);
			let log_z = Self::log_partition(d_v, &ws.negative_distances);
			cost += d_v + log_z;
			if with_gradient {
				space.distance_euclidean_gradient(point, v, &mut ws.dist_grad);
				ws.egrad
					.axpy(T::one() - Float::exp(-d_v - log_z), &ws.dist_grad, T::one());
				for (&d_w, w) in ws.negative_distances.iter().zip(&self.negatives) {
					space.distance_euclidean_gradient(point, w, &mut ws.dist_grad);
					ws.egrad
						.axpy(-Float::exp(-d_w - log_z), &ws.dist_grad, T::one());
				}
			}
		}
		cost
	}
}

// ════════════════════════════════════════════════════════════════════════════
//  Hyperbolic logistic regression
// ════════════════════════════════════════════════════════════════════════════

/// Binary logistic regression with a hyperbolic hyperplane through p ∈ 𝔹ⁿ_c
/// (Ganea, Bécigneul & Hofmann, "Hyperbolic neural networks", NeurIPS 2018,
/// §3.1), the offset p being the optimisation variable:
///
/// ```text
/// f(p) = (1/m) Σᵢ log(1 + exp(−yᵢ ζ(p; xᵢ))) + (λ/2) d(0, p)²,
/// ζ(p; x) = (2‖a‖/√c) asinh( 2√c ⟨w, â⟩ / (1 − c‖w‖²) ),   w = (−p) ⊕ x,
/// ```
///
/// with labels yᵢ ∈ {−1, +1}, â = a/‖a‖, and the normal parametrised at the
/// origin as in the paper (a_p = (λ₀/λ_p) a, so λ_p‖a_p‖ = 2‖a‖). ζ is the
/// signed hyperbolic distance of x to the hyperplane, scaled by ‖a‖.
#[derive(Debug, Clone)]
pub struct HyperbolicLogisticRegression<T: Scalar, B: LinAlgBackend<T>> {
	/// The hyperbolic space of the data.
	pub space: Hyperbolic<T, B>,
	/// Samples xᵢ, inside the ball.
	pub data: Vec<B::Vector>,
	/// Labels yᵢ ∈ {−1, +1}.
	pub labels: Vec<T>,
	/// Normal a of the hyperplane, at the origin.
	pub normal: B::Vector,
	/// Weight λ ≥ 0 of the regulariser.
	pub lambda: T,
}

impl<T: Scalar, B: LinAlgBackend<T>> HyperbolicLogisticRegression<T, B> {
	/// Creates the problem.
	///
	/// # Panics
	///
	/// Panics if the data and label counts differ, or if `normal` is zero.
	pub fn new(
		space: Hyperbolic<T, B>,
		data: Vec<B::Vector>,
		labels: Vec<T>,
		normal: B::Vector,
		lambda: T,
	) -> Self {
		assert_eq!(data.len(), labels.len(), "one label per sample");
		assert!(
			normal.norm() > T::zero(),
			"the hyperplane normal must be non-zero"
		);
		Self {
			space,
			data,
			labels,
			normal,
			lambda,
		}
	}
}

/// Workspace for [`HyperbolicLogisticRegression`].
pub struct HyperbolicLRWorkspace<T: Scalar, B: LinAlgBackend<T>> {
	egrad: B::Vector,
	neg_p: B::Vector,
	w: B::Vector,
	grad_w: B::Vector,
	_phantom: std::marker::PhantomData<T>,
}

#[inline]
fn softplus<T: Scalar>(t: T) -> T {
	t.max(T::zero()) + (-t.abs()).exp().ln_1p()
}

#[inline]
fn sigmoid<T: Scalar>(t: T) -> T {
	if t >= T::zero() {
		T::one() / (T::one() + (-t).exp())
	} else {
		let e = t.exp();
		e / (T::one() + e)
	}
}

impl<T, B> HyperbolicLogisticRegression<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	/// ζ(p; x), leaving w = (−p) ⊕ x in `ws.w`, and, if `grad` is set,
	/// adding `weight · ∇_p ζ` to `ws.egrad`.
	fn logit(
		&self,
		c: T,
		x: &B::Vector,
		ws: &mut HyperbolicLRWorkspace<T, B>,
		weight: Option<T>,
	) -> T {
		let two = <T as Scalar>::from_f64(2.0);
		let sqrt_c = Float::sqrt(c);
		let a_norm = self.normal.norm();
		self.space.mobius_add(&ws.neg_p, x, &mut ws.w);
		let wa = ws.w.dot(&self.normal) / a_norm;
		let denom = T::one() - c * ws.w.norm_squared();
		let s = two * sqrt_c * wa / denom;
		let zeta = two * a_norm / sqrt_c * Float::asinh(s);
		if let Some(weight) = weight {
			// ∇_w s = (2√c/(1 − c‖w‖²)) (â + (2c⟨w,â⟩/(1 − c‖w‖²)) w)
			ws.grad_w.copy_from(&self.normal);
			ws.grad_w.scale_mut(a_norm.recip());
			ws.grad_w.axpy(two * c * wa / denom, &ws.w, T::one());
			ws.grad_w.scale_mut(two * sqrt_c / denom);
			// ∂ζ/∂s
			let dz_ds = two * a_norm / sqrt_c / Float::sqrt(T::one() + s * s);
			// ∇_p = −Jᵀ_u ∇_w with u = −p and, for g = ∇_w s,
			// Jᵀ_u g = (A g + 2c⟨g,u⟩ x − 2c⟨g,x⟩ u − 2c⟨g,w⟩ (x + c‖x‖² u)) / D,
			// A = 1 + 2c⟨u,x⟩ + c‖x‖², D = 1 + 2c⟨u,x⟩ + c²‖u‖²‖x‖².
			let u = &ws.neg_p;
			let (ux, x2, u2) = (u.dot(x), x.norm_squared(), u.norm_squared());
			let a = T::one() + two * c * ux + c * x2;
			let d = T::one() + two * c * ux + c * c * u2 * x2;
			let (gu, gx, gw) = (ws.grad_w.dot(u), ws.grad_w.dot(x), ws.grad_w.dot(&ws.w));
			let k = -weight * dz_ds / d;
			ws.egrad.axpy(k * a, &ws.grad_w, T::one());
			ws.egrad.axpy(k * two * c * (gu - gw), x, T::one());
			ws.egrad
				.axpy(-k * two * c * (gx + c * x2 * gw), u, T::one());
		}
		zeta
	}

	/// Cost, and if requested its Euclidean gradient in `ws.egrad`.
	fn evaluate(
		&self,
		point: &B::Vector,
		ws: &mut HyperbolicLRWorkspace<T, B>,
		with_gradient: bool,
	) -> T {
		let c = -self.space.curvature();
		let inv_m = T::one() / <T as RealScalar>::from_usize(self.data.len().max(1));
		ws.neg_p.copy_from(point);
		ws.neg_p.scale_mut(-T::one());
		ws.egrad.fill(T::zero());
		let mut loss = T::zero();
		for (x, &y) in self.data.iter().zip(&self.labels) {
			// Gradient weight of softplus(−yζ): −y σ(−yζ) (needs ζ first).
			let zeta = self.logit(c, x, ws, None);
			loss += softplus(-y * zeta);
			if with_gradient {
				let weight = -y * sigmoid(-y * zeta) * inv_m;
				self.logit(c, x, ws, Some(weight));
			}
		}
		// (λ/2) d(0, p)², with d(0, p) = (2/√c) artanh(√c‖p‖) and
		// ∇ = 2λ λ_p (artanh(t)/t) p, t = √c‖p‖.
		let sqrt_c = Float::sqrt(c);
		let t = sqrt_c * point.norm();
		let ratio = if t < T::SMALL_ANGLE_THRESHOLD {
			T::one() + t * t / <T as Scalar>::from_f64(3.0)
		} else {
			Float::atanh(t) / t
		};
		let d0 = <T as Scalar>::from_f64(2.0) * point.norm() * ratio;
		if with_gradient {
			let lambda_p = self.space.conformal_factor(point);
			ws.egrad.axpy(
				<T as Scalar>::from_f64(2.0) * self.lambda * lambda_p * ratio,
				point,
				T::one(),
			);
		}
		inv_m * loss + <T as Scalar>::from_f64(0.5) * self.lambda * d0 * d0
	}
}

impl<T, B> Problem<T, Hyperbolic<T, B>> for HyperbolicLogisticRegression<T, B>
where
	T: Scalar + Float,
	B: LinAlgBackend<T>,
{
	type Workspace = FiniteDifferenceWorkspace<HyperbolicLRWorkspace<T, B>, T, Hyperbolic<T, B>>;

	fn create_workspace(
		&self,
		manifold: &Hyperbolic<T, B>,
		proto_point: &B::Vector,
	) -> Self::Workspace {
		let n = VectorView::len(proto_point);
		FiniteDifferenceWorkspace {
			problem: HyperbolicLRWorkspace {
				egrad: B::Vector::zeros(n),
				neg_p: B::Vector::zeros(n),
				w: B::Vector::zeros(n),
				grad_w: B::Vector::zeros(n),
				_phantom: std::marker::PhantomData,
			},
			hessian: FiniteDifferenceHessian::new(manifold),
		}
	}

	fn cost(&self, point: &B::Vector, ws: &mut Self::Workspace, _manifold_ws: &mut B::Vector) -> T {
		self.evaluate(point, &mut ws.problem, false)
	}

	fn riemannian_gradient(
		&self,
		manifold: &Hyperbolic<T, B>,
		point: &B::Vector,
		result: &mut B::Vector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut B::Vector,
	) {
		debug_assert_eq!(
			manifold.curvature(),
			self.space.curvature(),
			"solved on another space"
		);
		self.evaluate(point, &mut ws.problem, true);
		manifold.euclidean_to_riemannian_gradient(point, &ws.problem.egrad, result, manifold_ws);
	}

	fn cost_and_gradient(
		&self,
		manifold: &Hyperbolic<T, B>,
		point: &B::Vector,
		gradient: &mut B::Vector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut B::Vector,
	) -> T {
		debug_assert_eq!(
			manifold.curvature(),
			self.space.curvature(),
			"solved on another space"
		);
		let cost = self.evaluate(point, &mut ws.problem, true);
		manifold.euclidean_to_riemannian_gradient(point, &ws.problem.egrad, gradient, manifold_ws);
		cost
	}

	/// By central differences of the gradient.
	fn riemannian_hessian_vector_product(
		&self,
		manifold: &Hyperbolic<T, B>,
		point: &B::Vector,
		vector: &B::Vector,
		result: &mut B::Vector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut B::Vector,
	) {
		let FiniteDifferenceWorkspace { problem, hessian } = ws;
		hessian.apply(manifold, point, vector, result, manifold_ws, |x, g, mws| {
			self.evaluate(x, problem, true);
			manifold.euclidean_to_riemannian_gradient(x, &problem.egrad, g, mws);
		});
	}
}
