//! Limited-memory BFGS preconditioner.
//!
//! Approximates Hess f(x)⁻¹ from the m most recent curvature pairs
//! (s, y) collected by the solver after each accepted step,
//!
//! ```text
//! s = T(η),   y = grad f(x_new) − T(grad f(x_old)),
//! ```
//!
//! and applies it by the two-loop recursion (Nocedal & Wright, *Numerical
//! Optimization*, 2nd ed., Algorithm 7.4) with the initial scaling
//! γ = ⟨s, y⟩/⟨y, y⟩ of the newest pair (Shanno–Phua) or a fixed γ. The
//! approximation is symmetric positive definite for the metric as long as
//! every stored pair has ⟨s, y⟩ > 0, which [`update`] enforces; that is what
//! preconditioned CG and truncated CG require.
//!
//! Stored pairs are moved to the new tangent space by the manifold's
//! vector transport T after each accepted step. All buffers live in the
//! workspace: `apply` and `update` do not allocate.
//!
//! [`update`]: super::Preconditioner::update

use std::fmt::Debug;

use num_traits::Float;

use super::Preconditioner;
use crate::{manifold::Manifold, types::Scalar};

/// Limited-memory BFGS preconditioner.
///
/// Holds the configuration; the curvature pairs live in [`LbfgsWorkspace`].
#[derive(Debug, Clone)]
pub struct LbfgsPreconditioner<T: Scalar> {
	/// Maximum number of stored pairs.
	memory: usize,
	/// Fixed initial scaling γ, or `None` for Shanno–Phua scaling.
	initial_scale: Option<T>,
}

impl<T: Scalar> LbfgsPreconditioner<T> {
	/// Creates the preconditioner with `memory` pairs (5 to 20 is typical).
	///
	/// # Panics
	///
	/// Panics if `memory` is 0.
	pub fn new(memory: usize) -> Self {
		assert!(memory > 0, "L-BFGS memory must be at least 1");
		Self {
			memory,
			initial_scale: None,
		}
	}

	/// Uses H₀ = γI instead of the Shanno–Phua scaling.
	#[must_use]
	pub const fn with_initial_scale(mut self, gamma: T) -> Self {
		self.initial_scale = Some(gamma);
		self
	}
}

/// Workspace of [`LbfgsPreconditioner`]: the ring buffer of pairs and the
/// scratch of the recursion.
#[derive(Debug)]
pub struct LbfgsWorkspace<TV, T> {
	s: Vec<TV>,
	y: Vec<TV>,
	rho: Vec<T>,
	alpha: Vec<T>,
	/// Index of the oldest pair.
	start: usize,
	len: usize,
	scratch: TV,
	s_new: TV,
	y_new: TV,
	/// Current initial scaling γ.
	gamma: T,
}

impl<TV, T: Copy> LbfgsWorkspace<TV, T> {
	/// Physical index of the i-th oldest pair.
	const fn index(&self, i: usize) -> usize {
		(self.start + i) % self.s.len()
	}

	/// Slot that receives the next pair, overwriting the oldest when full.
	const fn next_slot(&mut self) -> usize {
		if self.len < self.s.len() {
			self.len += 1;
			self.index(self.len - 1)
		} else {
			let slot = self.start;
			self.start = (self.start + 1) % self.s.len();
			slot
		}
	}
}

impl<T: Scalar, M: Manifold<T>> Preconditioner<T, M> for LbfgsPreconditioner<T> {
	type Workspace = LbfgsWorkspace<M::TangentVector, T>;

	fn create_workspace(&self, manifold: &M, _proto_point: &M::Point) -> Self::Workspace {
		let m = self.memory;
		LbfgsWorkspace {
			s: (0..m).map(|_| manifold.allocate_tangent()).collect(),
			y: (0..m).map(|_| manifold.allocate_tangent()).collect(),
			rho: vec![T::zero(); m],
			alpha: vec![T::zero(); m],
			start: 0,
			len: 0,
			scratch: manifold.allocate_tangent(),
			s_new: manifold.allocate_tangent(),
			y_new: manifold.allocate_tangent(),
			gamma: self.initial_scale.unwrap_or_else(T::one),
		}
	}

	/// `result ← H v` by the two-loop recursion (γv without pairs).
	fn apply(
		&self,
		manifold: &M,
		point: &M::Point,
		v: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		man_ws: &mut M::Workspace,
	) {
		manifold.copy_tangent(result, v);
		for i in (0..ws.len).rev() {
			let k = ws.index(i);
			let a = ws.rho[k] * manifold.inner_product(point, &ws.s[k], result, man_ws);
			ws.alpha[k] = a;
			manifold.axpy_tangent(-a, &ws.y[k], result);
		}
		manifold.scale_tangent(ws.gamma, result);
		for i in 0..ws.len {
			let k = ws.index(i);
			let b = ws.rho[k] * manifold.inner_product(point, &ws.y[k], result, man_ws);
			manifold.axpy_tangent(ws.alpha[k] - b, &ws.s[k], result);
		}
	}

	/// Transports the stored pairs to T_{x_new} ℳ and adds the new pair if
	/// ⟨s, y⟩ > √ε ‖s‖‖y‖: a pair that keeps H positive definite and whose
	/// curvature is not dominated by rounding.
	fn update(
		&mut self,
		manifold: &M,
		old_point: &M::Point,
		new_point: &M::Point,
		step: &M::TangentVector,
		old_gradient: &M::TangentVector,
		new_gradient: &M::TangentVector,
		ws: &mut Self::Workspace,
		man_ws: &mut M::Workspace,
	) {
		for i in 0..ws.len {
			let k = ws.index(i);
			manifold.vector_transport(old_point, new_point, &ws.s[k], &mut ws.scratch, man_ws);
			std::mem::swap(&mut ws.s[k], &mut ws.scratch);
			manifold.vector_transport(old_point, new_point, &ws.y[k], &mut ws.scratch, man_ws);
			std::mem::swap(&mut ws.y[k], &mut ws.scratch);
		}

		// Candidate pair, swapped into the ring only if accepted.
		manifold.vector_transport(old_point, new_point, step, &mut ws.s_new, man_ws);
		manifold.vector_transport(old_point, new_point, old_gradient, &mut ws.y_new, man_ws);
		manifold.scale_tangent(-T::one(), &mut ws.y_new);
		manifold.add_tangents(&mut ws.y_new, new_gradient);
		let sy = manifold.inner_product(new_point, &ws.s_new, &ws.y_new, man_ws);
		let ss = manifold.inner_product(new_point, &ws.s_new, &ws.s_new, man_ws);
		let yy = manifold.inner_product(new_point, &ws.y_new, &ws.y_new, man_ws);
		if sy > Float::sqrt(T::EPSILON * ss * yy) {
			let k = ws.next_slot();
			std::mem::swap(&mut ws.s[k], &mut ws.s_new);
			std::mem::swap(&mut ws.y[k], &mut ws.y_new);
			ws.rho[k] = sy.recip();
			if self.initial_scale.is_none() {
				ws.gamma = sy / yy;
			}
		}
	}

	fn reset(&mut self, ws: &mut Self::Workspace) {
		ws.start = 0;
		ws.len = 0;
		ws.gamma = self.initial_scale.unwrap_or_else(T::one);
	}
}
