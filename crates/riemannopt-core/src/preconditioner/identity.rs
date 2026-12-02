//! Identity preconditioner (P = I).
//!
//! Every method is trivial once monomorphised:
//! [`apply`](super::Preconditioner::apply) copies its input, and
//! [`update`](super::Preconditioner::update) and
//! [`reset`](super::Preconditioner::reset) do nothing. Solvers test
//! [`is_identity`](super::Preconditioner::is_identity) to skip the
//! application altogether and run the unpreconditioned algorithm.

use std::fmt::Debug;

use crate::{manifold::Manifold, types::Scalar};

use super::Preconditioner;

/// Identity preconditioner: P⁻¹ v = v.
///
/// Zero-sized type — adds no memory overhead to solver structs.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityPreconditioner;

impl IdentityPreconditioner {
	/// The identity preconditioner.
	#[inline]
	pub const fn new() -> Self {
		Self
	}
}

impl<T: Scalar, M: Manifold<T>> Preconditioner<T, M> for IdentityPreconditioner {
	/// No workspace needed — ZST, eliminated at compile time.
	type Workspace = ();

	#[inline]
	fn create_workspace(&self, _manifold: &M, _proto_point: &M::Point) -> Self::Workspace {}

	#[inline]
	fn apply(
		&self,
		manifold: &M,
		_point: &M::Point,
		v: &M::TangentVector,
		result: &mut M::TangentVector,
		_ws: &mut Self::Workspace,
		_man_ws: &mut M::Workspace,
	) {
		// Single memcpy. Solvers that check is_identity() skip even this.
		manifold.copy_tangent(result, v);
	}

	#[inline]
	fn is_identity(&self) -> bool {
		true
	}
}
