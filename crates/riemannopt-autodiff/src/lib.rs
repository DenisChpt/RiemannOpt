//! Zero-allocation reverse-mode automatic differentiation for
//! Riemannian optimization.
//!
//! This crate provides a typed buffer pool, flat instruction tape, and
//! in-place VJP backward pass that integrates with the [`Problem`] trait
//! from `riemannopt-core`.  After the first forward pass the entire
//! forward–backward cycle runs without heap allocation.
//!
//! # Architecture
//!
//! * [`AdSession`] records operations on scalar, vector and matrix variables
//!   ([`SVar`], [`VVar`], [`MVar`]), computing their values eagerly, then
//!   back-propagates the adjoint of a scalar through the recorded tape.
//!   Values and adjoints live in typed arenas that a reset rewinds without
//!   freeing, and the tape is a flat list of operations: once the arenas
//!   have grown to the size of the graph, recording and differentiating
//!   allocate nothing.
//! * [`AutoDiffProblem`] / [`AutoDiffMatProblem`] implement
//!   `Problem<T, M>` so any solver can optimise an AD-defined cost. Their
//!   Hessian-vector products are central differences of the AD gradient.
//!
//! [`Problem`]: riemannopt_core::problem::Problem

mod backward;
mod pool;
pub mod problem;
pub mod session;
mod tape;
pub mod var;

// ── Public re-exports ────────────────────────────────────────────────

pub use problem::{AutoDiffMatProblem, AutoDiffProblem};
pub use session::AdSession;
pub use var::{MVar, SVar, VVar};

/// The examples of the README, run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
