//! Reverse-mode automatic differentiation for Riemannian optimisation.
//!
//! # Recording and evaluation
//!
//! An [`AdSession`] records operations on scalar, vector and matrix
//! variables ([`SVar`], [`VVar`], [`MVar`]). Recording checks the shapes and
//! appends an instruction; values are computed on demand. A recording is
//! evaluated in one of two ways:
//!
//! - by the session itself, which evaluates and differentiates what it
//!   records, and records again after a [`reset`](AdSession::reset): the
//!   cost may then read the values of its input and branch on them;
//! - by a [`Function`], which compiles a recording once: constants and the
//!   values computed from them alone are computed once and kept, the
//!   instructions the output does not depend on are dropped, and every
//!   evaluation replays the rest.
//!
//! Either way, only the values that depend on an input are differentiated,
//! and once the arenas have the size of the recording nothing is
//! allocated.
//!
//! # Operations
//!
//! [`Operation`] defines the operations once, for the typed methods of the
//! session ([`AdSession::exp`], [`AdSession::mat_vec`], …) and for
//! interpreters, which record them by value with [`AdSession::apply`]:
//!
//! - functions applied entry-wise to scalars, vectors and matrices
//!   ([`Elementwise`]), and functions of two arguments with scalar
//!   broadcasting ([`Binary`]);
//! - reductions: sums, inner products, norms, traces, sums of the rows or
//!   columns of a matrix;
//! - linear algebra: products of matrices and vectors, transposes, outer
//!   products;
//! - indexing: entries, rows and columns.
//!
//! # Problems
//!
//! [`AutoDiffProblem`] is the [`Problem`] whose cost a closure records, for
//! any solver on any manifold whose points are vectors, matrices, or pairs
//! of them (product manifolds); see [`Input`].
//!
//! [`Problem`]: riemannopt_core::problem::Problem

mod backward;
mod forward;
mod function;
mod input;
mod operation;
mod pool;
mod problem;
mod session;
mod tape;
mod var;

pub use function::{Function, FunctionWorkspace};
pub use input::Input;
pub use operation::{Binary, Elementwise, Operation, ShapeError};
pub use problem::{AutoDiffProblem, AutoDiffWorkspace, Cost};
pub use session::AdSession;
pub use var::{Broadcast, Kind, MVar, SVar, Shape, VVar, Var, Variable};

/// The examples of the README, run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
