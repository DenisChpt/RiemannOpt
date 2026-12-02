//! # RiemannOpt
//!
//! High-performance Riemannian optimization in Rust.
//!
//! This crate is the main facade that re-exports all sub-crates for convenience.
//!
//! ## Quick start
//!
//! ```
//! use riemannopt::core::linalg::{DefaultBackend, LinAlgBackend, MatrixOps};
//! use riemannopt::prelude::*;
//!
//! /// Minimum of −tr(YᵀAY) over Gr(4, 2) for A = diag(1, 2, 3, 4): −(4 + 3),
//! /// attained by the dominant invariant subspace.
//! fn brockett_minimum<B: LinAlgBackend<f64>>() -> f64 {
//!     let a = B::Matrix::from_fn(4, 4, |i, j| if i == j { (i + 1) as f64 } else { 0.0 });
//!     let problem = BrockettCost::<f64, B>::new(a);
//!     let grassmann = Grassmann::<f64, B>::new(4, 2);
//!     // Orthonormal columns (1, 1, 1, 1)/2 and (1, −1, 1, −1)/2.
//!     let x0 = B::Matrix::from_fn(4, 2, |i, j| if j == 1 && i % 2 == 1 { -0.5 } else { 0.5 });
//!     let stop = StoppingCriterion::new().with_gradient_tolerance(1e-10);
//!
//!     let mut solver = TrustRegion::new(TrustRegionConfig::default());
//!     solver.solve(&problem, &grassmann, &x0, &mut IdentityPreconditioner, &stop).value
//! }
//!
//! assert!((brockett_minimum::<DefaultBackend>() + 7.0).abs() < 1e-10);
//! ```

// Re-export sub-crates
pub use riemannopt_core as core;

#[cfg(feature = "autodiff")]
pub use riemannopt_autodiff as autodiff;

/// Prelude module — import everything you need with `use riemannopt::prelude::*`.
pub mod prelude {
	pub use riemannopt_core::prelude::*;

	// Autodiff (optional)
	#[cfg(feature = "autodiff")]
	pub use riemannopt_autodiff::{
		AdSession, AutoDiffMatProblem, AutoDiffProblem, MVar, SVar, VVar,
	};
}

/// The examples of the workspace README, run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;
