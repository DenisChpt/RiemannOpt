//! Linear algebra backend abstraction.
//!
//! This module provides a zero-cost abstraction layer over concrete linear
//! algebra libraries. Switch backends via feature flags:
//!
//! - `faer-backend` (default) — pure Rust, near-BLAS performance, no C deps
//! - `nalgebra-backend` — well-known ecosystem, mature
//!
//! # Quick switch
//!
//! ```toml
//! # Use faer (default):
//! riemannopt-core = { version = "0.1" }
//!
//! # Use nalgebra instead:
//! riemannopt-core = { version = "0.1", default-features = false, features = ["nalgebra-backend"] }
//! ```
//!
//! # Type aliases
//!
//! Write code generic over the backend `B` and its types `B::Vector` and
//! `B::Matrix`; [`DefaultBackend`], [`Vec`] and [`Mat`] name the active
//! backend and its types. On these concrete types, inherent methods of the
//! backend take precedence over the traits' methods of the same name.
//!
//! ```
//! use riemannopt_core::linalg::{DefaultBackend, LinAlgBackend, MatrixOps, MatrixView};
//!
//! /// ‖I‖²_F = n, for any backend.
//! fn identity_norm_sq<B: LinAlgBackend<f64>>(n: usize) -> f64 {
//!     let identity = B::Matrix::identity(n);
//!     identity.frobenius_dot(&identity)
//! }
//!
//! assert_eq!(identity_norm_sq::<DefaultBackend>(3), 3.0);
//! ```

pub mod traits;

// ── Backend modules ──────────────────────────────────────────────────────

#[cfg(feature = "nalgebra-backend")]
pub mod nalgebra_backend;

#[cfg(feature = "faer-backend")]
pub mod parallel_policy;

#[cfg(feature = "faer-backend")]
pub mod faer_backend;

// ── Re-exports ───────────────────────────────────────────────────────────

pub use traits::{
	DecompositionOps, ElementWise, LinAlgBackend, MatOf, MatrixOps, MatrixView, RealScalar, VecOf,
	VectorOps, VectorView,
};

#[cfg(feature = "faer-backend")]
pub use faer_backend::FaerBackend;
#[cfg(feature = "nalgebra-backend")]
pub use nalgebra_backend::NalgebraBackend;

/// The `faer` crate, re-exported so that callers build matrices with the
/// exact version this crate was compiled against.
#[cfg(feature = "faer-backend")]
pub use faer;
/// The `nalgebra` crate, re-exported so that callers build matrices with the
/// exact version this crate was compiled against.
#[cfg(feature = "nalgebra-backend")]
pub use nalgebra;

// ═══════════════════════════════════════════════════════════════════════════
//  Default backend selection via feature flags
// ═══════════════════════════════════════════════════════════════════════════

/// The active linear algebra backend, selected by feature flags.
///
/// [`FaerBackend`] whenever `faer-backend` is enabled, otherwise
/// [`NalgebraBackend`].
#[cfg(feature = "faer-backend")]
pub type DefaultBackend = FaerBackend;

/// The active linear algebra backend, selected by feature flags.
///
/// [`FaerBackend`] whenever `faer-backend` is enabled, otherwise
/// [`NalgebraBackend`].
#[cfg(all(feature = "nalgebra-backend", not(feature = "faer-backend")))]
pub type DefaultBackend = NalgebraBackend;

/// Dense column vector for the active backend.
///
/// `Vec<f64>` resolves to `faer::Col<f64>` or `nalgebra::DVector<f64>`
/// depending on the selected backend.
pub type Vec<T> = <DefaultBackend as LinAlgBackend<T>>::Vector;

/// Dense matrix for the active backend.
///
/// `Mat<T>` resolves to `faer::Mat<T>` or `nalgebra::DMatrix<T>`
/// depending on the selected backend.
pub type Mat<T> = <DefaultBackend as LinAlgBackend<T>>::Matrix;
