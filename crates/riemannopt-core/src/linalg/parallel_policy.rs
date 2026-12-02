//! When the faer backend lets a dense kernel run in parallel.
//!
//! Dispatching a kernel to the Rayon pool costs a few microseconds, more than
//! the whole kernel on the small and medium matrices typical of Riemannian
//! problems. Each kernel class is therefore parallelised only when its flop
//! count exceeds a threshold and its split dimension is large enough to
//! give every thread a block; otherwise it runs on the calling thread.
//!
//! The default thresholds are conservative round values; [`set_thresholds`]
//! tunes them for a given machine and [`disable_parallelism`] forces
//! sequential execution (for reproducible timings, or when the caller
//! already parallelises at a higher level).

use faer::Par;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Flop counts above which a kernel class may run in parallel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Thresholds {
	/// Matrix products C = αAB + βC, counted as 2mnk flops.
	pub gemm: usize,
	/// Matrix-vector products, counted as 2mn flops.
	pub gemv: usize,
	/// Householder QR factorisation and application, counted as 2mn² flops.
	pub qr: usize,
}

impl Default for Thresholds {
	/// 2¹⁸ flops (a 64³ product) for GEMM, 2²⁰ for GEMV and QR.
	fn default() -> Self {
		Self {
			gemm: 1 << 18,
			gemv: 1 << 20,
			qr: 1 << 20,
		}
	}
}

/// Smallest split dimension worth parallelising.
const MIN_PARALLEL_DIM: usize = 64;

static SEQUENTIAL: AtomicBool = AtomicBool::new(false);
static GEMM: AtomicUsize = AtomicUsize::new(1 << 18);
static GEMV: AtomicUsize = AtomicUsize::new(1 << 20);
static QR: AtomicUsize = AtomicUsize::new(1 << 20);

/// Replaces the thresholds used by every thread.
pub fn set_thresholds(thresholds: Thresholds) {
	GEMM.store(thresholds.gemm, Ordering::Relaxed);
	GEMV.store(thresholds.gemv, Ordering::Relaxed);
	QR.store(thresholds.qr, Ordering::Relaxed);
}

/// The thresholds in use.
pub fn thresholds() -> Thresholds {
	Thresholds {
		gemm: GEMM.load(Ordering::Relaxed),
		gemv: GEMV.load(Ordering::Relaxed),
		qr: QR.load(Ordering::Relaxed),
	}
}

/// Runs every kernel sequentially, whatever its size.
pub fn disable_parallelism() {
	SEQUENTIAL.store(true, Ordering::Relaxed);
}

/// Restores size-based parallelism (the default).
pub fn enable_parallelism() {
	SEQUENTIAL.store(false, Ordering::Relaxed);
}

/// Whether parallelism is disabled.
pub fn is_parallelism_disabled() -> bool {
	SEQUENTIAL.load(Ordering::Relaxed)
}

#[inline]
fn dispatch(split_dim: usize, flops: usize, threshold: &AtomicUsize) -> Par {
	if SEQUENTIAL.load(Ordering::Relaxed)
		|| split_dim < MIN_PARALLEL_DIM
		|| flops <= threshold.load(Ordering::Relaxed)
	{
		Par::Seq
	} else {
		faer::get_global_parallelism()
	}
}

/// C(m×n) = αA(m×k)B(k×n) + βC.
#[inline]
pub(crate) fn gemm(m: usize, n: usize, k: usize) -> Par {
	dispatch(m.max(n), 2 * m * n * k, &GEMM)
}

/// y(m) = αA(m×n)x + βy.
#[inline]
pub(crate) fn gemv(m: usize, n: usize) -> Par {
	dispatch(m, 2 * m * n, &GEMV)
}

/// QR factorisation of an m×n matrix, or application of n reflectors of
/// length m.
#[inline]
pub(crate) fn qr(m: usize, n: usize) -> Par {
	dispatch(n, 2 * m * n * n, &QR)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn small_kernels_stay_sequential_and_large_ones_do_not() {
		assert!(matches!(gemm(10, 10, 10), Par::Seq));
		assert!(matches!(gemv(4096, 3), Par::Seq));
		assert!(matches!(qr(50, 5), Par::Seq));
		let expected = faer::get_global_parallelism();
		assert_eq!(gemm(512, 512, 512), expected);
		assert_eq!(qr(4096, 256), expected);
	}

	#[test]
	fn the_defaults_match_the_initial_values() {
		assert_eq!(thresholds(), Thresholds::default());
	}
}
