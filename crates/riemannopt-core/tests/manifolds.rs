//! Geometric properties every manifold must satisfy, checked in the
//! coordinates of an ambient embedding (see `common::Ambient`).
//!
//! Each property is a generic function; the `manifold_properties!` macro
//! instantiates the whole list for one manifold, so a failure names both
//! the manifold and the violated property.

mod common;

use common::{Ambient, B, dist, dot, norm, rng};
use riemannopt_core::manifold::psd_cone::PSDCone;
use riemannopt_core::manifold::{
	Euclidean, FixedRank, Grassmann, Hyperbolic, Oblique, Product, SPD, Sphere, Stiefel,
};

const SEEDS: [u64; 4] = [1, 2, 3, 4];

/// Random point x and unit tangent vector v at x.
fn sample<M: Ambient>(m: &M, seed: u64) -> (M::Point, M::TangentVector) {
	let mut rng = rng(seed);
	let mut x = m.allocate_point();
	m.random_point(&mut rng, &mut x);
	let mut v = m.allocate_tangent();
	m.random_tangent(&x, &mut rng, &mut v);
	(x, v)
}

fn scaled<M: Ambient>(m: &M, t: f64, v: &M::TangentVector) -> M::TangentVector {
	let mut out = v.clone();
	m.scale_tangent(t, &mut out);
	out
}

fn retract<M: Ambient>(m: &M, x: &M::Point, v: &M::TangentVector) -> M::Point {
	let mut ws = m.create_workspace(x);
	let mut y = m.allocate_point();
	m.retract(x, v, &mut y, &mut ws);
	y
}

pub fn random_point_is_on_manifold<M: Ambient>(m: &M) {
	for seed in SEEDS {
		let (x, _) = sample(m, seed);
		assert!(
			m.is_point_on_manifold(&x, 1e-10),
			"{}: random point off the manifold",
			m.name()
		);
	}
}

pub fn random_tangent_is_unit_and_tangent<M: Ambient>(m: &M) {
	for seed in SEEDS {
		let (x, v) = sample(m, seed);
		let mut ws = m.create_workspace(&x);
		assert!(
			m.is_vector_in_tangent_space(&x, &v, 1e-10),
			"{}: random tangent not tangent",
			m.name()
		);
		let n = m.norm(&x, &v, &mut ws);
		assert!(
			(n - 1.0).abs() < 1e-12,
			"{}: random tangent has norm {n}",
			m.name()
		);
	}
}

pub fn inner_product_is_symmetric_positive_and_consistent<M: Ambient>(m: &M) {
	for seed in SEEDS {
		let (x, u) = sample(m, seed);
		let (_, w) = sample(m, seed + 100);
		let mut ws = m.create_workspace(&x);
		// w was drawn at another point: bring it to T_x first.
		let mut v = m.allocate_tangent();
		m.vector_transport(&sample(m, seed + 100).0, &x, &w, &mut v, &mut ws);
		let uv = m.inner_product(&x, &u, &v, &mut ws);
		let vu = m.inner_product(&x, &v, &u, &mut ws);
		assert!(
			(uv - vu).abs() < 1e-12,
			"{}: inner product not symmetric",
			m.name()
		);
		let uu = m.inner_product(&x, &u, &u, &mut ws);
		assert!(uu > 0.0, "{}: inner product not positive", m.name());
		let n = m.norm(&x, &u, &mut ws);
		assert!(
			(n * n - uu).abs() < 1e-12,
			"{}: norm inconsistent with inner product",
			m.name()
		);
	}
}

pub fn projection_is_tangent_and_idempotent<M: Ambient>(m: &M) {
	for seed in SEEDS {
		let (x, _) = sample(m, seed);
		let Some(w) = m.random_ambient(&mut rng(seed + 7)) else {
			return;
		};
		let mut ws = m.create_workspace(&x);
		let mut p = m.allocate_tangent();
		m.project_tangent(&x, &w, &mut p, &mut ws);
		assert!(
			m.is_vector_in_tangent_space(&x, &p, 1e-10),
			"{}: projection not tangent",
			m.name()
		);
		let mut pp = m.allocate_tangent();
		m.project_tangent(&x, &p, &mut pp, &mut ws);
		let err = dist(&m.tangent_coords(&x, &pp), &m.tangent_coords(&x, &p));
		assert!(
			err < 1e-12 * (1.0 + norm(&m.tangent_coords(&x, &p))),
			"{}: projection not idempotent ({err:e})",
			m.name()
		);
	}
}

pub fn projection_is_orthogonal_for_induced_metrics<M: Ambient>(m: &M) {
	if !m.induced_metric() {
		return;
	}
	for seed in SEEDS {
		let (x, u) = sample(m, seed);
		let Some(w) = m.random_ambient(&mut rng(seed + 7)) else {
			return;
		};
		let mut ws = m.create_workspace(&x);
		let mut p = m.allocate_tangent();
		m.project_tangent(&x, &w, &mut p, &mut ws);
		let residual: Vec<f64> = m
			.tangent_coords(&x, &w)
			.iter()
			.zip(m.tangent_coords(&x, &p))
			.map(|(a, b)| a - b)
			.collect();
		let c = dot(&residual, &m.tangent_coords(&x, &u));
		assert!(
			c.abs() < 1e-12 * norm(&residual).max(1.0),
			"{}: ⟨w − P w, u⟩ = {c:e}",
			m.name()
		);
	}
}

pub fn retraction_at_zero_is_identity<M: Ambient>(m: &M) {
	for seed in SEEDS {
		let (x, v) = sample(m, seed);
		let y = retract(m, &x, &scaled(m, 0.0, &v));
		let err = dist(&m.point_coords(&y), &m.point_coords(&x));
		assert!(
			err < 1e-12 * (1.0 + norm(&m.point_coords(&x))),
			"{}: R_x(0) ≠ x ({err:e})",
			m.name()
		);
	}
}

pub fn retraction_stays_on_manifold<M: Ambient>(m: &M) {
	for seed in SEEDS {
		let (x, v) = sample(m, seed);
		let y = retract(m, &x, &scaled(m, 0.5, &v));
		assert!(
			m.is_point_on_manifold(&y, 1e-10),
			"{}: R_x(v) off the manifold",
			m.name()
		);
	}
}

/// (R_x(tv) − R_x(−tv)) / 2t = v + O(t²): the differential of the
/// retraction at 0 is the identity.
pub fn retraction_is_first_order<M: Ambient>(m: &M) {
	let t = 1e-5;
	for seed in SEEDS {
		let (x, v) = sample(m, seed);
		let plus = m.point_coords(&retract(m, &x, &scaled(m, t, &v)));
		let minus = m.point_coords(&retract(m, &x, &scaled(m, -t, &v)));
		let fd: Vec<f64> = plus
			.iter()
			.zip(&minus)
			.map(|(a, b)| (a - b) / (2.0 * t))
			.collect();
		let v_coords = m.tangent_coords(&x, &v);
		let err = dist(&fd, &v_coords) / norm(&v_coords);
		assert!(
			err < 1e-7,
			"{}: DR_x(0)[v] ≠ v (relative error {err:e})",
			m.name()
		);
	}
}

/// R⁻¹_x(R_x(tv)) = tv: exactly if the manifold claims an exact inverse,
/// up to O(t²) otherwise.
pub fn inverse_retraction_inverts_retraction<M: Ambient>(m: &M) {
	let (t, tol) = if m.exact_inverse_retraction() {
		(0.3, 1e-9)
	} else {
		(1e-4, 1e-3)
	};
	for seed in SEEDS {
		let (x, v) = sample(m, seed);
		let tv = scaled(m, t, &v);
		let y = retract(m, &x, &tv);
		let mut ws = m.create_workspace(&x);
		let mut back = m.allocate_tangent();
		m.inverse_retract(&x, &y, &mut back, &mut ws);
		let err = dist(&m.tangent_coords(&x, &back), &m.tangent_coords(&x, &tv)) / t;
		assert!(
			err < tol,
			"{}: R⁻¹_x(R_x(tv)) ≠ tv (relative error {err:e})",
			m.name()
		);
	}
}

pub fn transport_lands_in_target_tangent_space<M: Ambient>(m: &M) {
	for seed in SEEDS {
		let (x, v) = sample(m, seed);
		let y = retract(m, &x, &scaled(m, 0.5, &v));
		let mut ws = m.create_workspace(&x);
		let mut u = m.allocate_tangent();
		m.random_tangent(&x, &mut rng(seed + 11), &mut u);
		let mut tu = m.allocate_tangent();
		m.vector_transport(&x, &y, &u, &mut tu, &mut ws);
		assert!(
			m.is_vector_in_tangent_space(&y, &tu, 1e-10),
			"{}: transported vector not tangent",
			m.name()
		);
	}
}

/// The Riemannian gradient represents the differential: for an ambient
/// gradient G and any tangent u, g_x(grad f, u) = ⟨G, u⟩ (Euclidean).
pub fn riemannian_gradient_represents_differential<M: Ambient>(m: &M) {
	for seed in SEEDS {
		let (x, u) = sample(m, seed);
		let Some(g) = m.random_ambient(&mut rng(seed + 13)) else {
			return;
		};
		let mut ws = m.create_workspace(&x);
		let mut rgrad = m.allocate_tangent();
		m.euclidean_to_riemannian_gradient(&x, &g, &mut rgrad, &mut ws);
		let lhs = m.inner_product(&x, &rgrad, &u, &mut ws);
		let rhs = dot(&m.tangent_coords(&x, &g), &m.tangent_coords(&x, &u));
		assert!(
			(lhs - rhs).abs() < 1e-10 * (1.0 + rhs.abs()),
			"{}: g(grad f, u) = {lhs} but Df[u] = {rhs}",
			m.name()
		);
	}
}

/// d(x, x) = 0, d is symmetric and d(x, R_x(tv)) = t‖v‖ + O(t²).
pub fn distance_is_consistent<M: Ambient>(m: &M) {
	let t = 1e-4;
	for seed in SEEDS {
		let (x, v) = sample(m, seed);
		let y = retract(m, &x, &scaled(m, t, &v));
		assert!(
			m.distance(&x, &x).abs() < 1e-7,
			"{}: d(x, x) = {}",
			m.name(),
			m.distance(&x, &x)
		);
		let (dxy, dyx) = (m.distance(&x, &y), m.distance(&y, &x));
		assert!(
			(dxy - dyx).abs() < 1e-10,
			"{}: distance not symmetric",
			m.name()
		);
		assert!(
			(dxy / t - 1.0).abs() < 1e-3,
			"{}: d(x, R_x(tv)) / t = {} for ‖v‖ = 1",
			m.name(),
			dxy / t
		);
	}
}

/// `dimension()` equals the rank of a family of random tangent vectors.
pub fn dimension_matches_tangent_space<M: Ambient>(m: &M) {
	let (x, _) = sample(m, 42);
	let dim = m.dimension();
	let mut rng = rng(43);
	let vectors: Vec<Vec<f64>> = (0..dim + 3)
		.map(|_| {
			let mut v = m.allocate_tangent();
			m.random_tangent(&x, &mut rng, &mut v);
			m.tangent_coords(&x, &v)
		})
		.collect();
	let gram = common::Mat64::from_fn(vectors.len(), vectors.len(), |i, j| {
		dot(&vectors[i], &vectors[j])
	});
	let eig = common::eigenvalues(&gram);
	let largest = eig.last().copied().unwrap_or(0.0);
	let rank = eig.iter().filter(|&&l| l > 1e-9 * largest).count();
	assert_eq!(
		rank,
		dim,
		"{}: dimension() = {dim} but random tangents span {rank} dimensions",
		m.name()
	);
}

macro_rules! manifold_properties {
	($module:ident, $manifold:expr) => {
		mod $module {
			use super::*;

			fn manifold() -> impl Ambient {
				$manifold
			}

			#[test]
			fn random_point_is_on_manifold() {
				super::random_point_is_on_manifold(&manifold());
			}
			#[test]
			fn random_tangent_is_unit_and_tangent() {
				super::random_tangent_is_unit_and_tangent(&manifold());
			}
			#[test]
			fn inner_product_is_symmetric_positive_and_consistent() {
				super::inner_product_is_symmetric_positive_and_consistent(&manifold());
			}
			#[test]
			fn projection_is_tangent_and_idempotent() {
				super::projection_is_tangent_and_idempotent(&manifold());
			}
			#[test]
			fn projection_is_orthogonal_for_induced_metrics() {
				super::projection_is_orthogonal_for_induced_metrics(&manifold());
			}
			#[test]
			fn retraction_at_zero_is_identity() {
				super::retraction_at_zero_is_identity(&manifold());
			}
			#[test]
			fn retraction_stays_on_manifold() {
				super::retraction_stays_on_manifold(&manifold());
			}
			#[test]
			fn retraction_is_first_order() {
				super::retraction_is_first_order(&manifold());
			}
			#[test]
			fn inverse_retraction_inverts_retraction() {
				super::inverse_retraction_inverts_retraction(&manifold());
			}
			#[test]
			fn transport_lands_in_target_tangent_space() {
				super::transport_lands_in_target_tangent_space(&manifold());
			}
			#[test]
			fn riemannian_gradient_represents_differential() {
				super::riemannian_gradient_represents_differential(&manifold());
			}
			#[test]
			fn distance_is_consistent() {
				super::distance_is_consistent(&manifold());
			}
			#[test]
			fn dimension_matches_tangent_space() {
				super::dimension_matches_tangent_space(&manifold());
			}
		}
	};
}

manifold_properties!(euclidean, Euclidean::<f64, B>::new(5));
manifold_properties!(sphere, Sphere::<f64, B>::new(6));
manifold_properties!(stiefel, Stiefel::<f64, B>::new(7, 3));
manifold_properties!(stiefel_square, Stiefel::<f64, B>::new(4, 4));
manifold_properties!(stiefel_vector, Stiefel::<f64, B>::new(5, 1));
manifold_properties!(oblique, Oblique::<f64, B>::new(5, 3));
manifold_properties!(grassmann, Grassmann::<f64, B>::new(7, 3));
manifold_properties!(grassmann_line, Grassmann::<f64, B>::new(4, 1));
manifold_properties!(spd, SPD::<f64, B>::new(4));
manifold_properties!(hyperbolic, Hyperbolic::<f64, B>::new(4));
manifold_properties!(
	hyperbolic_flat,
	Hyperbolic::<f64, B>::with_curvature(4, -0.3)
);
manifold_properties!(psd_cone, PSDCone::<f64, B>::new(4));
manifold_properties!(
	product,
	Product::new(Sphere::<f64, B>::new(4), Stiefel::<f64, B>::new(5, 2))
);
manifold_properties!(
	product_mixed_metrics,
	Product::new(SPD::<f64, B>::new(3), Hyperbolic::<f64, B>::new(2))
);
manifold_properties!(fixed_rank, FixedRank::<f64, B>::new(7, 5, 2));
manifold_properties!(fixed_rank_full, FixedRank::<f64, B>::new(3, 4, 3));
