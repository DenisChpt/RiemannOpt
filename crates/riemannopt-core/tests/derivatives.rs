//! Finite-difference checks of every built-in problem: Riemannian gradient
//! and, where implemented, Riemannian Hessian (tangency, symmetry and
//! agreement with the finite difference of transported gradients).

mod common;

use common::{B, Mat64, Vec64, random_matrix, random_spd, random_symmetric, random_vector, rng};
use rand::rngs::StdRng;
use riemannopt_core::linalg::VectorView;
use riemannopt_core::manifold::psd_cone::PSDCone;
use riemannopt_core::manifold::{
	Euclidean, FixedRank, Grassmann, Hyperbolic, Manifold, Oblique, Product, SPD, Sphere, Stiefel,
};
use riemannopt_core::prelude::*;
use riemannopt_core::problem::check::{gradient_error, hessian_error, hessian_error_with};

const SEEDS: [u64; 3] = [10, 20, 30];

/// Problem type name without module path or generic arguments.
fn name<P>() -> &'static str {
	let full = std::any::type_name::<P>();
	let base = full.split('<').next().unwrap_or(full);
	base.rsplit("::").next().unwrap_or(base)
}

fn check_gradient<M: Manifold<f64>, P: Problem<f64, M>>(
	m: &M,
	p: &P,
	x: &M::Point,
	rng: &mut StdRng,
) {
	for _ in 0..3 {
		let mut xi = m.allocate_tangent();
		m.random_tangent(x, rng, &mut xi);
		let err = gradient_error(p, m, x, &xi);
		assert!(
			err < 1e-7,
			"{} on {}: gradient relative error {err:e}",
			name::<P>(),
			m.name()
		);
	}
}

/// Transport used by the finite-difference Hessian check:
/// `(from, to, vector, out, manifold_ws)`.
type Transport<'a, M> = dyn Fn(
		&<M as Manifold<f64>>::Point,
		&<M as Manifold<f64>>::Point,
		&<M as Manifold<f64>>::TangentVector,
		&mut <M as Manifold<f64>>::TangentVector,
		&mut <M as Manifold<f64>>::Workspace,
	) + 'a;

fn check_hessian<M: Manifold<f64>, P: Problem<f64, M>>(
	m: &M,
	p: &P,
	x: &M::Point,
	rng: &mut StdRng,
	transport: Option<&Transport<'_, M>>,
) {
	let mut ws = p.create_workspace(m, x);
	let mut mws = m.create_workspace(x);
	let (mut u, mut v) = (m.allocate_tangent(), m.allocate_tangent());
	m.random_tangent(x, rng, &mut u);
	m.random_tangent(x, rng, &mut v);
	let (mut hu, mut hv) = (m.allocate_tangent(), m.allocate_tangent());
	p.riemannian_hessian_vector_product(m, x, &u, &mut hu, &mut ws, &mut mws);
	p.riemannian_hessian_vector_product(m, x, &v, &mut hv, &mut ws, &mut mws);

	let scale = m.norm(x, &hu, &mut mws).max(1.0);
	assert!(
		m.is_vector_in_tangent_space(x, &hu, 1e-10 * scale),
		"{} on {}: Hess f(x)[u] is not tangent",
		name::<P>(),
		m.name()
	);

	let huv = m.inner_product(x, &hu, &v, &mut mws);
	let uhv = m.inner_product(x, &u, &hv, &mut mws);
	assert!(
		(huv - uhv).abs() < 1e-9 * (1.0 + huv.abs()),
		"{} on {}: Hessian not symmetric, ⟨Hu, v⟩ = {huv}, ⟨u, Hv⟩ = {uhv}",
		name::<P>(),
		m.name()
	);

	let err = match transport {
		None => hessian_error(p, m, x, &u),
		Some(t) => hessian_error_with(p, m, x, &u, t),
	};
	assert!(
		err < 1e-6,
		"{} on {}: Hessian relative error {err:e}",
		name::<P>(),
		m.name()
	);
}

/// Runs the checks at random points of `manifold` for the problem built by
/// `make(rng)`. `hessian` says whether the problem implements its Hessian.
fn check_problem<M, P>(manifold: &M, make: impl Fn(&mut StdRng) -> P, hessian: bool)
where
	M: Manifold<f64>,
	P: Problem<f64, M>,
{
	check_problem_impl(manifold, make, hessian, None);
}

fn check_problem_impl<M, P>(
	manifold: &M,
	make: impl Fn(&mut StdRng) -> P,
	hessian: bool,
	transport: Option<&Transport<'_, M>>,
) where
	M: Manifold<f64>,
	P: Problem<f64, M>,
{
	for seed in SEEDS {
		let mut rng = rng(seed);
		let problem = make(&mut rng);
		let mut x = manifold.allocate_point();
		manifold.random_point(&mut rng, &mut x);
		check_gradient(manifold, &problem, &x, &mut rng);
		if hessian {
			check_hessian(manifold, &problem, &x, &mut rng, transport);
		}
	}
}

/// SPD problems: the identity vector transport of the affine-invariant
/// metric is not a valid transport for the finite-difference Hessian check,
/// the parallel transport is.
fn check_spd_problem<P: Problem<f64, SPD<f64, B>>>(
	n: usize,
	make: impl Fn(&mut StdRng) -> P,
	hessian: bool,
) {
	let spd = SPD::<f64, B>::new(n);
	let transport = |from: &Mat64, to: &Mat64, v: &Mat64, out: &mut Mat64, ws: &mut _| {
		spd.parallel_transport(from, to, v, out, ws);
	};
	check_problem_impl(&spd, make, hessian, Some(&transport));
}

// ── Euclidean ───────────────────────────────────────────────────────────────

#[test]
fn quadratic_cost_on_euclidean() {
	check_problem(
		&Euclidean::<f64, B>::new(5),
		|rng| QuadraticCost::<f64, B>::new(random_symmetric(rng, 5), random_vector(rng, 5), 0.3),
		true,
	);
}

#[test]
fn rosenbrock() {
	check_problem(
		&Euclidean::<f64, B>::new(4),
		|_| Rosenbrock::<f64, B>::new(),
		true,
	);
}

#[test]
fn rastrigin() {
	check_problem(
		&Euclidean::<f64, B>::new(3),
		|_| Rastrigin::<f64, B>::new(),
		true,
	);
}

#[test]
fn ridge_regression() {
	check_problem(
		&Euclidean::<f64, B>::new(4),
		|rng| {
			RidgeRegression::<f64, B>::new(random_matrix(rng, 12, 4), random_vector(rng, 12), 0.1)
		},
		true,
	);
}

#[test]
fn logistic_regression() {
	check_problem(
		&Euclidean::<f64, B>::new(4),
		|rng| {
			let labels = Vec64::from_fn(12, |i| if i % 3 == 0 { 1.0 } else { -1.0 });
			LogisticRegression::<f64, B>::new(random_matrix(rng, 12, 4), labels, 0.1)
		},
		true,
	);
}

// ── Sphere ──────────────────────────────────────────────────────────────────

#[test]
fn rayleigh_quotient() {
	check_problem(
		&Sphere::<f64, B>::new(6),
		|rng| RayleighQuotient::<f64, B>::new(random_symmetric(rng, 6)),
		true,
	);
}

#[test]
fn quadratic_cost_on_sphere() {
	check_problem(
		&Sphere::<f64, B>::new(5),
		|rng| QuadraticCost::<f64, B>::new(random_symmetric(rng, 5), random_vector(rng, 5), 0.0),
		true,
	);
}

#[test]
fn max_cut_sphere() {
	check_problem(
		&Sphere::<f64, B>::new(6),
		|rng| MaxCutSphere::<f64, B>::from_adjacency(random_spd(rng, 6)),
		true,
	);
}

#[test]
fn spherical_kmeans() {
	check_problem(
		&Sphere::<f64, B>::new(4),
		|rng| SphericalKMeans::<f64, B>::from_data_sum(random_vector(rng, 4)),
		true,
	);
}

// ── Stiefel ─────────────────────────────────────────────────────────────────

#[test]
fn orthogonal_procrustes() {
	check_problem(
		&Stiefel::<f64, B>::new(5, 3),
		|rng| {
			OrthogonalProcrustes::<f64, B>::new(random_matrix(rng, 8, 5), random_matrix(rng, 8, 3))
		},
		true,
	);
}

#[test]
fn orthogonal_ica() {
	check_problem(
		&Stiefel::<f64, B>::new(4, 2),
		|rng| OrthogonalICA::<f64, B>::new(random_matrix(rng, 4, 30), ICAContrast::LogCosh),
		false,
	);
}

#[test]
fn ordered_brockett() {
	check_problem(
		&Stiefel::<f64, B>::new(6, 3),
		|rng| OrderedBrockett::<f64, B>::with_default_weights(random_symmetric(rng, 6), 3),
		true,
	);
}

// ── Grassmann ───────────────────────────────────────────────────────────────

#[test]
fn brockett_cost() {
	check_problem(
		&Grassmann::<f64, B>::new(6, 2),
		|rng| BrockettCost::<f64, B>::new(random_symmetric(rng, 6)),
		true,
	);
}

#[test]
fn robust_pca() {
	check_problem(
		&Grassmann::<f64, B>::new(5, 2),
		|rng| RobustPCA::<f64, B>::new(random_matrix(rng, 5, 12), 0.5, 0.3),
		false,
	);
}

// ── Oblique ─────────────────────────────────────────────────────────────────

#[test]
fn dictionary_learning() {
	check_problem(
		&Oblique::<f64, B>::new(4, 3),
		|rng| {
			DictionaryLearning::<f64, B>::new(
				&random_matrix(rng, 4, 10),
				&random_matrix(rng, 3, 10),
			)
		},
		true,
	);
}

#[test]
fn oblique_ica() {
	check_problem(
		&Oblique::<f64, B>::new(4, 3),
		|rng| ObliqueICA::<f64, B>::new(random_matrix(rng, 4, 25), ICAContrast::LogCosh),
		false,
	);
}

#[test]
fn phase_retrieval() {
	check_problem(
		&Oblique::<f64, B>::new(4, 1),
		|rng| {
			let a = random_matrix(rng, 20, 4);
			let signal = random_vector(rng, 4);
			let intensities = Vec64::from_fn(20, |i| {
				let s: f64 = (0..4).map(|j| a[(i, j)] * signal[j]).sum();
				s * s
			});
			PhaseRetrieval::<f64, B>::new(a, intensities)
		},
		false,
	);
}

// ── SPD ─────────────────────────────────────────────────────────────────────

#[test]
fn frechet_mean() {
	check_spd_problem(
		3,
		|rng| FrechetMean::<f64, B>::uniform((0..4).map(|_| random_spd(rng, 3)).collect()),
		false,
	);
}

#[test]
fn metric_learning() {
	check_spd_problem(
		3,
		|rng| {
			MetricLearning::<f64, B>::new(
				&random_matrix(rng, 3, 8),
				&[(0, 1), (2, 3), (4, 5)],
				&[(0, 6), (1, 7)],
				0.5,
			)
		},
		true,
	);
}

#[test]
fn gaussian_mixture_covariance() {
	check_spd_problem(
		3,
		|rng| GaussianMixtureCovariance::<f64, B>::new(random_spd(rng, 3), 5.0),
		true,
	);
}

// ── Hyperbolic ──────────────────────────────────────────────────────────────

fn points_in_ball(rng: &mut StdRng, count: usize, n: usize, radius: f64) -> Vec<Vec64> {
	(0..count)
		.map(|_| {
			let v = random_vector(rng, n);
			let scale = radius / (1.0 + v.norm());
			Vec64::from_fn(n, |i| scale * v[i])
		})
		.collect()
}

/// The vector transport of the Poincaré ball is the exact parallel
/// transport, so the finite-difference Hessian check is valid.
#[test]
fn quadratic_cost_on_hyperbolic() {
	for curvature in [-1.0, -0.5] {
		check_problem(
			&Hyperbolic::<f64, B>::with_curvature(4, curvature),
			|rng| {
				QuadraticCost::<f64, B>::new(random_symmetric(rng, 4), random_vector(rng, 4), 0.0)
			},
			true,
		);
	}
}

#[test]
fn poincare_embedding() {
	for curvature in [-1.0, -0.5] {
		let space = Hyperbolic::<f64, B>::with_curvature(3, curvature);
		check_problem(
			&space,
			|rng| {
				PoincareEmbedding::<f64, B>::new(
					space.clone(),
					points_in_ball(rng, 2, 3, 0.8),
					points_in_ball(rng, 3, 3, 0.8),
				)
			},
			false,
		);
	}
}

#[test]
fn hyperbolic_logistic_regression() {
	for curvature in [-1.0, -0.5] {
		let space = Hyperbolic::<f64, B>::with_curvature(3, curvature);
		check_problem(
			&space,
			|rng| {
				let labels = (0..6)
					.map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
					.collect();
				HyperbolicLogisticRegression::<f64, B>::new(
					space.clone(),
					points_in_ball(rng, 6, 3, 0.9),
					labels,
					random_vector(rng, 3),
					0.1,
				)
			},
			false,
		);
	}
}

// ── PSD cone ────────────────────────────────────────────────────────────────

#[test]
fn nearest_correlation() {
	check_problem(
		&PSDCone::<f64, B>::new(4),
		|rng| NearestCorrelation::<f64, B>::new(&random_symmetric(rng, 4), 2.0),
		true,
	);
}

#[test]
fn max_cut_sdp() {
	check_problem(
		&PSDCone::<f64, B>::new(4),
		|rng| MaxCutSDP::<f64, B>::from_adjacency(&random_spd(rng, 4), 2.0),
		true,
	);
}

// ── Fixed rank ──────────────────────────────────────────────────────────────

/// Observed entries of a random 7×6 matrix, about half of them.
fn observed_entries(rng: &mut StdRng) -> MatrixCompletion<f64, B> {
	let a = random_matrix(rng, 7, 6);
	let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
	for j in 0..6 {
		for i in 0..7 {
			if (i * 5 + j * 3) % 2 == 0 {
				rows.push(i);
				cols.push(j);
				values.push(a[(i, j)]);
			}
		}
	}
	MatrixCompletion::new(rows, cols, values)
}

#[test]
fn matrix_completion() {
	check_problem(&FixedRank::<f64, B>::new(7, 6, 2), observed_entries, true);
}

#[test]
fn matrix_sensing() {
	check_problem(
		&FixedRank::<f64, B>::new(5, 4, 2),
		|rng| {
			let measurements: Vec<Mat64> = (0..12).map(|_| random_matrix(rng, 5, 4)).collect();
			let observations = (0..12).map(|_| common::normal(rng)).collect();
			MatrixSensing::<f64, B>::new(measurements, observations)
		},
		true,
	);
}

// ── Products ────────────────────────────────────────────────────────────────

#[test]
fn pose_estimation() {
	check_problem(
		&Product::new(Stiefel::<f64, B>::new(3, 3), Euclidean::<f64, B>::new(3)),
		|rng| PoseEstimation::<f64, B>::uniform(random_matrix(rng, 3, 7), random_matrix(rng, 3, 7)),
		false,
	);
}

#[test]
fn coupled_factorization() {
	check_problem(
		&Product::new(Stiefel::<f64, B>::new(5, 2), Stiefel::<f64, B>::new(4, 2)),
		|rng| CoupledFactorization::<f64, B>::new(random_matrix(rng, 5, 4), random_vector(rng, 2)),
		false,
	);
}
