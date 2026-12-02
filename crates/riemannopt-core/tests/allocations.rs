//! The optimisation loops do not allocate.
//!
//! A solve allocates its buffers, its workspaces and its result before and
//! after its loop, never inside: limited to more iterations, it makes
//! exactly as many allocations. Allocations are counted on the current
//! thread, so linear algebra kernels are kept sequential.

mod common;

use allocation_counter::measure;
use common::{B, Mat64, Vec64, random_matrix, random_spd, random_symmetric, random_vector, rng};
use riemannopt_core::linalg::{VectorView, parallel_policy};
use riemannopt_core::manifold::psd_cone::svec;
use riemannopt_core::manifold::{
	Euclidean, FixedRank, Grassmann, Hyperbolic, Manifold, Oblique, PSDCone, Product, SPD, Sphere,
	Stiefel,
};
use riemannopt_core::preconditioner::{
	IdentityPreconditioner, JacobiPreconditioner, LbfgsPreconditioner, Preconditioner,
};
use riemannopt_core::prelude::*;
use riemannopt_core::problem::stiefel::ICAContrast;

/// The criterion that stops after `iterations` iterations, and only then.
const fn iterations(iterations: usize) -> StoppingCriterion<f64> {
	StoppingCriterion {
		max_iterations: Some(iterations),
		max_time: None,
		max_function_evaluations: None,
		gradient_tolerance: None,
		function_tolerance: None,
		step_tolerance: None,
		target_value: None,
	}
}

/// Asserts that `solve(k)`, a solve limited to k iterations that returns the
/// iterations it made, allocates as much for a few iterations as for more.
fn assert_loop_does_not_allocate(what: &str, mut solve: impl FnMut(usize) -> usize) {
	parallel_policy::disable_parallelism();
	// A first run absorbs one-time initialisations of the process (lazy
	// statics of the linear algebra library).
	solve(2);
	let (mut few, mut many) = (0, 0);
	let few_allocations = measure(|| few = solve(2)).count_total;
	let many_allocations = measure(|| many = solve(12)).count_total;
	assert!(
		many > few,
		"{what}: stopped after {many} iterations, the loop was not exercised"
	);
	assert_eq!(
		few_allocations, many_allocations,
		"{what}: {few_allocations} allocations for {few} iterations, \
		 {many_allocations} for {many}"
	);
}

/// Runs every solver on `problem` from `x0`, without preconditioner.
fn check_solvers<M, P>(what: &str, manifold: &M, problem: &P, x0: &M::Point)
where
	M: Manifold<f64>,
	P: Problem<f64, M>,
{
	check_solvers_with(what, manifold, problem, x0, || IdentityPreconditioner);
}

/// Runs every solver on `problem` from `x0` with a fresh `preconditioner()`.
fn check_solvers_with<M, P, Pre>(
	what: &str,
	manifold: &M,
	problem: &P,
	x0: &M::Point,
	preconditioner: impl Fn() -> Pre,
) where
	M: Manifold<f64>,
	P: Problem<f64, M>,
	Pre: Preconditioner<f64, M>,
{
	let sgd = SGDConfig::new()
		.with_constant_step_size(1e-3)
		.with_momentum(MomentumMethod::Nesterov { coefficient: 0.9 });
	assert_loop_does_not_allocate(&format!("{what}, SGD"), |k| {
		SGD::new(sgd.clone())
			.solve(problem, manifold, x0, &mut preconditioner(), &iterations(k))
			.iterations
	});
	let adam = AdamConfig::new().with_learning_rate(1e-3).with_amsgrad();
	assert_loop_does_not_allocate(&format!("{what}, Adam"), |k| {
		Adam::new(adam.clone())
			.solve(problem, manifold, x0, &mut preconditioner(), &iterations(k))
			.iterations
	});
	assert_loop_does_not_allocate(&format!("{what}, L-BFGS"), |k| {
		LBFGS::with_default_config()
			.solve(problem, manifold, x0, &mut preconditioner(), &iterations(k))
			.iterations
	});
	assert_loop_does_not_allocate(&format!("{what}, CG"), |k| {
		ConjugateGradient::with_default_config()
			.solve(problem, manifold, x0, &mut preconditioner(), &iterations(k))
			.iterations
	});
	assert_loop_does_not_allocate(&format!("{what}, trust region"), |k| {
		TrustRegion::with_default_config()
			.solve(problem, manifold, x0, &mut preconditioner(), &iterations(k))
			.iterations
	});
	assert_loop_does_not_allocate(&format!("{what}, Newton"), |k| {
		Newton::with_default_config()
			.solve(problem, manifold, x0, &mut preconditioner(), &iterations(k))
			.iterations
	});
}

fn random_point<M: Manifold<f64>>(manifold: &M, seed: u64) -> M::Point {
	let mut x = manifold.allocate_point();
	manifold.random_point(&mut rng(seed), &mut x);
	x
}

#[test]
fn euclidean() {
	let manifold = Euclidean::<f64, B>::new(6);
	let x0 = Vec64::from_fn(6, |i| if i % 2 == 0 { -1.2 } else { 1.0 });
	check_solvers("Rosenbrock", &manifold, &Rosenbrock::<f64, B>::new(), &x0);
}

#[test]
fn sphere() {
	let manifold = Sphere::<f64, B>::new(30);
	let problem = RayleighQuotient::<f64, B>::new(random_symmetric(&mut rng(1), 30));
	let x0 = random_point(&manifold, 2);
	check_solvers("Rayleigh quotient", &manifold, &problem, &x0);
	let diagonal = || JacobiPreconditioner::fixed(Vec64::from_fn(30, |i| 1.0 + i as f64));
	check_solvers_with(
		"Rayleigh quotient, Jacobi",
		&manifold,
		&problem,
		&x0,
		diagonal,
	);
	let lbfgs = || LbfgsPreconditioner::new(5);
	check_solvers_with("Rayleigh quotient, L-BFGS", &manifold, &problem, &x0, lbfgs);
}

#[test]
fn stiefel() {
	let manifold = Stiefel::<f64, B>::new(8, 3);
	let problem =
		OrthogonalICA::<f64, B>::new(random_matrix(&mut rng(3), 8, 40), ICAContrast::LogCosh);
	check_solvers("ICA", &manifold, &problem, &random_point(&manifold, 4));
}

#[test]
fn grassmann() {
	let manifold = Grassmann::<f64, B>::new(10, 3);
	let problem = BrockettCost::<f64, B>::new(random_symmetric(&mut rng(5), 10));
	check_solvers("Brockett", &manifold, &problem, &random_point(&manifold, 6));
}

#[test]
fn oblique() {
	let manifold = Oblique::<f64, B>::new(6, 3);
	let mut data = rng(7);
	let a = random_matrix(&mut data, 30, 6);
	let z = random_vector(&mut data, 6);
	let b = Vec64::from_fn(30, |i| {
		(0..6).map(|j| a[(i, j)] * z[j]).sum::<f64>().powi(2)
	});
	let problem = PhaseRetrieval::<f64, B>::new(a, b);
	check_solvers(
		"phase retrieval",
		&manifold,
		&problem,
		&random_point(&manifold, 8),
	);
}

#[test]
fn spd() {
	let manifold = SPD::<f64, B>::new(4);
	let mut data = rng(9);
	let problem =
		FrechetMean::<f64, B>::uniform((0..5).map(|_| random_spd(&mut data, 4)).collect());
	check_solvers(
		"Fréchet mean",
		&manifold,
		&problem,
		&random_point(&manifold, 10),
	);
}

#[test]
fn hyperbolic() {
	let manifold = Hyperbolic::<f64, B>::new(4);
	let mut data = rng(11);
	let mut inside = |count: usize| -> Vec<Vec64> {
		(0..count)
			.map(|_| {
				let v = random_vector(&mut data, 4);
				let scale = 0.8 / (1.0 + v.norm());
				Vec64::from_fn(4, |i| scale * v[i])
			})
			.collect()
	};
	let problem = PoincareEmbedding::<f64, B>::new(manifold.clone(), inside(3), inside(5));
	check_solvers(
		"Poincaré embedding",
		&manifold,
		&problem,
		&random_point(&manifold, 12),
	);
}

/// The target is a positive definite correlation matrix, so that iterates
/// stay inside the cone, where its geometry is valid.
#[test]
fn psd_cone() {
	let manifold = PSDCone::<f64, B>::new(5);
	let s = random_spd(&mut rng(13), 5);
	let target = Mat64::from_fn(5, 5, |i, j| s[(i, j)] / (s[(i, i)] * s[(j, j)]).sqrt());
	let problem = NearestCorrelation::<f64, B>::new(&target, 2.0);
	let mut identity = manifold.allocate_point();
	svec::<f64, B>(
		&Mat64::from_fn(5, 5, |i, j| f64::from(u8::from(i == j))),
		&mut identity,
	);
	check_solvers("nearest correlation", &manifold, &problem, &identity);
}

#[test]
fn fixed_rank() {
	let manifold = FixedRank::<f64, B>::new(9, 7, 2);
	let truth = {
		let mut data = rng(15);
		let (u, v) = (
			random_matrix(&mut data, 9, 2),
			random_matrix(&mut data, 7, 2),
		);
		Mat64::from_fn(9, 7, |i, j| u[(i, 0)] * v[(j, 0)] + u[(i, 1)] * v[(j, 1)])
	};
	let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
	for j in 0..7 {
		for i in 0..9 {
			if (i + 2 * j) % 3 != 0 {
				rows.push(i);
				cols.push(j);
				values.push(truth[(i, j)]);
			}
		}
	}
	let problem = MatrixCompletion::<f64, B>::new(rows, cols, values);
	check_solvers(
		"matrix completion",
		&manifold,
		&problem,
		&random_point(&manifold, 16),
	);
}

#[test]
fn product() {
	let manifold = Product::new(Stiefel::<f64, B>::new(3, 3), Euclidean::<f64, B>::new(3));
	let mut data = rng(17);
	let sources = random_matrix(&mut data, 3, 10);
	let targets = random_matrix(&mut data, 3, 10);
	let problem = PoseEstimation::<f64, B>::uniform(sources, targets);
	check_solvers(
		"pose estimation",
		&manifold,
		&problem,
		&random_point(&manifold, 18),
	);
}
