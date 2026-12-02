//! Automatically differentiated problems against the analytic problems of
//! the core crate, on manifolds of vectors, of matrices, and on products.
//!
//! The costs and gradients agree to rounding. The Hessian-vector products
//! of the automatic problems are central differences of their exact
//! gradients, accurate to about ε^{2/3} ≈ 4e-11 relative: they agree with
//! the analytic ones to 1e-7.

mod common;

use riemannopt_autodiff::{AdSession, AutoDiffProblem, Function, MVar, SVar, Shape, VVar};
use riemannopt_core::linalg::{MatrixOps, VectorOps};
use riemannopt_core::manifold::{Euclidean, Grassmann, Manifold, Product, Sphere, Stiefel};
use riemannopt_core::preconditioner::IdentityPreconditioner;
use riemannopt_core::problem::Problem;
use riemannopt_core::problem::check::{gradient_error, hessian_error};
use riemannopt_core::problem::grassmann::BrockettCost;
use riemannopt_core::problem::product::PoseEstimation;
use riemannopt_core::problem::sphere::RayleighQuotient;
use riemannopt_core::solver::{
	LBFGS, LBFGSConfig, Solver, StoppingCriterion, TerminationReason, TrustRegion,
};

use common::{B, Mat64, Vec64, random_matrix, random_vector, rng};

type Pose = Product<Stiefel<f64, B>, Euclidean<f64, B>>;

/// A symmetric matrix of eigenvalues 1, …, n.
fn symmetric_with_spectrum(n: usize, seed: u64) -> Mat64 {
	let mut q = Stiefel::<f64, B>::new(n, n).allocate_point();
	Stiefel::<f64, B>::new(n, n).random_point(&mut rng(seed), &mut q);
	let scaled = Mat64::from_fn(n, n, |i, j| q[(i, j)] * (j + 1) as f64);
	let mut a = Mat64::zeros(n, n);
	a.gemm_bt(1.0, scaled.as_view(), q.as_view(), 0.0);
	Mat64::from_fn(n, n, |i, j| f64::midpoint(a[(i, j)], a[(j, i)]))
}

// ── Costs ─────────────────────────────────────────────────────────────

/// xᵀAx, as `RayleighQuotient`.
fn rayleigh(a: &Mat64) -> impl Fn(&mut AdSession<f64, B>, VVar) -> SVar + Send + Sync + '_ {
	move |s, x| {
		let a = s.constant_matrix(a);
		let ax = s.mat_vec(a, x);
		s.dot(x, ax)
	}
}

/// −tr(XᵀAX), as `BrockettCost`.
fn brockett(a: &Mat64) -> impl Fn(&mut AdSession<f64, B>, MVar) -> SVar + Send + Sync + '_ {
	move |s, x| {
		let a = s.constant_matrix(a);
		let ax = s.matmul(a, x);
		let trace = s.dot(x, ax);
		s.neg(trace)
	}
}

/// The data of a pose estimation: sources, targets and weights.
struct PoseData {
	sources: Mat64,
	targets: Mat64,
	weights: Vec64,
}

/// ½ Σⱼ wⱼ ‖R sⱼ + t − tⱼ‖², as `PoseEstimation`: R S + t1ᵀ − T, weighted
/// column by column through the Hadamard product with 1wᵀ.
fn pose(
	data: &PoseData,
) -> impl Fn(&mut AdSession<f64, B>, (MVar, VVar)) -> SVar + Send + Sync + '_ {
	move |s, (r, t)| {
		let m = data.weights.nrows();
		let sources = s.constant_matrix(&data.sources);
		let targets = s.constant_matrix(&data.targets);
		let ones = s.constant_vector(&Vec64::from_fn(m, |_| 1.0));
		let column_weights = s.constant_matrix(&Mat64::from_fn(3, m, |_, j| data.weights[j]));
		let rs = s.matmul(r, sources);
		let shift = s.outer(t, ones);
		let moved = s.add(rs, shift);
		let residuals = s.sub(moved, targets);
		let weighted = s.mul(residuals, column_weights);
		let total = s.dot(weighted, residuals);
		let half = s.constant_scalar(0.5);
		s.mul(half, total)
	}
}

fn pose_data(seed: u64) -> PoseData {
	let mut rng = rng(seed);
	PoseData {
		sources: random_matrix(&mut rng, 3, 7),
		targets: random_matrix(&mut rng, 3, 7),
		weights: Vec64::from_fn(7, |j| 0.5 + j as f64 / 7.0),
	}
}

// ── Comparisons ───────────────────────────────────────────────────────

/// ‖a − b‖ₓ / max(1, ‖b‖ₓ).
fn tangent_error<M: Manifold<f64>>(
	manifold: &M,
	x: &M::Point,
	a: &M::TangentVector,
	b: &M::TangentVector,
	ws: &mut M::Workspace,
) -> f64 {
	let mut difference = a.clone();
	manifold.axpy_tangent(-1.0, b, &mut difference);
	manifold.norm(x, &difference, ws) / manifold.norm(x, b, ws).max(1.0)
}

/// Compares `actual` with `expected` at random points of `manifold`.
fn compare<M, P, Q>(manifold: &M, expected: &P, actual: &Q, seed: u64)
where
	M: Manifold<f64>,
	P: Problem<f64, M>,
	Q: Problem<f64, M>,
{
	let mut rng = rng(seed);
	let mut x = manifold.allocate_point();
	manifold.random_point(&mut rng, &mut x);
	let (mut ws_expected, mut ws_actual) = (
		expected.create_workspace(manifold, &x),
		actual.create_workspace(manifold, &x),
	);
	let mut ws = manifold.create_workspace(&x);
	let mut v = manifold.allocate_tangent();
	let [mut g, mut g_expected, mut h, mut h_expected] =
		std::array::from_fn(|_| manifold.allocate_tangent());
	for _ in 0..3 {
		manifold.random_point(&mut rng, &mut x);
		manifold.random_tangent(&x, &mut rng, &mut v);
		let cost = actual.cost_and_gradient(manifold, &x, &mut g, &mut ws_actual, &mut ws);
		let cost_expected =
			expected.cost_and_gradient(manifold, &x, &mut g_expected, &mut ws_expected, &mut ws);
		assert!(
			(cost - cost_expected).abs() <= 1e-12 * cost_expected.abs().max(1.0),
			"cost {cost} instead of {cost_expected}"
		);
		let error = tangent_error(manifold, &x, &g, &g_expected, &mut ws);
		assert!(error < 1e-12, "gradient off by {error:e}");
		actual.riemannian_hessian_vector_product(manifold, &x, &v, &mut h, &mut ws_actual, &mut ws);
		expected.riemannian_hessian_vector_product(
			manifold,
			&x,
			&v,
			&mut h_expected,
			&mut ws_expected,
			&mut ws,
		);
		let error = tangent_error(manifold, &x, &h, &h_expected, &mut ws);
		assert!(error < 1e-7, "Hessian-vector product off by {error:e}");
	}
}

#[test]
fn costs_of_vectors_match_the_rayleigh_quotient() {
	let a = random_matrix(&mut rng(20), 6, 6);
	let sphere = Sphere::<f64, B>::new(6);
	let expected = RayleighQuotient::<f64, B>::new(Mat64::from_fn(6, 6, |i, j| {
		f64::midpoint(a[(i, j)], a[(j, i)])
	}));
	let x = sphere.allocate_point();
	compare(&sphere, &expected, &AutoDiffProblem::new(rayleigh(&a)), 21);
	compare(
		&sphere,
		&expected,
		&AutoDiffProblem::dynamic(rayleigh(&a)),
		22,
	);
	let function = Function::record(&x, rayleigh(&a));
	compare(
		&sphere,
		&expected,
		&AutoDiffProblem::from_function(function),
		23,
	);
}

#[test]
fn costs_of_matrices_match_the_brockett_cost() {
	let a = random_matrix(&mut rng(24), 6, 6);
	let symmetric = Mat64::from_fn(6, 6, |i, j| f64::midpoint(a[(i, j)], a[(j, i)]));
	let expected = BrockettCost::<f64, B>::new(symmetric);
	let stiefel = Stiefel::<f64, B>::new(6, 3);
	compare(&stiefel, &expected, &AutoDiffProblem::new(brockett(&a)), 25);
	compare(
		&stiefel,
		&expected,
		&AutoDiffProblem::dynamic(brockett(&a)),
		26,
	);
	let grassmann = Grassmann::<f64, B>::new(6, 3);
	compare(
		&grassmann,
		&expected,
		&AutoDiffProblem::new(brockett(&a)),
		27,
	);
}

#[test]
fn costs_of_pairs_match_pose_estimation() {
	let data = pose_data(28);
	let expected = PoseEstimation::<f64, B>::new(
		data.sources.clone(),
		data.targets.clone(),
		data.weights.clone(),
	);
	let manifold: Pose = Product::new(Stiefel::new(3, 3), Euclidean::new(3));
	compare(&manifold, &expected, &AutoDiffProblem::new(pose(&data)), 29);
	compare(
		&manifold,
		&expected,
		&AutoDiffProblem::dynamic(pose(&data)),
		30,
	);
}

#[test]
fn derivatives_pass_the_finite_difference_checks() {
	fn check<M: Manifold<f64>, P: Problem<f64, M>>(manifold: &M, problem: &P, seed: u64) {
		let mut rng = rng(seed);
		let (mut x, mut v) = (manifold.allocate_point(), manifold.allocate_tangent());
		manifold.random_point(&mut rng, &mut x);
		manifold.random_tangent(&x, &mut rng, &mut v);
		let error = gradient_error(problem, manifold, &x, &v);
		assert!(error < 1e-7, "gradient error {error:e}");
		let error = hessian_error(problem, manifold, &x, &v);
		assert!(error < 1e-6, "Hessian error {error:e}");
	}
	let a = random_matrix(&mut rng(31), 6, 6);
	check(
		&Sphere::<f64, B>::new(6),
		&AutoDiffProblem::new(rayleigh(&a)),
		32,
	);
	check(
		&Stiefel::<f64, B>::new(6, 2),
		&AutoDiffProblem::new(brockett(&a)),
		33,
	);
	let data = pose_data(34);
	let manifold: Pose = Product::new(Stiefel::new(3, 3), Euclidean::new(3));
	check(&manifold, &AutoDiffProblem::new(pose(&data)), 35);
}

#[test]
fn the_gradient_kept_for_hessians_follows_the_point() {
	let a = random_matrix(&mut rng(36), 5, 5);
	let sphere = Sphere::<f64, B>::new(5);
	let problem = AutoDiffProblem::new(rayleigh(&a));
	let mut rng = rng(37);
	let [mut x, mut y] = std::array::from_fn(|_| sphere.allocate_point());
	sphere.random_point(&mut rng, &mut x);
	sphere.random_point(&mut rng, &mut y);
	let mut v = sphere.allocate_tangent();
	sphere.random_tangent(&y, &mut rng, &mut v);
	let mut ws = sphere.create_workspace(&x);
	let [mut g, mut kept, mut fresh] = std::array::from_fn(|_| sphere.allocate_tangent());

	// A gradient at x, then a product at y, against a fresh workspace.
	let mut reused = problem.create_workspace(&sphere, &x);
	problem.cost_and_gradient(&sphere, &x, &mut g, &mut reused, &mut ws);
	problem.riemannian_hessian_vector_product(&sphere, &y, &v, &mut kept, &mut reused, &mut ws);
	let mut new = problem.create_workspace(&sphere, &y);
	problem.riemannian_hessian_vector_product(&sphere, &y, &v, &mut fresh, &mut new, &mut ws);
	assert_eq!(kept.as_slice(), fresh.as_slice());
}

// ── Solvers ───────────────────────────────────────────────────────────

fn converged(gradient_tolerance: f64) -> StoppingCriterion<f64> {
	StoppingCriterion::new()
		.with_max_iterations(500)
		.with_gradient_tolerance(gradient_tolerance)
}

#[test]
fn solvers_minimise_automatically_differentiated_costs() {
	// The smallest eigenvalue of A, on the sphere, by trust regions.
	let a = symmetric_with_spectrum(6, 38);
	let sphere = Sphere::<f64, B>::new(6);
	let mut x0 = sphere.allocate_point();
	sphere.random_point(&mut rng(39), &mut x0);
	let result = TrustRegion::with_default_config().solve(
		&AutoDiffProblem::new(rayleigh(&a)),
		&sphere,
		&x0,
		&mut IdentityPreconditioner,
		&converged(1e-10),
	);
	assert_eq!(result.termination_reason, TerminationReason::Converged);
	assert!((result.value - 1.0).abs() < 1e-12);

	// The sum of the two largest eigenvalues, on St(6, 2), by L-BFGS.
	let stiefel = Stiefel::<f64, B>::new(6, 2);
	let mut x0 = stiefel.allocate_point();
	stiefel.random_point(&mut rng(40), &mut x0);
	let result = LBFGS::new(LBFGSConfig::default()).solve(
		&AutoDiffProblem::new(brockett(&a)),
		&stiefel,
		&x0,
		&mut IdentityPreconditioner,
		&converged(1e-8),
	);
	assert_eq!(result.termination_reason, TerminationReason::Converged);
	assert!((result.value + 11.0).abs() < 1e-12);
}

#[test]
fn trust_regions_recover_a_pose() {
	// Targets moved by a pose (R, t): the cost is 0 there, and trust
	// regions converge to it from a start in the same component of O(3).
	let manifold: Pose = Product::new(Stiefel::new(3, 3), Euclidean::new(3));
	let mut rng = rng(41);
	let mut pose_true = manifold.allocate_point();
	manifold.random_point(&mut rng, &mut pose_true);
	let sources = random_matrix(&mut rng, 3, 7);
	let mut targets = Mat64::zeros(3, 7);
	targets.gemm(1.0, pose_true.0.as_view(), sources.as_view(), 0.0);
	let targets = Mat64::from_fn(3, 7, |i, j| targets[(i, j)] + pose_true.1[i]);
	let data = PoseData {
		sources,
		targets,
		weights: Vec64::from_fn(7, |_| 1.0),
	};
	let (mut direction, mut x0) = (manifold.allocate_tangent(), manifold.allocate_point());
	manifold.random_tangent(&pose_true, &mut rng, &mut direction);
	manifold.scale_tangent(0.3, &mut direction);
	let mut ws = manifold.create_workspace(&pose_true);
	manifold.retract(&pose_true, &direction, &mut x0, &mut ws);

	let result = TrustRegion::with_default_config().solve(
		&AutoDiffProblem::new(pose(&data)),
		&manifold,
		&x0,
		&mut IdentityPreconditioner,
		&converged(1e-10),
	);
	assert_eq!(result.termination_reason, TerminationReason::Converged);
	assert!(result.value < 1e-20, "cost {}", result.value);
	let r_error = (0..3)
		.flat_map(|i| (0..3).map(move |j| (i, j)))
		.map(|(i, j)| (result.point.0[(i, j)] - pose_true.0[(i, j)]).abs())
		.fold(0.0, f64::max);
	assert!(r_error < 1e-9, "rotation off by {r_error:e}");
}

// ── Dynamic costs ─────────────────────────────────────────────────────

/// Σᵢ h(xᵢ) for the Huber function h(r) = r²/2 if |r| ≤ 1, |r| − ½
/// otherwise, branching on the value of each entry.
fn huber(s: &mut AdSession<f64, B>, x: VVar) -> SVar {
	let Shape::Vector(n) = s.shape(x) else {
		unreachable!("a vector")
	};
	let half = s.constant_scalar(0.5);
	let mut total = s.constant_scalar(0.0);
	for i in 0..n {
		let r = s.element(x, i);
		let h = if s.value(r).abs() <= 1.0 {
			let square = s.square(r);
			s.mul(half, square)
		} else {
			let absolute = s.abs(r);
			s.sub(absolute, half)
		};
		total = s.add(total, h);
	}
	total
}

#[test]
fn a_dynamic_cost_may_branch_on_values() {
	let euclidean = Euclidean::<f64, B>::new(4);
	let problem = AutoDiffProblem::dynamic(huber);
	let x = Vec64::from_fn(4, |i| [0.5, -2.0, 0.1, 3.0][i]);
	let mut ws = problem.create_workspace(&euclidean, &x);
	let mut ews = euclidean.create_workspace(&x);
	let mut gradient = euclidean.allocate_tangent();
	let cost = problem.cost_and_gradient(&euclidean, &x, &mut gradient, &mut ws, &mut ews);
	assert!((cost - (0.125 + 1.5 + 0.005 + 2.5)).abs() < 1e-15);
	assert_eq!(gradient.as_slice(), &[0.5, -1.0, 0.1, 1.0]);
}

#[test]
#[should_panic(
	expected = "a tracing session does not evaluate the values that depend on its inputs"
)]
fn a_compiled_cost_cannot_branch_on_values() {
	let euclidean = Euclidean::<f64, B>::new(4);
	let problem = AutoDiffProblem::new(huber);
	let x = random_vector(&mut rng(42), 4);
	let _ = problem.create_workspace(&euclidean, &x);
}
