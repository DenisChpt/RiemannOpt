//! Convergence of every solver on problems with a known solution.

mod common;

use common::{
	B, Mat64, Vec64, eigenvalues, random_matrix, random_spd, random_symmetric, random_vector, rng,
};
use riemannopt_core::linalg::{DecompositionOps, MatrixOps, MatrixView, VectorOps};
use riemannopt_core::manifold::{
	Euclidean, FixedRank, Grassmann, Manifold, Oblique, SPD, Sphere, Stiefel,
};
use riemannopt_core::preconditioner::{
	IdentityPreconditioner, JacobiPreconditioner, LbfgsPreconditioner,
};
use riemannopt_core::prelude::*;
use riemannopt_core::solver::TerminationReason;

fn stopping(max_iterations: usize, gradient_tolerance: f64) -> StoppingCriterion<f64> {
	StoppingCriterion::new()
		.with_max_iterations(max_iterations)
		.with_gradient_tolerance(gradient_tolerance)
}

fn solve<S, M, P>(
	solver: &mut S,
	problem: &P,
	manifold: &M,
	x0: &M::Point,
	stop: &StoppingCriterion<f64>,
) -> SolverResult<f64, M::Point>
where
	S: Solver<f64>,
	M: Manifold<f64>,
	P: Problem<f64, M>,
{
	solver.solve(problem, manifold, x0, &mut IdentityPreconditioner, stop)
}

fn assert_converged<P>(result: &SolverResult<f64, P>, what: &str) {
	assert!(
		result.converged,
		"{what}: stopped with {:?} after {} iterations, ‖grad‖ = {:?}",
		result.termination_reason, result.iterations, result.gradient_norm
	);
}

fn random_point<M: Manifold<f64>>(manifold: &M, seed: u64) -> M::Point {
	let mut x = manifold.allocate_point();
	manifold.random_point(&mut rng(seed), &mut x);
	x
}

// ── Rosenbrock: minimum f = 0 at (1, 1) ─────────────────────────────────────

fn rosenbrock_start() -> Vec64 {
	Vec64::from_slice(&[-1.2, 1.0])
}

fn assert_rosenbrock_minimum(result: &SolverResult<f64, Vec64>, what: &str) {
	assert_converged(result, what);
	for i in 0..2 {
		assert!(
			(result.point[i] - 1.0).abs() < 1e-6,
			"{what}: x = {:?}",
			result.point
		);
	}
}

#[test]
fn lbfgs_minimises_rosenbrock() {
	let result = solve(
		&mut LBFGS::with_default_config(),
		&Rosenbrock::<f64, B>::new(),
		&Euclidean::<f64, B>::new(2),
		&rosenbrock_start(),
		&stopping(500, 1e-9),
	);
	assert_rosenbrock_minimum(&result, "L-BFGS");
}

#[test]
fn conjugate_gradient_minimises_rosenbrock() {
	let result = solve(
		&mut ConjugateGradient::with_default_config(),
		&Rosenbrock::<f64, B>::new(),
		&Euclidean::<f64, B>::new(2),
		&rosenbrock_start(),
		&stopping(5000, 1e-9),
	);
	assert_rosenbrock_minimum(&result, "CG");
}

#[test]
fn trust_region_minimises_rosenbrock() {
	let result = solve(
		&mut TrustRegion::with_default_config(),
		&Rosenbrock::<f64, B>::new(),
		&Euclidean::<f64, B>::new(2),
		&rosenbrock_start(),
		&stopping(500, 1e-9),
	);
	assert_rosenbrock_minimum(&result, "Trust region");
}

#[test]
fn newton_minimises_rosenbrock_from_nearby_point() {
	let x0 = Vec64::from_slice(&[0.8, 0.7]);
	let result = solve(
		&mut Newton::with_default_config(),
		&Rosenbrock::<f64, B>::new(),
		&Euclidean::<f64, B>::new(2),
		&x0,
		&stopping(100, 1e-9),
	);
	assert_rosenbrock_minimum(&result, "Newton");
}

#[test]
fn adam_decreases_rosenbrock() {
	let config = AdamConfig {
		learning_rate: 0.01,
		..Default::default()
	};
	let result = solve(
		&mut Adam::new(config),
		&Rosenbrock::<f64, B>::new(),
		&Euclidean::<f64, B>::new(2),
		&rosenbrock_start(),
		&stopping(20_000, 1e-6),
	);
	assert!(result.value < 1e-3, "Adam: f = {:e}", result.value);
}

// ── Strictly convex quadratics: x* = −A⁻¹b ──────────────────────────────────

fn quadratic(seed: u64, n: usize) -> (QuadraticCost<f64, B>, Vec64) {
	let mut rng = rng(seed);
	let a = random_spd(&mut rng, n);
	let b = random_vector(&mut rng, n);
	let mut a_inv = Mat64::zeros(n, n);
	assert!(a.inverse(&mut a_inv));
	let x_star = Vec64::from_fn(n, |i| -(0..n).map(|j| a_inv[(i, j)] * b[j]).sum::<f64>());
	(QuadraticCost::new(a, b, 0.0), x_star)
}

fn assert_close(x: &Vec64, y: &Vec64, tol: f64, what: &str) {
	let err = (0..x.nrows())
		.map(|i| (x[i] - y[i]).powi(2))
		.sum::<f64>()
		.sqrt();
	assert!(err < tol, "{what}: ‖x − x*‖ = {err:e}");
}

#[test]
fn lbfgs_solves_quadratic() {
	let (problem, x_star) = quadratic(1, 6);
	let result = solve(
		&mut LBFGS::with_default_config(),
		&problem,
		&Euclidean::<f64, B>::new(6),
		&Vec64::zeros(6),
		&stopping(500, 1e-10),
	);
	assert_converged(&result, "L-BFGS");
	assert_close(&result.point, &x_star, 1e-8, "L-BFGS");
}

#[test]
fn sgd_solves_quadratic() {
	let (problem, x_star) = quadratic(2, 3);
	let config = SGDConfig {
		step_size: riemannopt_core::solver::sgd::StepSizeSchedule::Constant(0.1),
		..SGDConfig::new()
	};
	let result = solve(
		&mut SGD::new(config),
		&problem,
		&Euclidean::<f64, B>::new(3),
		&Vec64::zeros(3),
		&stopping(20_000, 1e-8),
	);
	assert_converged(&result, "SGD");
	assert_close(&result.point, &x_star, 1e-6, "SGD");
}

#[test]
fn lbfgs_matches_ridge_normal_equations() {
	let (m, n, lambda) = (20, 4, 0.3);
	let mut rng = rng(3);
	let x = random_matrix(&mut rng, m, n);
	let y = random_vector(&mut rng, m);
	// (XᵀX + λ m I) w* = Xᵀy
	let mut normal = Mat64::zeros(n, n);
	normal.gemm_at(1.0, x.as_view(), x.as_view(), 0.0);
	for i in 0..n {
		normal[(i, i)] += lambda * m as f64;
	}
	let mut normal_inv = Mat64::zeros(n, n);
	assert!(normal.inverse(&mut normal_inv));
	let xty = Vec64::from_fn(n, |j| (0..m).map(|i| x[(i, j)] * y[i]).sum());
	let w_star = Vec64::from_fn(n, |i| (0..n).map(|j| normal_inv[(i, j)] * xty[j]).sum());

	let problem = RidgeRegression::<f64, B>::new(x, y, lambda);
	let result = solve(
		&mut LBFGS::with_default_config(),
		&problem,
		&Euclidean::<f64, B>::new(n),
		&Vec64::zeros(n),
		&stopping(500, 1e-12),
	);
	assert_converged(&result, "L-BFGS");
	assert_close(&result.point, &w_star, 1e-9, "L-BFGS");
}

#[test]
fn adam_fits_separable_logistic_regression() {
	let m = 20;
	let x = Mat64::from_fn(m, 2, |i, j| match (j, i < m / 2) {
		(0, true) => 1.0 + 0.1 * i as f64,
		(0, false) => -1.0 - 0.1 * (i - m / 2) as f64,
		_ => 0.1 * i as f64 - 0.5,
	});
	let y = Vec64::from_fn(m, |i| if i < m / 2 { 1.0 } else { -1.0 });
	let problem = LogisticRegression::<f64, B>::new(x, y, 1.0);
	let config = AdamConfig {
		learning_rate: 0.05,
		..Default::default()
	};
	let result = solve(
		&mut Adam::new(config),
		&problem,
		&Euclidean::<f64, B>::new(2),
		&Vec64::zeros(2),
		&stopping(10_000, 1e-6),
	);
	assert_converged(&result, "Adam");
}

// ── Eigenvalue problems on the sphere: min = λ_min ──────────────────────────

fn rayleigh(seed: u64, n: usize) -> (RayleighQuotient<f64, B>, Mat64, f64) {
	let a = random_spd(&mut rng(seed), n);
	let lambda_min = eigenvalues(&a)[0];
	(RayleighQuotient::new(a.clone()), a, lambda_min)
}

#[test]
fn lbfgs_finds_smallest_eigenpair() {
	let (problem, a, lambda_min) = rayleigh(4, 8);
	let sphere = Sphere::<f64, B>::new(8);
	let result = solve(
		&mut LBFGS::with_default_config(),
		&problem,
		&sphere,
		&random_point(&sphere, 5),
		&stopping(500, 1e-10),
	);
	assert_converged(&result, "L-BFGS");
	assert!(
		(result.value - lambda_min).abs() < 1e-10,
		"L-BFGS: f = {}, λ_min = {lambda_min}",
		result.value
	);
	let ax = a.mat_vec(&result.point);
	let residual = (0..8)
		.map(|i| (ax[i] - result.value * result.point[i]).powi(2))
		.sum::<f64>()
		.sqrt();
	assert!(residual < 1e-8, "L-BFGS: ‖Ax − λx‖ = {residual:e}");
}

#[test]
fn trust_region_finds_smallest_eigenvalue() {
	let (problem, _, lambda_min) = rayleigh(6, 8);
	let sphere = Sphere::<f64, B>::new(8);
	let result = solve(
		&mut TrustRegion::with_default_config(),
		&problem,
		&sphere,
		&random_point(&sphere, 7),
		&stopping(200, 1e-10),
	);
	assert_converged(&result, "Trust region");
	assert!(
		(result.value - lambda_min).abs() < 1e-10,
		"Trust region: f = {}, λ_min = {lambda_min}",
		result.value
	);
}

/// Near the minimiser f no longer changes in floating point, and a line
/// search on its values alone stalls at gradients of the order of
/// √ε‖A‖ ≈ 10⁻⁷. Reading φ' instead, CG reaches gradients a hundred times
/// the rounding error of the gradient, ε‖A‖ ≈ 10⁻¹⁵ (‖A‖ < 5).
#[test]
fn conjugate_gradient_finds_smallest_eigenvalue() {
	let (problem, _, lambda_min) = rayleigh(8, 8);
	let sphere = Sphere::<f64, B>::new(8);
	let result = solve(
		&mut ConjugateGradient::with_default_config(),
		&problem,
		&sphere,
		&random_point(&sphere, 9),
		&stopping(2000, 1e-13),
	);
	assert_converged(&result, "CG");
	// Both values carry rounding errors of the order of ε‖A‖.
	assert!(
		(result.value - lambda_min).abs() < 1e-14,
		"CG: f = {}, λ_min = {lambda_min}",
		result.value
	);
}

/// −f* is the spectral upper bound n·λ_max(L)/4 on the maximum cut.
#[test]
fn trust_region_reaches_max_cut_spectral_bound() {
	let n = 7;
	let w = random_spd(&mut rng(23), n);
	let mut laplacian = Mat64::from_fn(n, n, |i, j| -w[(i, j)]);
	for i in 0..n {
		laplacian[(i, i)] += (0..n).map(|j| w[(i, j)]).sum::<f64>();
	}
	let bound = n as f64 * eigenvalues(&laplacian)[n - 1] / 4.0;
	let sphere = Sphere::<f64, B>::new(n);
	let result = solve(
		&mut TrustRegion::with_default_config(),
		&MaxCutSphere::<f64, B>::from_adjacency(&w),
		&sphere,
		&random_point(&sphere, 24),
		&stopping(200, 1e-10),
	);
	assert_converged(&result, "Trust region");
	assert!(
		(result.value + bound).abs() < 1e-9,
		"f = {}, expected {}",
		result.value,
		-bound
	);
}

#[test]
fn spherical_kmeans_points_to_data_direction() {
	let data_sum = Vec64::from_slice(&[3.0, 6.0, 9.0]);
	let norm = (9.0_f64 + 36.0 + 81.0).sqrt();
	let problem = SphericalKMeans::<f64, B>::from_data_sum(data_sum);
	let sphere = Sphere::<f64, B>::new(3);
	let result = solve(
		&mut LBFGS::with_default_config(),
		&problem,
		&sphere,
		&random_point(&sphere, 10),
		&stopping(200, 1e-10),
	);
	assert_converged(&result, "L-BFGS");
	assert!(
		(result.value + norm).abs() < 1e-10,
		"f = {}, expected {}",
		result.value,
		-norm
	);
}

// ── Subspace problems ───────────────────────────────────────────────────────

/// min −tr(XᵀAX) over Gr(n, p) is −(sum of the p largest eigenvalues).
#[test]
fn lbfgs_finds_dominant_subspace_on_grassmann() {
	let (n, p) = (8, 3);
	let a = random_spd(&mut rng(11), n);
	let eig = eigenvalues(&a);
	let expected: f64 = -eig[n - p..].iter().sum::<f64>();
	let grassmann = Grassmann::<f64, B>::new(n, p);
	let result = solve(
		&mut LBFGS::with_default_config(),
		&BrockettCost::<f64, B>::new(a),
		&grassmann,
		&random_point(&grassmann, 12),
		&stopping(500, 1e-9),
	);
	assert_converged(&result, "L-BFGS");
	assert!(
		(result.value - expected).abs() < 1e-9,
		"f = {}, expected {expected}",
		result.value
	);
}

/// Cost-based line searches cannot certify a decrease below the rounding
/// error ε|f| of the cost, which caps the reachable gradient norm at about
/// (ε|f| L)^{1/2} for a curvature L (here ≈ 5·10⁻⁷): CG is asked for 10⁻⁶ and
/// checked against the exact minimum ½(‖D‖²_F − λ₁ − λ₂), λ the eigenvalues
/// of DDᵀ.
#[test]
fn conjugate_gradient_solves_pca_on_grassmann() {
	let data = random_matrix(&mut rng(13), 6, 30);
	let mut ddt = Mat64::zeros(6, 6);
	ddt.gemm_bt(1.0, data.as_view(), data.as_view(), 0.0);
	let eig = eigenvalues(&ddt);
	let expected = 0.5 * (MatrixView::frobenius_dot(&data, &data) - eig[5] - eig[4]);
	let grassmann = Grassmann::<f64, B>::new(6, 2);
	let result = solve(
		&mut ConjugateGradient::with_default_config(),
		&RobustPCA::<f64, B>::pca(data),
		&grassmann,
		&random_point(&grassmann, 14),
		&stopping(1000, 1e-6),
	);
	assert_converged(&result, "CG");
	assert!(
		(result.value - expected).abs() < 1e-10 * expected,
		"f = {}, expected {expected}",
		result.value
	);
}

#[test]
fn lbfgs_solves_procrustes_on_stiefel() {
	let mut rng = rng(15);
	let problem = OrthogonalProcrustes::<f64, B>::new(
		random_matrix(&mut rng, 10, 5),
		random_matrix(&mut rng, 10, 2),
	);
	let stiefel = Stiefel::<f64, B>::new(5, 2);
	let result = solve(
		&mut LBFGS::with_default_config(),
		&problem,
		&stiefel,
		&random_point(&stiefel, 16),
		&stopping(500, 1e-8),
	);
	assert_converged(&result, "L-BFGS");
}

#[test]
fn conjugate_gradient_solves_procrustes_on_stiefel() {
	let mut rng = rng(17);
	let problem = OrthogonalProcrustes::<f64, B>::new(
		random_matrix(&mut rng, 10, 5),
		random_matrix(&mut rng, 10, 2),
	);
	let stiefel = Stiefel::<f64, B>::new(5, 2);
	let result = solve(
		&mut ConjugateGradient::with_default_config(),
		&problem,
		&stiefel,
		&random_point(&stiefel, 18),
		&stopping(2000, 1e-6),
	);
	assert_converged(&result, "CG");
}

/// The weighted Brockett cost on St(n, p) is minimised by the eigenvectors of
/// the p largest eigenvalues, ordered by the weights.
#[test]
fn trust_region_solves_ordered_brockett_on_stiefel() {
	let (n, p) = (6, 2);
	let a = random_spd(&mut rng(19), n);
	let stiefel = Stiefel::<f64, B>::new(n, p);
	let problem = OrderedBrockett::<f64, B>::with_default_weights(a, p);
	let result = solve(
		&mut TrustRegion::with_default_config(),
		&problem,
		&stiefel,
		&random_point(&stiefel, 20),
		&stopping(200, 1e-9),
	);
	assert_converged(&result, "Trust region");
}

#[test]
fn lbfgs_solves_dictionary_learning_on_oblique() {
	let mut rng = rng(21);
	let problem = DictionaryLearning::<f64, B>::new(
		&random_matrix(&mut rng, 4, 12),
		&random_matrix(&mut rng, 3, 12),
	);
	let oblique = Oblique::<f64, B>::new(4, 3);
	let result = solve(
		&mut LBFGS::with_default_config(),
		&problem,
		&oblique,
		&random_point(&oblique, 22),
		&stopping(2000, 1e-8),
	);
	assert_converged(&result, "L-BFGS");
}

/// The Karcher mean of two SPD matrices is their geometric mean A # B, the
/// midpoint Exp_A(½ Log_A(B)) of the geodesic joining them.
#[test]
fn lbfgs_finds_geometric_mean_of_two_spd_matrices() {
	let n = 4;
	let mut rng = rng(25);
	let (a, b) = (random_spd(&mut rng, n), random_spd(&mut rng, n));
	let spd = SPD::<f64, B>::new(n);
	let mut ws = spd.create_workspace(&a);
	let mut log = Mat64::zeros(n, n);
	spd.log_map(&a, &b, &mut log, &mut ws);
	log.scale_mut(0.5);
	let mut mean = Mat64::zeros(n, n);
	spd.exp_map(&a, &log, &mut mean, &mut ws);

	let problem = FrechetMean::<f64, B>::uniform(vec![a, b]);
	let result = solve(
		&mut LBFGS::with_default_config(),
		&problem,
		&spd,
		&random_point(&spd, 26),
		&stopping(200, 1e-10),
	);
	assert_converged(&result, "L-BFGS");
	let err = spd.distance(&result.point, &mean);
	assert!(err < 1e-8, "d(P, A # B) = {err:e}");
}

/// A rank-2 12×10 matrix is recovered exactly from 70% of its entries.
#[test]
fn trust_region_completes_a_low_rank_matrix() {
	let (m, n, k) = (12, 10, 2);
	let mut rng = rng(27);
	let (a, b) = (random_matrix(&mut rng, m, k), random_matrix(&mut rng, n, k));
	let mut truth = Mat64::zeros(m, n);
	truth.gemm_bt(1.0, a.as_view(), b.as_view(), 0.0);
	let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
	for j in 0..n {
		for i in 0..m {
			if common::normal(&mut rng) < 0.52 {
				rows.push(i);
				cols.push(j);
				values.push(truth[(i, j)]);
			}
		}
	}
	let manifold = FixedRank::<f64, B>::new(m, n, k);
	let problem = MatrixCompletion::<f64, B>::new(rows, cols, values);
	let result = solve(
		&mut TrustRegion::with_default_config(),
		&problem,
		&manifold,
		&random_point(&manifold, 28),
		&stopping(300, 1e-12),
	);
	assert_converged(&result, "Trust region");
	let mut error = manifold.to_matrix(&result.point);
	error.sub_assign(&truth);
	let relative = MatrixView::norm(&error) / MatrixView::norm(&truth);
	assert!(relative < 1e-9, "‖X − X*‖/‖X*‖ = {relative:e}");
}

// ── Stopping criteria and preconditioning ───────────────────────────────────

/// The function tolerance compares two different iterates (it used to
/// compare the cost of the same point twice, stopping after one iteration).
#[test]
fn lbfgs_stops_on_function_tolerance_near_the_minimum() {
	let stop = StoppingCriterion {
		gradient_tolerance: None,
		..StoppingCriterion::new()
			.with_max_iterations(500)
			.with_function_tolerance(1e-14)
	};
	let result = solve(
		&mut LBFGS::with_default_config(),
		&Rosenbrock::<f64, B>::new(),
		&Euclidean::<f64, B>::new(2),
		&rosenbrock_start(),
		&stop,
	);
	assert_eq!(
		result.termination_reason,
		TerminationReason::FunctionTolerance
	);
	assert!(
		result.iterations > 10,
		"stopped after {} iterations",
		result.iterations
	);
	assert!(result.value < 1e-10, "f = {:e}", result.value);
}

/// Every budget applies even when tolerances are set.
#[test]
fn evaluation_budget_applies_alongside_tolerances() {
	let stop = StoppingCriterion::new()
		.with_max_iterations(10_000)
		.with_gradient_tolerance(1e-300)
		.with_function_tolerance(1e-300)
		.with_target_value(-1.0)
		.with_max_function_evaluations(30);
	let result = solve(
		&mut ConjugateGradient::with_default_config(),
		&Rosenbrock::<f64, B>::new(),
		&Euclidean::<f64, B>::new(2),
		&rosenbrock_start(),
		&stop,
	);
	assert_eq!(
		result.termination_reason,
		TerminationReason::MaxFunctionEvaluations
	);
	assert!(result.function_evaluations >= 30 && result.function_evaluations < 60);
}

/// A diagonal quadratic with condition number 10⁴: the exact Jacobi
/// preconditioner makes the preconditioned problem perfectly conditioned.
fn badly_scaled_quadratic() -> (QuadraticCost<f64, B>, Vec64, Vec64) {
	let n = 8;
	let diag = Vec64::from_fn(n, |i| 10f64.powf(4.0 * i as f64 / (n - 1) as f64));
	let a = Mat64::from_fn(n, n, |i, j| if i == j { diag[i] } else { 0.0 });
	let b = Vec64::from_fn(n, |i| 1.0 + i as f64);
	let x_star = Vec64::from_fn(n, |i| -b[i] / diag[i]);
	(QuadraticCost::new(a, b, 0.0), diag, x_star)
}

#[test]
fn trust_region_with_jacobi_preconditioner() {
	let (problem, diag, x_star) = badly_scaled_quadratic();
	let manifold = Euclidean::<f64, B>::new(8);
	let mut pre = JacobiPreconditioner::fixed(diag);
	let result = TrustRegion::with_default_config().solve(
		&problem,
		&manifold,
		&Vec64::zeros(8),
		&mut pre,
		&stopping(50, 1e-10),
	);
	assert_converged(&result, "Preconditioned trust region");
	assert_close(&result.point, &x_star, 1e-9, "Preconditioned trust region");
	assert!(result.iterations <= 10, "{} iterations", result.iterations);
}

/// Preconditioning must pay: with the exact Jacobi preconditioner CG needs
/// far fewer iterations than without.
#[test]
fn conjugate_gradient_with_jacobi_preconditioner() {
	let (problem, diag, x_star) = badly_scaled_quadratic();
	let manifold = Euclidean::<f64, B>::new(8);
	let stop = stopping(5000, 1e-10);
	let mut pre = JacobiPreconditioner::fixed(diag);
	let with = ConjugateGradient::with_default_config().solve(
		&problem,
		&manifold,
		&Vec64::zeros(8),
		&mut pre,
		&stop,
	);
	let without = solve(
		&mut ConjugateGradient::with_default_config(),
		&problem,
		&manifold,
		&Vec64::zeros(8),
		&stop,
	);
	assert_converged(&with, "Preconditioned CG");
	// ‖x − x*‖ ≤ ‖A⁻¹‖‖g‖ = ‖g‖ ≤ 10⁻¹⁰, the eigenvalues of A being ≥ 1.
	assert_close(&with.point, &x_star, 1e-10, "Preconditioned CG");
	assert!(
		4 * with.iterations < without.iterations,
		"{} iterations with the preconditioner, {} without",
		with.iterations,
		without.iterations
	);
}

/// Each preconditioned β is the original formula in the coordinates of the
/// preconditioner, so P⁻¹ = I/4 must leave every CG variant unchanged: after
/// ten iterations the two runs agree to rounding (‖g‖² is computed as ⟨g, g⟩
/// in one and (√⟨g, g⟩)² in the other, so they drift apart over many more).
/// The first step of a search is the previous one doubled: the interpolation
/// of rule I1 divides by a difference of nearby values of f, which would
/// amplify the rounding differences between the runs at every iteration.
#[test]
fn conjugate_gradient_is_invariant_under_constant_preconditioning() {
	use riemannopt_core::solver::conjugate_gradient::ConjugateGradientMethod as Method;
	let (problem, _, _) = badly_scaled_quadratic();
	let manifold = Euclidean::<f64, B>::new(8);
	let stop = stopping(10, 1e-14);
	let line_search = HagerZhangLineSearch {
		quad_step: None,
		..HagerZhangLineSearch::default()
	};
	for method in [
		Method::FletcherReeves,
		Method::PolakRibiere,
		Method::HestenesStiefel,
		Method::DaiYuan,
		Method::HagerZhang,
		Method::LiuStorey,
	] {
		let config = CGConfig::new()
			.with_method(method)
			.with_line_search(line_search);
		let plain = solve(
			&mut ConjugateGradient::new(config.clone()),
			&problem,
			&manifold,
			&Vec64::zeros(8),
			&stop,
		);
		let mut quarter = JacobiPreconditioner::fixed(Vec64::from_fn(8, |_| 4.0));
		let scaled = ConjugateGradient::new(config).solve(
			&problem,
			&manifold,
			&Vec64::zeros(8),
			&mut quarter,
			&stop,
		);
		assert_eq!(plain.iterations, 10, "{method:?}");
		assert_close(
			&scaled.point,
			&plain.point,
			1e-10,
			&format!("{method:?} with P⁻¹ = I/4"),
		);
	}
}

/// Every β is a ratio of inner products of the same degree in f, so CG
/// must not see a scaling of the cost: with f/2⁴⁰, every quantity of the
/// run is the original one times a power of two, rounded alike, and the
/// iterates must be the same. An absolute breakdown test on the
/// denominators, |den| ≤ ε, fails this: it reset β to 0 as soon as they
/// fell below 2.2 × 10⁻¹⁶, which near a minimiser they all do.
#[test]
fn conjugate_gradient_is_invariant_under_scaling_of_the_cost() {
	use riemannopt_core::solver::conjugate_gradient::ConjugateGradientMethod as Method;
	let (problem, _, _) = badly_scaled_quadratic();
	let scale = 2f64.powi(-40);
	let scaled_problem = QuadraticCost::<f64, B>::new(
		Mat64::from_fn(8, 8, |i, j| scale * problem.a[(i, j)]),
		Vec64::from_fn(8, |i| scale * problem.b[i]),
		0.0,
	);
	let manifold = Euclidean::<f64, B>::new(8);
	// No gradient tolerance: it is absolute, and would stop the scaled run
	// earlier.
	let stop = StoppingCriterion {
		gradient_tolerance: None,
		..stopping(20, 0.0)
	};
	for method in [
		Method::FletcherReeves,
		Method::PolakRibiere,
		Method::HestenesStiefel,
		Method::DaiYuan,
		Method::HagerZhang,
		Method::LiuStorey,
	] {
		let config = CGConfig::new().with_method(method);
		let plain = solve(
			&mut ConjugateGradient::new(config.clone()),
			&problem,
			&manifold,
			&Vec64::zeros(8),
			&stop,
		);
		let scaled = solve(
			&mut ConjugateGradient::new(config),
			&scaled_problem,
			&manifold,
			&Vec64::zeros(8),
			&stop,
		);
		assert_eq!(plain.iterations, 20, "{method:?}");
		assert_eq!(scaled.point, plain.point, "{method:?} on f/2⁴⁰");
	}
}

/// Fletcher–Reeves and Dai–Yuan have ‖g‖² for numerator: once the steps
/// become short, β stays close to 1 and repeats a poor direction, unless CG
/// restarts when successive gradients are far from orthogonal (Powell 1977);
/// without this test Dai–Yuan stalls on this problem. With the default
/// restarts, every β rule solves a quadratic of condition number 100 in 50
/// dimensions, A = Q diag(λ) Qᵀ for the eigenvectors Q of a random
/// symmetric matrix.
#[test]
fn every_beta_rule_solves_a_quadratic() {
	use riemannopt_core::solver::conjugate_gradient::ConjugateGradientMethod as Method;
	let n = 50;
	let mut q = Mat64::zeros(n, n);
	let mut scratch = <Mat64 as DecompositionOps<f64>>::create_eigen_scratch(n);
	let symmetric = random_symmetric(&mut rng(0), n);
	symmetric.symmetric_eigen(&mut Vec64::zeros(n), &mut q, &mut scratch);
	let lambda = |k: usize| 100f64.powf(k as f64 / (n - 1) as f64);
	// Q f(Λ) Qᵀ, symmetric to rounding: A and A⁻¹.
	let spectral = |f: &dyn Fn(f64) -> f64| {
		Mat64::from_fn(n, n, |i, j| {
			(0..n).map(|k| q[(i, k)] * f(lambda(k)) * q[(j, k)]).sum()
		})
	};
	let a = spectral(&|l| l);
	let a = Mat64::from_fn(n, n, |i, j| f64::midpoint(a[(i, j)], a[(j, i)]));
	let inverse = spectral(&f64::recip);
	let b = Vec64::from_fn(n, |i| ((7 * i + 3) % 11) as f64 - 5.0);
	let x_star = Vec64::from_fn(n, |i| -(0..n).map(|j| inverse[(i, j)] * b[j]).sum::<f64>());
	let problem = QuadraticCost::<f64, B>::new(a, b, 0.0);
	let manifold = Euclidean::<f64, B>::new(n);
	for method in [
		Method::FletcherReeves,
		Method::PolakRibiere,
		Method::HestenesStiefel,
		Method::DaiYuan,
		Method::HagerZhang,
		Method::LiuStorey,
	] {
		let result = solve(
			&mut ConjugateGradient::new(CGConfig::new().with_method(method)),
			&problem,
			&manifold,
			&Vec64::zeros(n),
			&stopping(1000, 1e-10),
		);
		let what = format!("{method:?}");
		assert_converged(&result, &what);
		// ‖x − x*‖ ≤ ‖A⁻¹‖‖g‖ ≤ 10⁻¹⁰, the eigenvalues of A being ≥ 1, and
		// x* carries an error of order ε cond(A) ‖x*‖ ≈ 10⁻¹³.
		assert_close(&result.point, &x_star, 1e-9, &what);
	}
}

/// By default CG restarts every n iterations, n the dimension of the
/// manifold: 2 on the Rosenbrock function of the plane, which CG takes more
/// than 2 iterations to minimise. Powell's test is disabled, which would
/// restart CG before.
#[test]
fn conjugate_gradient_restarts_every_dimension_by_default() {
	let run = |restart_period| {
		let config = CGConfig {
			restart_period,
			orth_value: f64::INFINITY,
			..CGConfig::new()
		};
		solve(
			&mut ConjugateGradient::new(config),
			&Rosenbrock::<f64, B>::new(),
			&Euclidean::<f64, B>::new(2),
			&rosenbrock_start(),
			&stopping(5000, 1e-9),
		)
	};
	let default = run(None);
	assert!(default.iterations > 2);
	assert_eq!(default.point, run(Some(2)).point);
	assert_ne!(default.point, run(Some(usize::MAX)).point);
}

#[test]
fn sgd_with_jacobi_preconditioner_takes_newton_steps() {
	let (problem, diag, x_star) = badly_scaled_quadratic();
	let manifold = Euclidean::<f64, B>::new(8);
	let mut pre = JacobiPreconditioner::fixed(diag);
	let config = SGDConfig::new().with_constant_step_size(1.0);
	let result = SGD::new(config).solve(
		&problem,
		&manifold,
		&Vec64::zeros(8),
		&mut pre,
		&stopping(5, 1e-10),
	);
	assert_converged(&result, "Preconditioned SGD");
	assert_close(&result.point, &x_star, 1e-10, "Preconditioned SGD");
}

/// The L-BFGS preconditioner learns the curvature from accepted steps; the
/// preconditioned trust region still finds the smallest eigenpair.
#[test]
fn trust_region_with_lbfgs_preconditioner() {
	let (problem, _, lambda_min) = rayleigh(29, 12);
	let sphere = Sphere::<f64, B>::new(12);
	let mut pre = LbfgsPreconditioner::new(5);
	let result = TrustRegion::with_default_config().solve(
		&problem,
		&sphere,
		&random_point(&sphere, 30),
		&mut pre,
		&stopping(200, 1e-10),
	);
	assert_converged(&result, "Trust region with L-BFGS preconditioner");
	assert!(
		(result.value - lambda_min).abs() < 1e-10,
		"f = {}, λ_min = {lambda_min}",
		result.value
	);
}
