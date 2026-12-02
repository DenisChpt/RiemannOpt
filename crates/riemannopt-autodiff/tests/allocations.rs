//! Evaluations allocate nothing once their memory has the size of the
//! recording.

mod common;

use riemannopt_autodiff::{AdSession, AutoDiffProblem, Function, SVar, VVar};
use riemannopt_core::manifold::{Manifold, Sphere};
use riemannopt_core::preconditioner::IdentityPreconditioner;
use riemannopt_core::problem::Problem;
use riemannopt_core::solver::{LBFGS, LBFGSConfig, Solver, StoppingCriterion, TrustRegion};

use common::{B, Mat64, Vec64, random_matrix, random_vector, rng};

/// A cost with constants, entry-wise functions and linear algebra.
fn cost(a: &Mat64) -> impl Fn(&mut AdSession<f64, B>, VVar) -> SVar + Send + Sync + '_ {
	move |s, x| {
		let a = s.constant_matrix(a);
		let ax = s.mat_vec(a, x);
		let t = s.tanh(ax);
		let quadratic = s.dot(x, ax);
		let smooth = s.sum(t);
		s.add(quadratic, smooth)
	}
}

#[test]
fn function_evaluations_do_not_allocate() {
	let mut rng = rng(50);
	let a = random_matrix(&mut rng, 8, 8);
	let x = random_vector(&mut rng, 8);
	let function = Function::record(&x, cost(&a));
	let mut workspace = function.workspace();
	let mut gradient = Vec64::zeros(8);
	let info = allocation_counter::measure(|| {
		function.value(&mut workspace, &x);
		function.value_and_gradient(&mut workspace, &x, &mut gradient);
	});
	assert_eq!(info.count_total, 0);
}

#[test]
fn recording_again_on_a_session_does_not_allocate() {
	let mut rng = rng(51);
	let a = random_matrix(&mut rng, 8, 8);
	let x = random_vector(&mut rng, 8);
	let f = cost(&a);
	let mut session = AdSession::<f64, B>::new();
	let pass = |session: &mut AdSession<f64, B>| {
		session.reset();
		let input = session.input_vector(&x);
		let output = f(session, input);
		session.backward(output);
		session.value(output)
	};
	pass(&mut session);
	let info = allocation_counter::measure(|| {
		pass(&mut session);
	});
	assert_eq!(info.count_total, 0);
}

/// Solvers allocate as much for 2 iterations as for 12: their loops,
/// evaluations and Hessian-vector products included, allocate nothing.
fn check_solver_loops<P: Problem<f64, Sphere<f64, B>>>(problem: &P) {
	let sphere = Sphere::<f64, B>::new(8);
	let mut x0 = sphere.allocate_point();
	sphere.random_point(&mut rng(52), &mut x0);
	let stop = |iterations| StoppingCriterion {
		max_iterations: Some(iterations),
		max_time: None,
		max_function_evaluations: None,
		gradient_tolerance: None,
		function_tolerance: None,
		step_tolerance: None,
		target_value: None,
	};
	let lbfgs = |k| {
		LBFGS::new(LBFGSConfig::default())
			.solve(problem, &sphere, &x0, &mut IdentityPreconditioner, &stop(k))
			.iterations
	};
	let trust_region = |k| {
		TrustRegion::with_default_config()
			.solve(problem, &sphere, &x0, &mut IdentityPreconditioner, &stop(k))
			.iterations
	};
	for (name, solve) in [
		("L-BFGS", &lbfgs as &dyn Fn(usize) -> usize),
		("trust regions", &trust_region),
	] {
		solve(2);
		let (mut few, mut many) = (0, 0);
		let few_allocations = allocation_counter::measure(|| few = solve(2)).count_total;
		let many_allocations = allocation_counter::measure(|| many = solve(12)).count_total;
		assert!(many > few, "{name}: stopped after {many} iterations");
		assert_eq!(few_allocations, many_allocations, "{name}");
	}
}

#[test]
fn solver_loops_on_compiled_costs_do_not_allocate() {
	let a = random_matrix(&mut rng(53), 8, 8);
	check_solver_loops(&AutoDiffProblem::new(cost(&a)));
}

#[test]
fn solver_loops_on_dynamic_costs_do_not_allocate() {
	let a = random_matrix(&mut rng(54), 8, 8);
	check_solver_loops(&AutoDiffProblem::dynamic(cost(&a)));
}

#[test]
fn solver_loops_on_functions_do_not_allocate() {
	let mut rng = rng(55);
	let a = random_matrix(&mut rng, 8, 8);
	let function = Function::record(&random_vector(&mut rng, 8), cost(&a));
	check_solver_loops(&AutoDiffProblem::from_function(function));
}
