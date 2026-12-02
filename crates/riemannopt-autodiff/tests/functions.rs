//! Functions: compilation, replay, and agreement with sessions.

mod common;

use riemannopt_autodiff::{AdSession, Function, Input, MVar, SVar, Shape, VVar};
use riemannopt_core::linalg::VectorOps;

use common::{Array, B, Mat64, Vec64, random_matrix, random_vector, rng};

/// Data of the costs below.
struct Data {
	a: Mat64,
	c: Vec64,
	weights: Vec64,
}

fn data() -> Data {
	let mut rng = rng(10);
	Data {
		a: random_matrix(&mut rng, 4, 4),
		c: random_vector(&mut rng, 4),
		weights: random_vector(&mut rng, 3),
	}
}

/// A cost of a vector using every family of operations, with constant
/// subexpressions: Σ softplus(c ⊙ x) + ‖Ax‖² + sin(x₀) x₃ / (1 + ‖x‖²).
fn vector_cost(d: &Data) -> impl Fn(&mut AdSession<f64, B>, VVar) -> SVar + '_ {
	|s, x| {
		let (a, c) = (s.constant_matrix(&d.a), s.constant_vector(&d.c));
		let zero = s.constant_scalar(0.0);
		let one = s.constant_scalar(1.0);
		let cx = s.mul(c, x);
		let softplus = s.ln_add_exp(zero, cx);
		let first = s.sum(softplus);
		let ax = s.mat_vec(a, x);
		let second = s.dot(ax, ax);
		let x0 = s.element(x, 0);
		let x3 = s.element(x, 3);
		let sine = s.sin(x0);
		let numerator = s.mul(sine, x3);
		let squared = s.dot(x, x);
		let denominator = s.add(one, squared);
		let third = s.div(numerator, denominator);
		let partial = s.add(first, second);
		s.add(partial, third)
	}
}

/// A cost of a 4×3 matrix: ⟨w, column sums of tanh(AX)⟩ + tr(XᵀX)² / 2.
fn matrix_cost(d: &Data) -> impl Fn(&mut AdSession<f64, B>, MVar) -> SVar + '_ {
	|s, x| {
		let (a, w) = (s.constant_matrix(&d.a), s.constant_vector(&d.weights));
		let ax = s.matmul(a, x);
		let t = s.tanh(ax);
		let sums = s.column_sums(t);
		let first = s.dot(w, sums);
		let xt = s.transpose(x);
		let gram = s.matmul(xt, x);
		let trace = s.trace(gram);
		let square = s.square(trace);
		let half = s.constant_scalar(0.5);
		let second = s.mul(half, square);
		s.add(first, second)
	}
}

/// A cost of a pair: ‖Xv − c‖² with X 4×3 and v of length 3.
fn pair_cost(d: &Data) -> impl Fn(&mut AdSession<f64, B>, (MVar, VVar)) -> SVar + '_ {
	|s, (x, v)| {
		let c = s.constant_vector(&d.c);
		let xv = s.mat_vec(x, v);
		let r = s.sub(xv, c);
		s.dot(r, r)
	}
}

/// The value and gradient of `f` at `point` on a session.
fn on_session<X: ReadGradient>(
	f: impl Fn(&mut AdSession<f64, B>, X) -> SVar,
	point: &X::Point,
) -> (f64, X::Point) {
	let mut s = AdSession::new();
	let x = X::record(&mut s, point);
	let y = f(&mut s, x);
	s.backward(y);
	let mut gradient = X::zeros_like(point);
	X::read_gradient(&s, x, &mut gradient);
	(s.value(y), gradient)
}

/// The value and gradient of `f` at `point` by a function.
fn on_function<X: Input<f64, B>>(
	f: impl Fn(&mut AdSession<f64, B>, X) -> SVar,
	point: &X::Point,
) -> (f64, X::Point) {
	let function = Function::record(point, f);
	let mut workspace = function.workspace();
	let mut gradient = X::zeros_like(point);
	let value = function.value_and_gradient(&mut workspace, point, &mut gradient);
	(value, gradient)
}

/// Copying the gradient of a session, for any input.
trait ReadGradient: Input<f64, B> {
	fn read_gradient(s: &AdSession<f64, B>, x: Self, gradient: &mut Self::Point);
}

impl ReadGradient for VVar {
	fn read_gradient(s: &AdSession<f64, B>, x: Self, gradient: &mut Vec64) {
		gradient.copy_from(s.gradient_vector(x));
	}
}

impl ReadGradient for MVar {
	fn read_gradient(s: &AdSession<f64, B>, x: Self, gradient: &mut Mat64) {
		gradient.copy_from(s.gradient_matrix(x));
	}
}

impl ReadGradient for (MVar, VVar) {
	fn read_gradient(s: &AdSession<f64, B>, (x, v): Self, gradient: &mut (Mat64, Vec64)) {
		gradient.0.copy_from(s.gradient_matrix(x));
		gradient.1.copy_from(s.gradient_vector(v));
	}
}

#[test]
fn functions_compute_exactly_what_sessions_compute() {
	let d = data();
	let mut rng = rng(11);
	// The same kernels in the same order: the results are identical.
	let x = random_vector(&mut rng, 4);
	let (value, gradient) = on_function(vector_cost(&d), &x);
	let (expected, expected_gradient) = on_session(vector_cost(&d), &x);
	assert_eq!(value, expected);
	assert_eq!(
		Array::from_vector(&gradient),
		Array::from_vector(&expected_gradient)
	);

	let x = random_matrix(&mut rng, 4, 3);
	let (value, gradient) = on_function(matrix_cost(&d), &x);
	let (expected, expected_gradient) = on_session(matrix_cost(&d), &x);
	assert_eq!(value, expected);
	assert_eq!(
		Array::from_matrix(&gradient),
		Array::from_matrix(&expected_gradient)
	);

	let x = (random_matrix(&mut rng, 4, 3), random_vector(&mut rng, 3));
	let (value, (gx, gv)) = on_function(pair_cost(&d), &x);
	let (expected, (ex, ev)) = on_session(pair_cost(&d), &x);
	assert_eq!(value, expected);
	assert_eq!(Array::from_matrix(&gx), Array::from_matrix(&ex));
	assert_eq!(Array::from_vector(&gv), Array::from_vector(&ev));
}

#[test]
fn constant_subexpressions_are_computed_once() {
	let mut rng = rng(12);
	let (a, b, c) = (
		random_matrix(&mut rng, 4, 4),
		random_matrix(&mut rng, 4, 4),
		random_vector(&mut rng, 4),
	);
	let x = random_vector(&mut rng, 4);
	// f(x) = xᵀ(AB) exp(c): only the inner product depends on x.
	let function = Function::<f64, B, VVar>::record(&x, |s, x| {
		let (a, b, c) = (
			s.constant_matrix(&a),
			s.constant_matrix(&b),
			s.constant_vector(&c),
		);
		let ab = s.matmul(a, b);
		let e = s.exp(c);
		let v = s.mat_vec(ab, e);
		s.dot(x, v)
	});
	assert_eq!(function.instruction_count(), 1);
	let mut workspace = function.workspace();
	let ab = &a * &b;
	let v = &ab * Vec64::from_fn(4, |i| c[i].exp());
	let expected = (0..4).map(|i| x[i] * v[i]).sum::<f64>();
	assert!(
		(function.value(&mut workspace, &x) - expected).abs() < 1e-12 * expected.abs().max(1.0)
	);
}

#[test]
fn instructions_the_output_does_not_depend_on_are_dropped() {
	let x = Vec64::from_fn(4, |i| i as f64);
	let function = Function::<f64, B, VVar>::record(&x, |s, x| {
		let total = s.sum(x);
		let _unused = s.exp(total);
		s.dot(x, x)
	});
	assert_eq!(function.instruction_count(), 1);
	let mut workspace = function.workspace();
	assert_eq!(function.value(&mut workspace, &x), 14.0);
}

#[test]
fn a_function_may_not_depend_on_its_input() {
	let x = Vec64::from_fn(3, |i| i as f64);
	let function = Function::<f64, B, VVar>::record(&x, |s, _| {
		let c = s.constant_scalar(2.0);
		s.exp(c)
	});
	assert_eq!(function.instruction_count(), 0);
	let mut workspace = function.workspace();
	let mut gradient = Vec64::from_fn(3, |_| f64::NAN);
	let value = function.value_and_gradient(&mut workspace, &x, &mut gradient);
	assert_eq!(value, 2f64.exp());
	assert_eq!(gradient.as_slice(), &[0.0; 3]);
}

#[test]
fn a_workspace_serves_any_number_of_evaluations() {
	let d = data();
	let mut rng = rng(13);
	let function = Function::record(&random_vector(&mut rng, 4), vector_cost(&d));
	let points = [random_vector(&mut rng, 4), random_vector(&mut rng, 4)];
	let mut reused = function.workspace();
	let mut gradient = Vec64::zeros(4);
	for point in points.iter().chain(&points) {
		let value = function.value_and_gradient(&mut reused, point, &mut gradient);
		let (expected, expected_gradient) = on_function(vector_cost(&d), point);
		assert_eq!(value, expected);
		assert_eq!(gradient.as_slice(), expected_gradient.as_slice());
	}
}

#[test]
fn threads_share_a_function_with_their_own_workspaces() {
	let d = data();
	let mut rng = rng(14);
	let function = Function::record(&random_matrix(&mut rng, 4, 3), matrix_cost(&d));
	let points: Vec<Mat64> = (0..8).map(|_| random_matrix(&mut rng, 4, 3)).collect();
	let evaluate = |point: &Mat64| {
		let mut workspace = function.workspace();
		function.value(&mut workspace, point)
	};
	let sequential: Vec<f64> = points.iter().map(evaluate).collect();
	let concurrent: Vec<f64> = std::thread::scope(|scope| {
		#[expect(
			clippy::needless_collect,
			reason = "every thread starts before any is joined"
		)]
		let handles: Vec<_> = points
			.iter()
			.map(|p| scope.spawn(move || evaluate(p)))
			.collect();
		handles.into_iter().map(|h| h.join().unwrap()).collect()
	});
	assert_eq!(concurrent, sequential);
}

#[test]
fn a_session_recorded_by_hand_becomes_a_function() {
	// As an interpreter does: inputs created by shape, then compiled.
	let mut s = AdSession::<f64, B>::tracing();
	let x = s.input(Shape::Matrix(2, 2)).as_matrix().unwrap();
	let y = s.trace(x);
	let function = Function::new(s, x, y);
	let mut workspace = function.workspace();
	let point = Mat64::from_fn(2, 2, |i, j| (1 + i + 2 * j) as f64);
	let mut gradient = Mat64::zeros(2, 2);
	assert_eq!(
		function.value_and_gradient(&mut workspace, &point, &mut gradient),
		5.0
	);
	assert_eq!(Array::from_matrix(&gradient).data, vec![1.0, 0.0, 0.0, 1.0]);
}

#[test]
#[should_panic(expected = "is not an input of the session")]
fn the_input_of_a_function_is_an_input_of_its_session() {
	let mut s = AdSession::<f64, B>::tracing();
	let _ = s.input(Shape::Vector(2));
	let c = s.constant_vector(&Vec64::zeros(2));
	let y = s.sum(c);
	let _ = Function::new(s, c, y);
}
