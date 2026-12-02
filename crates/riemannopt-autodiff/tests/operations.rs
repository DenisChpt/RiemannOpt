//! Every operation, on every kind of operand it takes.
//!
//! Each operation is checked against a reference written in plain Rust
//! from its definition: its value entry by entry, and the gradient of
//! ⟨W, op(a, b)⟩ for random weights W with respect to each operand against
//! central finite differences of the reference, whose error is about
//! ε^{2/3} ≈ 4e-11 relative (hence the tolerance of 1e-6 on gradients).
//! Binary operations are also differentiated with each operand in turn a
//! constant, which the backward pass skips.

mod common;

use rand::rngs::StdRng;
use riemannopt_autodiff::{AdSession, Binary, Elementwise, Operation, Shape, Var};
use riemannopt_core::linalg::VectorOps;

use common::{Array, B, finite_differences, normal, positive, relative_error, rng};

const VALUE_TOLERANCE: f64 = 1e-12;
const GRADIENT_TOLERANCE: f64 = 1e-6;

const SCALAR: Shape = Shape::Scalar;
const VECTOR: Shape = Shape::Vector(4);
const MATRIX: Shape = Shape::Matrix(3, 4);

// ── Reference ─────────────────────────────────────────────────────────

fn elementwise(f: Elementwise, x: f64) -> f64 {
	match f {
		Elementwise::Negative => -x,
		Elementwise::Absolute => x.abs(),
		Elementwise::Square => x * x,
		Elementwise::Sqrt => x.sqrt(),
		Elementwise::Exp => x.exp(),
		Elementwise::Expm1 => x.exp_m1(),
		Elementwise::Log => x.ln(),
		Elementwise::Log1p => x.ln_1p(),
		Elementwise::Sin => x.sin(),
		Elementwise::Cos => x.cos(),
		Elementwise::Tanh => x.tanh(),
		_ => unreachable!("a function of the test"),
	}
}

fn binary(f: Binary, a: f64, b: f64) -> f64 {
	match f {
		Binary::Add => a + b,
		Binary::Subtract => a - b,
		Binary::Multiply => a * b,
		Binary::Divide => a / b,
		Binary::Power => a.powf(b),
		Binary::Maximum => a.max(b),
		Binary::Minimum => a.min(b),
		Binary::LogAddExp => (a.exp() + b.exp()).ln(),
		_ => unreachable!("a function of the test"),
	}
}

fn matrix(rows: usize, cols: usize, entry: impl Fn(usize, usize) -> f64) -> Array {
	let data = (0..cols)
		.flat_map(|j| (0..rows).map(move |i| (i, j)))
		.map(|(i, j)| entry(i, j))
		.collect();
	Array::new(Shape::Matrix(rows, cols), data)
}

fn vector(n: usize, entry: impl Fn(usize) -> f64) -> Array {
	Array::new(Shape::Vector(n), (0..n).map(entry).collect())
}

/// The result of `operation` on `x`, from its definition.
fn reference(operation: Operation, x: &[Array]) -> Array {
	let a = &x[0];
	let (m, n) = (a.rows(), a.cols());
	match operation {
		Operation::Elementwise(f) => {
			Array::new(a.shape, a.data.iter().map(|&v| elementwise(f, v)).collect())
		}
		Operation::Binary(f) => {
			let b = &x[1];
			let shape = if a.shape == Shape::Scalar {
				b.shape
			} else {
				a.shape
			};
			let data = (0..shape.size())
				.map(|k| binary(f, a.broadcast(k), b.broadcast(k)))
				.collect();
			Array::new(shape, data)
		}
		Operation::Sum => Array::scalar(a.data.iter().sum()),
		Operation::Dot => Array::scalar(a.data.iter().zip(&x[1].data).map(|(u, v)| u * v).sum()),
		Operation::Norm => Array::scalar(a.data.iter().map(|v| v * v).sum::<f64>().sqrt()),
		Operation::Trace => Array::scalar((0..m).map(|i| a.at(i, i)).sum()),
		Operation::Transpose => matrix(n, m, |i, j| a.at(j, i)),
		Operation::MatMul => {
			let b = &x[1];
			matrix(m, b.cols(), |i, j| {
				(0..n).map(|k| a.at(i, k) * b.at(k, j)).sum()
			})
		}
		Operation::MatVec => vector(m, |i| (0..n).map(|k| a.at(i, k) * x[1].data[k]).sum()),
		Operation::MatTVec => vector(n, |j| (0..m).map(|k| a.at(k, j) * x[1].data[k]).sum()),
		Operation::Outer => matrix(a.data.len(), x[1].data.len(), |i, j| {
			a.data[i] * x[1].data[j]
		}),
		Operation::Element(i) => Array::scalar(a.data[i]),
		Operation::MatrixElement(i, j) => Array::scalar(a.at(i, j)),
		Operation::Column(j) => vector(m, |i| a.at(i, j)),
		Operation::Row(i) => vector(n, |j| a.at(i, j)),
		Operation::ColumnSums => vector(n, |j| (0..m).map(|i| a.at(i, j)).sum()),
		Operation::RowSums => vector(m, |i| (0..n).map(|j| a.at(i, j)).sum()),
		_ => unreachable!("an operation of the test"),
	}
}

// ── Harness ───────────────────────────────────────────────────────────

fn record(s: &mut AdSession<f64, B>, a: &Array, input: bool) -> Var {
	match (a.shape, input) {
		(Shape::Scalar, true) => s.input_scalar(a.data[0]).into(),
		(Shape::Scalar, false) => s.constant_scalar(a.data[0]).into(),
		(Shape::Vector(_), true) => s.input_vector(&a.to_vector()).into(),
		(Shape::Vector(_), false) => s.constant_vector(&a.to_vector()).into(),
		(Shape::Matrix(..), true) => s.input_matrix(&a.to_matrix()).into(),
		(Shape::Matrix(..), false) => s.constant_matrix(&a.to_matrix()).into(),
	}
}

fn value(s: &mut AdSession<f64, B>, var: Var) -> Array {
	match var {
		Var::Scalar(v) => Array::scalar(s.value(v)),
		Var::Vector(v) => Array::from_vector(s.vector_value(v)),
		Var::Matrix(v) => Array::from_matrix(s.matrix_value(v)),
	}
}

fn gradient(s: &AdSession<f64, B>, var: Var) -> Array {
	match var {
		Var::Scalar(v) => Array::scalar(s.gradient_scalar(v)),
		Var::Vector(v) => Array::from_vector(s.gradient_vector(v)),
		Var::Matrix(v) => Array::from_matrix(s.gradient_matrix(v)),
	}
}

/// Checks `operation` on `operands`, all inputs and then each in turn a
/// constant.
fn check(operation: Operation, operands: &[Array], rng: &mut StdRng) {
	let shapes: Vec<String> = operands.iter().map(|a| a.shape.to_string()).collect();
	let case = format!("{operation:?} on {}", shapes.join(" and "));
	let expected = reference(operation, operands);
	let weights = Array::draw(expected.shape, || normal(rng));
	let loss = |x: &[Array]| -> f64 {
		let y = reference(operation, x);
		y.data.iter().zip(&weights.data).map(|(y, w)| y * w).sum()
	};
	let constants = std::iter::once(None).chain((0..operands.len()).map(Some));
	for constant in constants.take(if operands.len() == 1 { 1 } else { 3 }) {
		let mut s = AdSession::<f64, B>::new();
		let vars: Vec<Var> = operands
			.iter()
			.enumerate()
			.map(|(k, a)| record(&mut s, a, Some(k) != constant))
			.collect();
		let out = s
			.apply(operation, &vars)
			.unwrap_or_else(|e| panic!("{case}: {e}"));
		let actual = value(&mut s, out);
		assert_eq!(actual.shape, expected.shape, "{case}");
		for (y, e) in actual.data.iter().zip(&expected.data) {
			assert!(
				(y - e).abs() <= VALUE_TOLERANCE * e.abs().max(1.0),
				"{case}: value {y} instead of {e}"
			);
		}
		let w = record(&mut s, &weights, false);
		let l = s.apply(Operation::Dot, &[out, w]).unwrap();
		s.backward(l.as_scalar().unwrap());
		for (k, &var) in vars.iter().enumerate() {
			if Some(k) == constant {
				assert!(!s.is_active(var), "{case}: constant operand {k} is active");
				continue;
			}
			let g = gradient(&s, var);
			let fd = finite_differences(
				|x| {
					let mut point = operands.to_vec();
					point[k].data = x.to_vec();
					loss(&point)
				},
				&operands[k].data,
			);
			let error = relative_error(&g.data, &fd);
			assert!(
				error < GRADIENT_TOLERANCE,
				"{case}, constant {constant:?}: gradient of operand {k} off by {error:e}"
			);
		}
	}
}

/// An array of `shape` with entries in the domain of `operation`.
fn operand(operation: Operation, shape: Shape, rng: &mut StdRng) -> Array {
	let positive_domain = matches!(
		operation,
		Operation::Elementwise(Elementwise::Sqrt | Elementwise::Log | Elementwise::Log1p)
			| Operation::Binary(Binary::Power)
	);
	if positive_domain {
		Array::draw(shape, || positive(rng))
	} else {
		Array::draw(shape, || normal(rng))
	}
}

// ── Tests ─────────────────────────────────────────────────────────────

#[test]
fn elementwise_functions_of_every_kind() {
	let mut rng = rng(1);
	for f in Elementwise::ALL {
		for shape in [SCALAR, VECTOR, MATRIX] {
			let operation = Operation::Elementwise(f);
			let a = operand(operation, shape, &mut rng);
			check(operation, &[a], &mut rng);
		}
	}
}

#[test]
fn binary_functions_with_scalar_broadcasting() {
	let mut rng = rng(2);
	let pairs = [
		(SCALAR, SCALAR),
		(VECTOR, VECTOR),
		(MATRIX, MATRIX),
		(SCALAR, VECTOR),
		(VECTOR, SCALAR),
		(SCALAR, MATRIX),
		(MATRIX, SCALAR),
	];
	for f in Binary::ALL {
		for (left, right) in pairs {
			let operation = Operation::Binary(f);
			let a = operand(operation, left, &mut rng);
			// The exponent of a power ranges over ℝ.
			let b = if f == Binary::Power {
				Array::draw(right, || normal(&mut rng))
			} else {
				operand(operation, right, &mut rng)
			};
			check(operation, &[a, b], &mut rng);
		}
	}
}

#[test]
fn reductions_of_every_kind() {
	let mut rng = rng(3);
	for shape in [SCALAR, VECTOR, MATRIX] {
		for operation in [Operation::Sum, Operation::Norm] {
			check(operation, &[operand(operation, shape, &mut rng)], &mut rng);
		}
		let a = operand(Operation::Dot, shape, &mut rng);
		let b = operand(Operation::Dot, shape, &mut rng);
		check(Operation::Dot, &[a, b], &mut rng);
	}
}

#[test]
fn linear_algebra() {
	let mut rng = rng(4);
	let mut draw = |shape| Array::draw(shape, || normal(&mut rng));
	let cases = [
		(Operation::Trace, vec![draw(Shape::Matrix(4, 4))]),
		(Operation::Transpose, vec![draw(MATRIX)]),
		(
			Operation::MatMul,
			vec![draw(MATRIX), draw(Shape::Matrix(4, 2))],
		),
		(
			Operation::MatVec,
			vec![draw(MATRIX), draw(Shape::Vector(4))],
		),
		(
			Operation::MatTVec,
			vec![draw(MATRIX), draw(Shape::Vector(3))],
		),
		(
			Operation::Outer,
			vec![draw(Shape::Vector(3)), draw(Shape::Vector(4))],
		),
	];
	let mut rng = common::rng(5);
	for (operation, operands) in cases {
		check(operation, &operands, &mut rng);
	}
}

#[test]
fn indexing() {
	let mut rng = rng(6);
	let mut draw = |shape| Array::draw(shape, || normal(&mut rng));
	let cases = [
		(Operation::Element(2), draw(VECTOR)),
		(Operation::MatrixElement(1, 2), draw(MATRIX)),
		(Operation::Column(2), draw(MATRIX)),
		(Operation::Row(1), draw(MATRIX)),
		(Operation::ColumnSums, draw(MATRIX)),
		(Operation::RowSums, draw(MATRIX)),
	];
	let mut rng = common::rng(7);
	for (operation, a) in cases {
		check(operation, &[a], &mut rng);
	}
}

// ── Special values ────────────────────────────────────────────────────

/// The derivative of each operation of `f` at `x`, as a scalar input.
fn derivative(
	x: f64,
	f: impl Fn(&mut AdSession<f64, B>, riemannopt_autodiff::SVar) -> riemannopt_autodiff::SVar,
) -> f64 {
	let mut s = AdSession::<f64, B>::new();
	let input = s.input_scalar(x);
	let y = f(&mut s, input);
	s.backward(y);
	s.gradient_scalar(input)
}

#[test]
fn non_differentiable_points_take_the_subgradient_of_minimum_norm() {
	assert_eq!(derivative(0.0, |s, x| s.abs(x)), 0.0);
	// max(x, 1) and min(x, 1) at x = 1: the subdifferential is [0, 1].
	assert_eq!(
		derivative(1.0, |s, x| {
			let one = s.constant_scalar(1.0);
			s.max(x, one)
		}),
		0.5
	);
	assert_eq!(
		derivative(1.0, |s, x| {
			let one = s.constant_scalar(1.0);
			s.min(one, x)
		}),
		0.5
	);
	// ‖0·x‖ at x = 1: 0, where x/‖x‖ is undefined.
	assert_eq!(
		derivative(1.0, |s, x| {
			let zero = s.constant_vector(&common::Vec64::zeros(3));
			let v = s.mul(x, zero);
			s.norm(v)
		}),
		0.0
	);
}

#[test]
fn ln_add_exp_does_not_overflow() {
	let value = |a: f64, b: f64| {
		let mut s = AdSession::<f64, B>::new();
		let (a, b) = (s.constant_scalar(a), s.constant_scalar(b));
		let y = s.ln_add_exp(a, b);
		s.value(y)
	};
	assert_eq!(value(1000.0, 1000.0), 1000.0 + std::f64::consts::LN_2);
	assert_eq!(value(1000.0, 0.0), 1000.0);
	assert_eq!(
		value(f64::NEG_INFINITY, f64::NEG_INFINITY),
		f64::NEG_INFINITY
	);
	assert_eq!(value(f64::INFINITY, 0.0), f64::INFINITY);
	// The softplus ln(1 + eˣ) has the derivative σ(x) = 1/(1 + e⁻ˣ).
	let sigmoid = derivative(30.0, |s, x| {
		let zero = s.constant_scalar(0.0);
		s.ln_add_exp(zero, x)
	});
	assert!((sigmoid - 1.0 / (1.0 + (-30.0f64).exp())).abs() < 1e-15);
}

#[test]
fn an_operand_used_twice_receives_both_contributions() {
	let mut rng = rng(8);
	let x = common::random_vector(&mut rng, 4);
	let gradient =
		|f: fn(&mut AdSession<f64, B>, riemannopt_autodiff::VVar) -> riemannopt_autodiff::SVar| {
			let mut s = AdSession::<f64, B>::new();
			let input = s.input_vector(&x);
			let y = f(&mut s, input);
			s.backward(y);
			Array::from_vector(s.gradient_vector(input)).data
		};
	let twice: Vec<f64> = x.as_slice().iter().map(|v| 2.0 * v).collect();
	assert_eq!(gradient(|s, x| s.dot(x, x)), twice);
	assert_eq!(
		gradient(|s, x| {
			let square = s.mul(x, x);
			s.sum(square)
		}),
		twice
	);
	assert_eq!(
		gradient(|s, x| {
			let zero = s.sub(x, x);
			s.sum(zero)
		}),
		vec![0.0; 4]
	);
}
