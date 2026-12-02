//! Sessions: recording, evaluation on demand, activity, and errors.

mod common;

use std::collections::HashSet;

use riemannopt_autodiff::{AdSession, Binary, Elementwise, Operation, Shape, ShapeError, Var};

use common::{B, Mat64, Vec64};

#[test]
fn values_are_computed_when_read() {
	let mut s = AdSession::<f64, B>::new();
	let x = s.input_scalar(2.0);
	let y = s.square(x);
	assert_eq!(s.value(y), 4.0);
	// Operations recorded after a read are evaluated at the next.
	let z = s.exp(y);
	assert_eq!(s.value(z), 4f64.exp());
	assert_eq!(s.instruction_count(), 2);
}

#[test]
fn a_reset_session_records_anew() {
	let mut s = AdSession::<f64, B>::new();
	let x = s.input_vector(&Vec64::from_fn(3, |i| i as f64));
	let y = s.sum(x);
	assert_eq!(s.value(y), 3.0);
	s.reset();
	assert_eq!(s.instruction_count(), 0);
	// Other shapes and kinds in the slots of the first recording.
	let x = s.input_matrix(&Mat64::from_fn(2, 5, |i, j| (i + j) as f64));
	let y = s.norm(x);
	let expected = (0..2)
		.flat_map(|i| (0..5).map(move |j| f64::from((i + j) * (i + j))))
		.sum::<f64>()
		.sqrt();
	assert_eq!(s.value(y), expected);
}

#[test]
fn only_values_computed_from_an_input_are_active() {
	let mut s = AdSession::<f64, B>::new();
	let x = s.input_vector(&Vec64::zeros(3));
	let c = s.constant_vector(&Vec64::zeros(3));
	let from_constant = s.exp(c);
	let mixed = s.add(from_constant, x);
	assert!(s.is_active(x));
	assert!(!s.is_active(c));
	assert!(!s.is_active(from_constant));
	assert!(s.is_active(mixed));
}

#[test]
#[should_panic(expected = "does not depend on an input: its gradient is zero")]
fn the_gradient_of_a_constant_is_not_computed() {
	let mut s = AdSession::<f64, B>::new();
	let x = s.input_vector(&Vec64::zeros(3));
	let c = s.constant_vector(&Vec64::zeros(3));
	let y = s.dot(x, c);
	s.backward(y);
	let _ = s.gradient_vector(c);
}

#[test]
#[should_panic(expected = "no output has been differentiated since the last recording")]
fn gradients_follow_a_backward_pass() {
	let mut s = AdSession::<f64, B>::new();
	let x = s.input_vector(&Vec64::zeros(3));
	let y = s.dot(x, x);
	s.backward(y);
	// A new operation invalidates the gradients.
	let _ = s.sum(x);
	let _ = s.gradient_vector(x);
}

#[test]
fn a_tracing_session_evaluates_the_values_of_constants() {
	let mut s = AdSession::<f64, B>::tracing();
	let x = s.input(Shape::Vector(3));
	let c = s.constant_scalar(2.0);
	let e = s.exp(c);
	let _ = s.apply(Operation::Sum, &[x]);
	assert_eq!(s.value(e), 2f64.exp());
}

#[test]
#[should_panic(
	expected = "a tracing session does not evaluate the values that depend on its inputs"
)]
fn a_tracing_session_does_not_evaluate_its_inputs() {
	let mut s = AdSession::<f64, B>::tracing();
	let x = s.input(Shape::Scalar).as_scalar().unwrap();
	let y = s.exp(x);
	let _ = s.value(y);
}

#[test]
#[should_panic(expected = "a tracing session does not differentiate")]
fn a_tracing_session_does_not_differentiate() {
	let mut s = AdSession::<f64, B>::tracing();
	let x = s.input(Shape::Scalar).as_scalar().unwrap();
	s.backward(x);
}

#[test]
fn apply_reports_shape_errors_and_records_nothing() {
	let mut s = AdSession::<f64, B>::new();
	let v3 = s.input(Shape::Vector(3));
	let v4 = s.input(Shape::Vector(4));
	let m34 = s.input(Shape::Matrix(3, 4));
	let cases = [
		(Operation::Sum, vec![v3, v4], "sum takes 1 operand, got 2"),
		(Operation::Sum, vec![], "sum takes 1 operand, got 0"),
		(Operation::Dot, vec![v3], "dot takes 2 operands, got 1"),
		(
			Operation::Dot,
			vec![v3, v3, v3],
			"dot takes 2 operands, got 3",
		),
		(
			Operation::Trace,
			vec![v3],
			"trace takes a matrix, got shape (3,)",
		),
		(
			Operation::Outer,
			vec![m34, v3],
			"outer takes a vector, got shape (3, 4)",
		),
		(
			Operation::Binary(Binary::Add),
			vec![v3, v4],
			"add: incompatible shapes (3,) and (4,)",
		),
		(
			Operation::Binary(Binary::Multiply),
			vec![m34, v4],
			"multiply: incompatible shapes (3, 4) and (4,)",
		),
		(
			Operation::Dot,
			vec![v3, v4],
			"dot: incompatible shapes (3,) and (4,)",
		),
		(
			Operation::MatMul,
			vec![m34, m34],
			"matmul: incompatible shapes (3, 4) and (3, 4)",
		),
		(
			Operation::MatVec,
			vec![m34, v3],
			"mat_vec: incompatible shapes (3, 4) and (3,)",
		),
		(
			Operation::MatTVec,
			vec![m34, v4],
			"mat_t_vec: incompatible shapes (3, 4) and (4,)",
		),
		(
			Operation::Trace,
			vec![m34],
			"trace takes a square matrix, got shape (3, 4)",
		),
		(
			Operation::Element(3),
			vec![v3],
			"element: index 3 is out of bounds for size 3",
		),
		(
			Operation::MatrixElement(1, 4),
			vec![m34],
			"element: index 4 is out of bounds for size 4",
		),
		(
			Operation::Column(4),
			vec![m34],
			"column: index 4 is out of bounds for size 4",
		),
		(
			Operation::Row(3),
			vec![m34],
			"row: index 3 is out of bounds for size 3",
		),
	];
	for (operation, operands, message) in cases {
		let error: ShapeError = s.apply(operation, &operands).unwrap_err();
		assert_eq!(error.to_string(), message);
	}
	assert_eq!(s.instruction_count(), 0);
}

#[test]
#[should_panic(expected = "add: incompatible shapes (3,) and (4,)")]
fn typed_methods_panic_on_shape_errors() {
	let mut s = AdSession::<f64, B>::new();
	let a = s.input_vector(&Vec64::zeros(3));
	let b = s.input_vector(&Vec64::zeros(4));
	let _ = s.add(a, b);
}

#[test]
#[should_panic(expected = "is not a variable of this session")]
fn variables_of_another_session_are_rejected() {
	let mut first = AdSession::<f64, B>::new();
	let mut last = first.input(Shape::Scalar);
	for _ in 0..3 {
		last = first.input(Shape::Scalar);
	}
	let mut second = AdSession::<f64, B>::new();
	let _ = second.input(Shape::Scalar);
	let _ = second.apply(Operation::Elementwise(Elementwise::Exp), &[last]);
}

#[test]
fn operations_are_found_by_their_names() {
	let unparameterised = [
		Operation::Sum,
		Operation::Dot,
		Operation::Norm,
		Operation::Trace,
		Operation::Transpose,
		Operation::MatMul,
		Operation::MatVec,
		Operation::MatTVec,
		Operation::Outer,
		Operation::ColumnSums,
		Operation::RowSums,
	];
	let operations: Vec<Operation> = Elementwise::ALL
		.into_iter()
		.map(Operation::Elementwise)
		.chain(Binary::ALL.into_iter().map(Operation::Binary))
		.chain(unparameterised)
		.collect();
	assert_eq!(Operation::named().collect::<Vec<_>>(), operations);
	let mut names = HashSet::new();
	for operation in operations {
		assert!(
			names.insert(operation.name()),
			"{} named twice",
			operation.name()
		);
		assert_eq!(Operation::from_name(operation.name()), Some(operation));
	}
	for f in Elementwise::ALL {
		assert_eq!(Elementwise::from_name(f.name()), Some(f));
	}
	for f in Binary::ALL {
		assert_eq!(Binary::from_name(f.name()), Some(f));
	}
	// Indexing takes indices, and is not found by name.
	for name in ["element", "column", "row", "arctan"] {
		assert_eq!(Operation::from_name(name), None, "{name}");
	}
}

#[test]
fn shapes_display_as_in_numpy() {
	assert_eq!(Shape::Scalar.to_string(), "()");
	assert_eq!(Shape::Vector(3).to_string(), "(3,)");
	assert_eq!(Shape::Matrix(2, 3).to_string(), "(2, 3)");
	assert_eq!(Shape::Matrix(2, 3).size(), 6);
}

#[test]
fn variables_convert_to_and_from_their_kind() {
	let mut s = AdSession::<f64, B>::new();
	let x = s.input_vector(&Vec64::zeros(2));
	let var: Var = x.into();
	assert_eq!(var.as_vector(), Some(x));
	assert_eq!(var.as_scalar(), None);
	assert_eq!(var.as_matrix(), None);
}
