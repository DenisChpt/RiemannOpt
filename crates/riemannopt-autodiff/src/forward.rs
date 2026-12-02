//! Evaluation of an instruction: its output from its operands.

use riemannopt_core::linalg::{
	LinAlgBackend, MatrixOps, MatrixView, RealScalar, VectorOps, VectorView,
};

use crate::operation::{Binary, Elementwise, Operation};
use crate::pool::{Column, OutMut, Pool, Values};
use crate::tape::Instruction;
use crate::var::Var;

/// Computes the output of `instruction` from the values of its operands.
pub fn forward<T: RealScalar, B: LinAlgBackend<T>>(
	values: &mut Pool<T, B>,
	instruction: &Instruction,
) {
	let (below, out) = values.split_for_write(instruction.out);
	let [a, b] = instruction.operands;
	match (instruction.operation, out) {
		(Operation::Elementwise(f), out) => map(&below, f, a, out),
		(Operation::Binary(f), out) => zip(&below, f, a, b, out),
		(Operation::Sum, OutMut::Scalar(y)) => *y = sum(&below, a),
		(Operation::Dot, OutMut::Scalar(y)) => *y = dot(&below, a, b),
		(Operation::Norm, OutMut::Scalar(y)) => *y = norm(&below, a),
		(Operation::Trace, OutMut::Scalar(y)) => *y = below.matrix_of(a).trace(),
		(Operation::Transpose, OutMut::Matrix(y)) => below.matrix_of(a).transpose_into(y),
		(Operation::MatMul, OutMut::Matrix(y)) => y.gemm(
			T::one(),
			below.matrix_of(a).as_view(),
			below.matrix_of(b).as_view(),
			T::zero(),
		),
		(Operation::MatVec, OutMut::Vector(y)) => {
			below.matrix_of(a).mat_vec_into(below.vector_of(b), y);
		}
		(Operation::MatTVec, OutMut::Vector(y)) => {
			below
				.matrix_of(a)
				.mat_t_vec_axpy(T::one(), below.vector_of(b), T::zero(), y);
		}
		(Operation::Outer, OutMut::Matrix(y)) => {
			y.fill(T::zero());
			y.ger(T::one(), below.vector_of(a), below.vector_of(b));
		}
		(Operation::Element(i), OutMut::Scalar(y)) => *y = below.vector_of(a).get(i),
		(Operation::MatrixElement(i, j), OutMut::Scalar(y)) => *y = below.matrix_of(a).get(i, j),
		(Operation::Column(j), OutMut::Vector(y)) => y
			.as_mut_slice()
			.copy_from_slice(below.matrix_of(a).column_as_slice(j)),
		(Operation::Row(i), OutMut::Vector(y)) => {
			let m = below.matrix_of(a);
			for (j, entry) in y.as_mut_slice().iter_mut().enumerate() {
				*entry = m.get(i, j);
			}
		}
		(Operation::ColumnSums, OutMut::Vector(y)) => {
			let m = below.matrix_of(a);
			for (j, entry) in y.as_mut_slice().iter_mut().enumerate() {
				*entry = slice_sum(m.column_as_slice(j));
			}
		}
		(Operation::RowSums, OutMut::Vector(y)) => {
			let m = below.matrix_of(a);
			let y = y.as_mut_slice();
			y.fill(T::zero());
			for j in 0..m.ncols() {
				for (entry, &x) in y.iter_mut().zip(m.column_as_slice(j)) {
					*entry += x;
				}
			}
		}
		_ => unreachable!("an output has the kind of the result of its operation"),
	}
}

fn slice_sum<T: RealScalar>(entries: &[T]) -> T {
	entries.iter().fold(T::zero(), |acc, &x| acc + x)
}

/// y = f(a), entry-wise.
fn map<T: RealScalar, B: LinAlgBackend<T>>(
	below: &impl Values<T, B>,
	f: Elementwise,
	a: Var,
	out: OutMut<'_, T, B>,
) {
	let apply = |y: &mut [T], x: &[T]| {
		for (y, &x) in y.iter_mut().zip(x) {
			*y = f.value(x);
		}
	};
	match out {
		OutMut::Scalar(y) => *y = f.value(below.scalar_of(a)),
		OutMut::Vector(y) => apply(y.as_mut_slice(), below.vector_of(a).as_slice()),
		OutMut::Matrix(y) => {
			let x = below.matrix_of(a);
			for j in 0..y.ncols() {
				apply(y.column_as_mut_slice(j), x.column_as_slice(j));
			}
		}
	}
}

/// y = f(a, b), entry-wise, a scalar operand being broadcast.
fn zip<T: RealScalar, B: LinAlgBackend<T>>(
	below: &impl Values<T, B>,
	f: Binary,
	a: Var,
	b: Var,
	out: OutMut<'_, T, B>,
) {
	let apply = |y: &mut [T], a: Column<'_, T>, b: Column<'_, T>| {
		for (i, y) in y.iter_mut().enumerate() {
			*y = f.value(a.get(i), b.get(i));
		}
	};
	match out {
		OutMut::Scalar(y) => *y = f.value(below.scalar_of(a), below.scalar_of(b)),
		OutMut::Vector(y) => apply(y.as_mut_slice(), below.column(a, 0), below.column(b, 0)),
		OutMut::Matrix(y) => {
			for j in 0..y.ncols() {
				apply(
					y.column_as_mut_slice(j),
					below.column(a, j),
					below.column(b, j),
				);
			}
		}
	}
}

/// The sum of the entries of `a`.
fn sum<T: RealScalar, B: LinAlgBackend<T>>(below: &impl Values<T, B>, a: Var) -> T {
	match a {
		Var::Scalar(_) => below.scalar_of(a),
		Var::Vector(_) => slice_sum(below.vector_of(a).as_slice()),
		Var::Matrix(_) => {
			let m = below.matrix_of(a);
			(0..m.ncols()).fold(T::zero(), |acc, j| acc + slice_sum(m.column_as_slice(j)))
		}
	}
}

/// The sum of the products of the entries of `a` and `b`.
fn dot<T: RealScalar, B: LinAlgBackend<T>>(below: &impl Values<T, B>, a: Var, b: Var) -> T {
	match a {
		Var::Scalar(_) => below.scalar_of(a) * below.scalar_of(b),
		Var::Vector(_) => below.vector_of(a).dot(below.vector_of(b)),
		Var::Matrix(_) => below.matrix_of(a).frobenius_dot(below.matrix_of(b)),
	}
}

/// The Euclidean (Frobenius) norm of `a`.
fn norm<T: RealScalar, B: LinAlgBackend<T>>(below: &impl Values<T, B>, a: Var) -> T {
	match a {
		Var::Scalar(_) => below.scalar_of(a).abs(),
		Var::Vector(_) => below.vector_of(a).norm(),
		Var::Matrix(_) => MatrixView::norm(below.matrix_of(a)),
	}
}
