//! Differentiation of an instruction: the adjoints of its operands from
//! that of its output.
//!
//! The rules accumulate into the adjoints of the active operands only:
//! constants, and values computed from constants alone, receive nothing.
//! An operand that appears twice, as in x ⊙ x, receives both contributions
//! in turn.

use riemannopt_core::linalg::{LinAlgBackend, MatrixOps, MatrixView, RealScalar, VectorOps};

use crate::operation::{Binary, Elementwise, Operation};
use crate::pool::{BelowMut, Column, OutRef, Pool, Values};
use crate::tape::{Activity, Instruction};
use crate::var::{SVar, Shape, Var};

/// Differentiates `output` through `instructions`: sets the adjoints of
/// the active values to the derivatives of `output` with respect to them.
/// The adjoints of the other values are left as they are.
pub fn backward_pass<T: RealScalar, B: LinAlgBackend<T>>(
	instructions: &[Instruction],
	activity: &Activity,
	values: &Pool<T, B>,
	adjoints: &mut Pool<T, B>,
	output: SVar,
) {
	for var in activity.active() {
		adjoints.zero(var);
	}
	if !activity.is_active(output.into()) {
		return;
	}
	*adjoints.scalar_mut(output) = T::one();
	for instruction in instructions.iter().rev() {
		if activity.is_active(instruction.out) {
			backward(values, adjoints, activity, instruction);
		}
	}
}

/// Adds to the adjoints of the active operands of `instruction` their
/// contributions through it, given the adjoint of its output.
fn backward<T: RealScalar, B: LinAlgBackend<T>>(
	values: &Pool<T, B>,
	adjoints: &mut Pool<T, B>,
	activity: &Activity,
	instruction: &Instruction,
) {
	let (grads, go) = adjoints.split_for_accumulate(instruction.out);
	let [a, b] = instruction.operands;
	let mut rule = Rule {
		values,
		grads,
		go,
		a,
		b,
		out: instruction.out,
		active_a: activity.is_active(a),
		active_b: instruction.operation.arity() == 2 && activity.is_active(b),
	};
	match instruction.operation {
		Operation::Elementwise(_)
		| Operation::Binary(_)
		| Operation::Sum
		| Operation::Dot
		| Operation::Norm => rule.entrywise(instruction.operation),
		Operation::Trace
		| Operation::Transpose
		| Operation::MatMul
		| Operation::MatVec
		| Operation::MatTVec
		| Operation::Outer => rule.linear_algebra(instruction.operation),
		Operation::Element(_)
		| Operation::MatrixElement(..)
		| Operation::Column(_)
		| Operation::Row(_)
		| Operation::ColumnSums
		| Operation::RowSums => rule.indexing(instruction.operation),
	}
}

/// The differentiation of an instruction out = op(a, b).
struct Rule<'v, 'g, T: RealScalar, B: LinAlgBackend<T>> {
	values: &'v Pool<T, B>,
	/// The adjoints of the slots below the output.
	grads: BelowMut<'g, T, B>,
	/// The adjoint of the output.
	go: OutRef<'g, T, B>,
	a: Var,
	b: Var,
	out: Var,
	active_a: bool,
	active_b: bool,
}

impl<T: RealScalar, B: LinAlgBackend<T>> Rule<'_, '_, T, B> {
	/// Entry-wise functions and reductions.
	fn entrywise(&mut self, operation: Operation) {
		let (values, a, b, out) = (self.values, self.a, self.b, self.out);
		match operation {
			Operation::Elementwise(f) => {
				if self.active_a {
					map(values, &mut self.grads, &self.go, f, a, out);
				}
			}
			Operation::Binary(f) => {
				if self.active_a {
					zip(values, &mut self.grads, &self.go, f, [a, b], out, Side::A);
				}
				if self.active_b {
					zip(values, &mut self.grads, &self.go, f, [a, b], out, Side::B);
				}
			}
			Operation::Sum => {
				if self.active_a {
					add_constant(&mut self.grads, a, self.go.scalar());
				}
			}
			Operation::Dot => {
				let go = self.go.scalar();
				if self.active_a {
					axpy(values, &mut self.grads, go, b, a);
				}
				if self.active_b {
					axpy(values, &mut self.grads, go, a, b);
				}
			}
			Operation::Norm => {
				if self.active_a {
					let (go, y) = (self.go.scalar(), values.scalar_of(out));
					match a {
						Var::Scalar(_) => {
							let x = values.scalar_of(a);
							*self.grads.scalar_mut(a) +=
								go * Elementwise::Absolute.derivative(x, y);
						}
						// a/‖a‖, taken as 0 at a = 0.
						_ if y > T::zero() => axpy(values, &mut self.grads, go / y, a, a),
						_ => {}
					}
				}
			}
			_ => unreachable!("an entry-wise operation or a reduction"),
		}
	}

	/// Products, transposes and traces.
	fn linear_algebra(&mut self, operation: Operation) {
		let (values, a, b) = (self.values, self.a, self.b);
		match operation {
			Operation::Trace => {
				if self.active_a {
					let (go, ga) = (self.go.scalar(), self.grads.matrix_mut(a));
					for i in 0..ga.nrows() {
						*ga.get_mut(i, i) += go;
					}
				}
			}
			Operation::Transpose => {
				if self.active_a {
					let go = self.go.matrix();
					self.grads.matrix_mut(a).add_transpose_of(T::one(), go);
				}
			}
			Operation::MatMul => {
				// Y = AB: Ā += ȲBᵀ, B̄ += AᵀȲ.
				let go = self.go.matrix();
				if self.active_a {
					let b = values.matrix_of(b).as_view();
					self.grads
						.matrix_mut(a)
						.gemm_bt(T::one(), go.as_view(), b, T::one());
				}
				if self.active_b {
					let a = values.matrix_of(a).as_view();
					self.grads
						.matrix_mut(b)
						.gemm_at(T::one(), a, go.as_view(), T::one());
				}
			}
			Operation::MatVec => {
				// y = Ax: Ā += ȳxᵀ, x̄ += Aᵀȳ.
				let go = self.go.vector();
				if self.active_a {
					self.grads
						.matrix_mut(a)
						.ger(T::one(), go, values.vector_of(b));
				}
				if self.active_b {
					let gx = self.grads.vector_mut(b);
					values
						.matrix_of(a)
						.mat_t_vec_axpy(T::one(), go, T::one(), gx);
				}
			}
			Operation::MatTVec => {
				// y = Aᵀx: Ā += xȳᵀ, x̄ += Aȳ.
				let go = self.go.vector();
				if self.active_a {
					self.grads
						.matrix_mut(a)
						.ger(T::one(), values.vector_of(b), go);
				}
				if self.active_b {
					let gx = self.grads.vector_mut(b);
					values.matrix_of(a).mat_vec_axpy(T::one(), go, T::one(), gx);
				}
			}
			Operation::Outer => {
				// Y = uvᵀ: ū += Ȳv, v̄ += Ȳᵀu.
				let go = self.go.matrix();
				if self.active_a {
					let gu = self.grads.vector_mut(a);
					go.mat_vec_axpy(T::one(), values.vector_of(b), T::one(), gu);
				}
				if self.active_b {
					let gv = self.grads.vector_mut(b);
					go.mat_t_vec_axpy(T::one(), values.vector_of(a), T::one(), gv);
				}
			}
			_ => unreachable!("an operation of linear algebra"),
		}
	}

	/// Entries, rows, columns and their sums.
	fn indexing(&mut self, operation: Operation) {
		if !self.active_a {
			return;
		}
		let a = self.a;
		match operation {
			Operation::Element(i) => *self.grads.vector_mut(a).get_mut(i) += self.go.scalar(),
			Operation::MatrixElement(i, j) => {
				*self.grads.matrix_mut(a).get_mut(i, j) += self.go.scalar();
			}
			Operation::Column(j) => {
				let go = self.go.vector().as_slice();
				add_slice(self.grads.matrix_mut(a).column_as_mut_slice(j), go);
			}
			Operation::Row(i) => {
				let (go, ga) = (self.go.vector().as_slice(), self.grads.matrix_mut(a));
				for (j, &g) in go.iter().enumerate() {
					*ga.get_mut(i, j) += g;
				}
			}
			Operation::ColumnSums => {
				let (go, ga) = (self.go.vector().as_slice(), self.grads.matrix_mut(a));
				for (j, &g) in go.iter().enumerate() {
					for entry in ga.column_as_mut_slice(j) {
						*entry += g;
					}
				}
			}
			Operation::RowSums => {
				let (go, ga) = (self.go.vector().as_slice(), self.grads.matrix_mut(a));
				for j in 0..ga.ncols() {
					add_slice(ga.column_as_mut_slice(j), go);
				}
			}
			_ => unreachable!("an operation of indexing"),
		}
	}
}

fn add_slice<T: RealScalar>(target: &mut [T], source: &[T]) {
	for (t, &s) in target.iter_mut().zip(source) {
		*t += s;
	}
}

/// ā += c on every entry of `a`.
fn add_constant<T: RealScalar, B: LinAlgBackend<T>>(grads: &mut BelowMut<'_, T, B>, a: Var, c: T) {
	match a {
		Var::Scalar(_) => *grads.scalar_mut(a) += c,
		Var::Vector(_) => {
			for entry in grads.vector_mut(a).as_mut_slice() {
				*entry += c;
			}
		}
		Var::Matrix(_) => grads.matrix_mut(a).map_mut(|entry| entry + c),
	}
}

/// t̄ += α s, for `s` and `t` of the same shape.
fn axpy<T: RealScalar, B: LinAlgBackend<T>>(
	values: &Pool<T, B>,
	grads: &mut BelowMut<'_, T, B>,
	alpha: T,
	s: Var,
	t: Var,
) {
	match t {
		Var::Scalar(_) => *grads.scalar_mut(t) += alpha * values.scalar_of(s),
		Var::Vector(_) => grads
			.vector_mut(t)
			.axpy(alpha, values.vector_of(s), T::one()),
		Var::Matrix(_) => grads
			.matrix_mut(t)
			.mat_axpy(alpha, values.matrix_of(s), T::one()),
	}
}

/// ā += ȳ ⊙ f′(a), for y = f(a) entry-wise.
fn map<T: RealScalar, B: LinAlgBackend<T>>(
	values: &Pool<T, B>,
	grads: &mut BelowMut<'_, T, B>,
	go: &OutRef<'_, T, B>,
	f: Elementwise,
	a: Var,
	out: Var,
) {
	let apply = |ga: &mut [T], go: Column<'_, T>, x: Column<'_, T>, y: Column<'_, T>| {
		for (i, ga) in ga.iter_mut().enumerate() {
			*ga += go.get(i) * f.derivative(x.get(i), y.get(i));
		}
	};
	match a {
		Var::Scalar(_) => {
			let (x, y) = (values.scalar_of(a), values.scalar_of(out));
			*grads.scalar_mut(a) += go.scalar() * f.derivative(x, y);
		}
		Var::Vector(_) => apply(
			grads.vector_mut(a).as_mut_slice(),
			go.column(0),
			values.column(a, 0),
			values.column(out, 0),
		),
		Var::Matrix(_) => {
			let ga = grads.matrix_mut(a);
			for j in 0..ga.ncols() {
				apply(
					ga.column_as_mut_slice(j),
					go.column(j),
					values.column(a, j),
					values.column(out, j),
				);
			}
		}
	}
}

/// The operand of a binary function being differentiated.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
	A,
	B,
}

/// The contribution to the adjoint of operand `side` of y = f(a, b): ȳ ⊙
/// ∂f/∂side, summed over the entries when that operand is a scalar
/// broadcast to an array.
fn zip<T: RealScalar, B: LinAlgBackend<T>>(
	values: &Pool<T, B>,
	grads: &mut BelowMut<'_, T, B>,
	go: &OutRef<'_, T, B>,
	f: Binary,
	[a, b]: [Var; 2],
	out: Var,
	side: Side,
) {
	let target = if side == Side::A { a } else { b };
	let partial = |i: usize, a: Column<'_, T>, b: Column<'_, T>, y: Column<'_, T>| {
		let (a, b, y) = (a.get(i), b.get(i), y.get(i));
		if side == Side::A {
			f.partial_a(a, b)
		} else {
			f.partial_b(a, b, y)
		}
	};
	// The columns of the output, and the number of entries in each.
	let (columns, rows) = match values.shape(out) {
		Shape::Scalar => (1, 1),
		Shape::Vector(n) => (1, n),
		Shape::Matrix(rows, cols) => (cols, rows),
	};
	match target {
		Var::Scalar(_) => {
			let mut total = T::zero();
			for j in 0..columns {
				let (ca, cb, cy, cg) = (
					values.column(a, j),
					values.column(b, j),
					values.column(out, j),
					go.column(j),
				);
				for i in 0..rows {
					total += cg.get(i) * partial(i, ca, cb, cy);
				}
			}
			*grads.scalar_mut(target) += total;
		}
		Var::Vector(_) => {
			let gt = grads.vector_mut(target).as_mut_slice();
			let (ca, cb, cy, cg) = (
				values.column(a, 0),
				values.column(b, 0),
				values.column(out, 0),
				go.column(0),
			);
			for (i, g) in gt.iter_mut().enumerate() {
				*g += cg.get(i) * partial(i, ca, cb, cy);
			}
		}
		Var::Matrix(_) => {
			let gt = grads.matrix_mut(target);
			for j in 0..columns {
				let (ca, cb, cy, cg) = (
					values.column(a, j),
					values.column(b, j),
					values.column(out, j),
					go.column(j),
				);
				for (i, g) in gt.column_as_mut_slice(j).iter_mut().enumerate() {
					*g += cg.get(i) * partial(i, ca, cb, cy);
				}
			}
		}
	}
}
