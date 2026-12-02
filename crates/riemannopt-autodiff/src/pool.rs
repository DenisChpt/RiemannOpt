//! Arenas of values, indexed by variables.
//!
//! A pool holds the values (or the adjoints) of a recording in three
//! arenas, one per kind. An instruction writes a slot allocated after those
//! of its operands, so an arena split at the index of the output gives
//! disjoint borrows of the operands and of the output.
//!
//! Slots outlive the recordings that use them: a session that records the
//! same operations again reuses its buffers, and allocates nothing.

use riemannopt_core::linalg::{
	LinAlgBackend, MatrixOps, MatrixView, RealScalar, VectorOps, VectorView,
};

use crate::var::{Kind, MVar, SVar, Shape, VVar, Var};

/// Arenas of scalars, vectors and matrices.
pub struct Pool<T: RealScalar, B: LinAlgBackend<T>> {
	pub scalars: Vec<T>,
	pub vectors: Vec<B::Vector>,
	pub matrices: Vec<B::Matrix>,
}

impl<T: RealScalar, B: LinAlgBackend<T>> Clone for Pool<T, B> {
	fn clone(&self) -> Self {
		Self {
			scalars: self.scalars.clone(),
			vectors: self.vectors.clone(),
			matrices: self.matrices.clone(),
		}
	}
}

impl<T: RealScalar, B: LinAlgBackend<T>> Default for Pool<T, B> {
	fn default() -> Self {
		Self::new()
	}
}

impl<T: RealScalar, B: LinAlgBackend<T>> Pool<T, B> {
	pub const fn new() -> Self {
		Self {
			scalars: Vec::new(),
			vectors: Vec::new(),
			matrices: Vec::new(),
		}
	}

	/// Makes the slot of `var` exist with `shape`, reusing its buffer when
	/// it has that shape. Slots are created in order: the index of `var` is
	/// at most the number of slots of its kind.
	pub fn ensure(&mut self, var: Var, shape: Shape) {
		let index = var.index();
		match shape {
			Shape::Scalar => {
				if index == self.scalars.len() {
					self.scalars.push(T::zero());
				}
			}
			Shape::Vector(n) => {
				if index == self.vectors.len() {
					self.vectors.push(B::Vector::zeros(n));
				} else if self.vectors[index].len() != n {
					self.vectors[index] = B::Vector::zeros(n);
				}
			}
			Shape::Matrix(rows, cols) => {
				if index == self.matrices.len() {
					self.matrices.push(B::Matrix::zeros(rows, cols));
				} else {
					let m = &self.matrices[index];
					if (m.nrows(), m.ncols()) != (rows, cols) {
						self.matrices[index] = B::Matrix::zeros(rows, cols);
					}
				}
			}
		}
	}

	/// The shape of the value of `var`.
	pub fn shape(&self, var: Var) -> Shape {
		match var {
			Var::Scalar(_) => Shape::Scalar,
			Var::Vector(v) => Shape::Vector(self.vector(v).len()),
			Var::Matrix(m) => {
				let m = self.matrix(m);
				Shape::Matrix(m.nrows(), m.ncols())
			}
		}
	}

	pub fn scalar(&self, v: SVar) -> T {
		self.scalars[v.0 as usize]
	}

	pub fn scalar_mut(&mut self, v: SVar) -> &mut T {
		&mut self.scalars[v.0 as usize]
	}

	pub fn vector(&self, v: VVar) -> &B::Vector {
		&self.vectors[v.0 as usize]
	}

	pub fn vector_mut(&mut self, v: VVar) -> &mut B::Vector {
		&mut self.vectors[v.0 as usize]
	}

	pub fn matrix(&self, m: MVar) -> &B::Matrix {
		&self.matrices[m.0 as usize]
	}

	pub fn matrix_mut(&mut self, m: MVar) -> &mut B::Matrix {
		&mut self.matrices[m.0 as usize]
	}

	/// Sets the value of `var` to zero.
	pub fn zero(&mut self, var: Var) {
		match var {
			Var::Scalar(s) => *self.scalar_mut(s) = T::zero(),
			Var::Vector(v) => self.vector_mut(v).fill(T::zero()),
			Var::Matrix(m) => self.matrix_mut(m).fill(T::zero()),
		}
	}

	/// The values below `out` in its arena (all of the other arenas), and
	/// the slot of `out`, to compute an instruction.
	pub fn split_for_write(&mut self, out: Var) -> (Below<'_, T, B>, OutMut<'_, T, B>) {
		let i = out.index();
		match out.kind() {
			Kind::Scalar => {
				let (below, rest) = self.scalars.split_at_mut(i);
				(
					Below {
						scalars: below,
						vectors: &self.vectors,
						matrices: &self.matrices,
					},
					OutMut::Scalar(&mut rest[0]),
				)
			}
			Kind::Vector => {
				let (below, rest) = self.vectors.split_at_mut(i);
				(
					Below {
						scalars: &self.scalars,
						vectors: below,
						matrices: &self.matrices,
					},
					OutMut::Vector(&mut rest[0]),
				)
			}
			Kind::Matrix => {
				let (below, rest) = self.matrices.split_at_mut(i);
				(
					Below {
						scalars: &self.scalars,
						vectors: &self.vectors,
						matrices: below,
					},
					OutMut::Matrix(&mut rest[0]),
				)
			}
		}
	}

	/// The slots below `out` in its arena (all of the other arenas),
	/// mutable, and the slot of `out`, to propagate its adjoint.
	pub fn split_for_accumulate(&mut self, out: Var) -> (BelowMut<'_, T, B>, OutRef<'_, T, B>) {
		let i = out.index();
		match out.kind() {
			Kind::Scalar => {
				let (below, rest) = self.scalars.split_at_mut(i);
				(
					BelowMut {
						scalars: below,
						vectors: &mut self.vectors,
						matrices: &mut self.matrices,
					},
					OutRef::Scalar(rest[0]),
				)
			}
			Kind::Vector => {
				let (below, rest) = self.vectors.split_at_mut(i);
				(
					BelowMut {
						scalars: &mut self.scalars,
						vectors: below,
						matrices: &mut self.matrices,
					},
					OutRef::Vector(&rest[0]),
				)
			}
			Kind::Matrix => {
				let (below, rest) = self.matrices.split_at_mut(i);
				(
					BelowMut {
						scalars: &mut self.scalars,
						vectors: &mut self.vectors,
						matrices: below,
					},
					OutRef::Matrix(&rest[0]),
				)
			}
		}
	}
}

/// Read access to slots, in a pool or below an output.
pub trait Values<T: RealScalar, B: LinAlgBackend<T>> {
	fn scalars(&self) -> &[T];
	fn vectors(&self) -> &[B::Vector];
	fn matrices(&self) -> &[B::Matrix];

	/// The scalar value of `var`, a scalar variable.
	fn scalar_of(&self, var: Var) -> T {
		self.scalars()[var.index()]
	}

	/// The vector value of `var`, a vector variable.
	fn vector_of(&self, var: Var) -> &B::Vector {
		debug_assert_eq!(var.kind(), Kind::Vector);
		&self.vectors()[var.index()]
	}

	/// The matrix value of `var`, a matrix variable.
	fn matrix_of(&self, var: Var) -> &B::Matrix {
		debug_assert_eq!(var.kind(), Kind::Matrix);
		&self.matrices()[var.index()]
	}

	/// The entries of `var` in column `j` (the whole vector for `j = 0`),
	/// or its value if it is a scalar, which broadcasts.
	fn column(&self, var: Var, j: usize) -> Column<'_, T> {
		match var {
			Var::Scalar(_) => Column::Broadcast(self.scalar_of(var)),
			Var::Vector(_) => Column::Entries(self.vector_of(var).as_slice()),
			Var::Matrix(_) => Column::Entries(self.matrix_of(var).column_as_slice(j)),
		}
	}
}

impl<T: RealScalar, B: LinAlgBackend<T>> Values<T, B> for Pool<T, B> {
	fn scalars(&self) -> &[T] {
		&self.scalars
	}
	fn vectors(&self) -> &[B::Vector] {
		&self.vectors
	}
	fn matrices(&self) -> &[B::Matrix] {
		&self.matrices
	}
}

/// The entries of a column of an operand, or a scalar operand broadcast.
#[derive(Clone, Copy)]
pub enum Column<'a, T> {
	Broadcast(T),
	Entries(&'a [T]),
}

impl<T: Copy> Column<'_, T> {
	#[inline]
	pub const fn get(self, i: usize) -> T {
		match self {
			Self::Broadcast(value) => value,
			Self::Entries(entries) => entries[i],
		}
	}
}

/// The slots below an output.
pub struct Below<'a, T: RealScalar, B: LinAlgBackend<T>> {
	scalars: &'a [T],
	vectors: &'a [B::Vector],
	matrices: &'a [B::Matrix],
}

impl<T: RealScalar, B: LinAlgBackend<T>> Values<T, B> for Below<'_, T, B> {
	fn scalars(&self) -> &[T] {
		self.scalars
	}
	fn vectors(&self) -> &[B::Vector] {
		self.vectors
	}
	fn matrices(&self) -> &[B::Matrix] {
		self.matrices
	}
}

/// The slot an instruction writes.
pub enum OutMut<'a, T: RealScalar, B: LinAlgBackend<T>> {
	Scalar(&'a mut T),
	Vector(&'a mut B::Vector),
	Matrix(&'a mut B::Matrix),
}

/// The slots below an output, mutable.
pub struct BelowMut<'a, T: RealScalar, B: LinAlgBackend<T>> {
	scalars: &'a mut [T],
	vectors: &'a mut [B::Vector],
	matrices: &'a mut [B::Matrix],
}

impl<T: RealScalar, B: LinAlgBackend<T>> BelowMut<'_, T, B> {
	pub const fn scalar_mut(&mut self, var: Var) -> &mut T {
		&mut self.scalars[var.index()]
	}

	pub fn vector_mut(&mut self, var: Var) -> &mut B::Vector {
		debug_assert_eq!(var.kind(), Kind::Vector);
		&mut self.vectors[var.index()]
	}

	pub fn matrix_mut(&mut self, var: Var) -> &mut B::Matrix {
		debug_assert_eq!(var.kind(), Kind::Matrix);
		&mut self.matrices[var.index()]
	}
}

/// The adjoint of the output of an instruction.
pub enum OutRef<'a, T: RealScalar, B: LinAlgBackend<T>> {
	Scalar(T),
	Vector(&'a B::Vector),
	Matrix(&'a B::Matrix),
}

impl<'a, T: RealScalar, B: LinAlgBackend<T>> OutRef<'a, T, B> {
	pub fn scalar(&self) -> T {
		match self {
			Self::Scalar(value) => *value,
			_ => unreachable!("a scalar output"),
		}
	}

	pub fn vector(&self) -> &'a B::Vector {
		match self {
			Self::Vector(value) => value,
			_ => unreachable!("a vector output"),
		}
	}

	pub fn matrix(&self) -> &'a B::Matrix {
		match self {
			Self::Matrix(value) => value,
			_ => unreachable!("a matrix output"),
		}
	}

	/// The entries of column `j` of the output (the whole vector for
	/// `j = 0`), or its value if it is a scalar.
	pub fn column(&self, j: usize) -> Column<'a, T> {
		match self {
			Self::Scalar(value) => Column::Broadcast(*value),
			Self::Vector(value) => Column::Entries(value.as_slice()),
			Self::Matrix(value) => Column::Entries(value.column_as_slice(j)),
		}
	}
}
