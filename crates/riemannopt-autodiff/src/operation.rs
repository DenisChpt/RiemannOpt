//! The operations a recording is made of.
//!
//! [`Operation`] is the single definition of what the engine computes: its
//! shape rule ([`Operation::output_shape`]), its name, and, in the
//! `forward` and `backward` modules, its value and its derivatives. The
//! typed methods of [`AdSession`](crate::AdSession) and the interpreter API
//! [`AdSession::apply`](crate::AdSession::apply) both record these.
//!
//! The functions applied entry-wise are named as NumPy's universal
//! functions, so that an interpreter of NumPy code can map them by name.
//! At a point where a function is not differentiable, its derivative is
//! the subgradient of minimum norm: 0 for |x| at 0, ½ for each argument of
//! `maximum` and `minimum` when they are equal.

use std::error::Error;
use std::fmt;

use riemannopt_core::linalg::RealScalar;

use crate::var::Shape;

/// A function of one argument, applied to every entry of its operand.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elementwise {
	/// −x
	Negative,
	/// |x|
	Absolute,
	/// x²
	Square,
	/// √x, differentiable for x > 0.
	Sqrt,
	/// eˣ
	Exp,
	/// eˣ − 1, accurate near 0.
	Expm1,
	/// ln x, for x > 0.
	Log,
	/// ln(1 + x), accurate near 0, for x > −1.
	Log1p,
	/// sin x
	Sin,
	/// cos x
	Cos,
	/// tanh x
	Tanh,
}

impl Elementwise {
	/// Every function, in the order of the declaration.
	pub const ALL: [Self; 11] = [
		Self::Negative,
		Self::Absolute,
		Self::Square,
		Self::Sqrt,
		Self::Exp,
		Self::Expm1,
		Self::Log,
		Self::Log1p,
		Self::Sin,
		Self::Cos,
		Self::Tanh,
	];

	/// The name of the function, that of the NumPy universal function.
	#[must_use]
	pub const fn name(self) -> &'static str {
		match self {
			Self::Negative => "negative",
			Self::Absolute => "absolute",
			Self::Square => "square",
			Self::Sqrt => "sqrt",
			Self::Exp => "exp",
			Self::Expm1 => "expm1",
			Self::Log => "log",
			Self::Log1p => "log1p",
			Self::Sin => "sin",
			Self::Cos => "cos",
			Self::Tanh => "tanh",
		}
	}

	/// The function named `name`, as returned by [`Self::name`].
	#[must_use]
	pub fn from_name(name: &str) -> Option<Self> {
		Self::ALL.into_iter().find(|f| f.name() == name)
	}

	/// f(x).
	#[inline]
	pub(crate) fn value<T: RealScalar>(self, x: T) -> T {
		match self {
			Self::Negative => -x,
			Self::Absolute => x.abs(),
			Self::Square => x * x,
			Self::Sqrt => x.sqrt(),
			Self::Exp => x.exp(),
			Self::Expm1 => x.exp_m1(),
			Self::Log => x.ln(),
			Self::Log1p => x.ln_1p(),
			Self::Sin => x.sin(),
			Self::Cos => x.cos(),
			Self::Tanh => x.tanh(),
		}
	}

	/// f′(x), given y = f(x).
	#[inline]
	pub(crate) fn derivative<T: RealScalar>(self, x: T, y: T) -> T {
		match self {
			Self::Negative => -T::one(),
			Self::Absolute => sign(x),
			Self::Square => x + x,
			Self::Sqrt => (y + y).recip(),
			Self::Exp => y,
			Self::Expm1 => y + T::one(),
			Self::Log => x.recip(),
			Self::Log1p => (T::one() + x).recip(),
			Self::Sin => x.cos(),
			Self::Cos => -x.sin(),
			Self::Tanh => T::one() - y * y,
		}
	}
}

/// A function of two arguments, applied entry-wise to operands of the same
/// shape; a scalar operand is broadcast to the shape of the other.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binary {
	/// a + b
	Add,
	/// a − b
	Subtract,
	/// a · b
	Multiply,
	/// a / b
	Divide,
	/// aᵇ, differentiable in b for a > 0.
	Power,
	/// max(a, b)
	Maximum,
	/// min(a, b)
	Minimum,
	/// ln(eᵃ + eᵇ), computed without overflow.
	LogAddExp,
}

impl Binary {
	/// Every function, in the order of the declaration.
	pub const ALL: [Self; 8] = [
		Self::Add,
		Self::Subtract,
		Self::Multiply,
		Self::Divide,
		Self::Power,
		Self::Maximum,
		Self::Minimum,
		Self::LogAddExp,
	];

	/// The name of the function, that of the NumPy universal function.
	#[must_use]
	pub const fn name(self) -> &'static str {
		match self {
			Self::Add => "add",
			Self::Subtract => "subtract",
			Self::Multiply => "multiply",
			Self::Divide => "divide",
			Self::Power => "power",
			Self::Maximum => "maximum",
			Self::Minimum => "minimum",
			Self::LogAddExp => "logaddexp",
		}
	}

	/// The function named `name`, as returned by [`Self::name`].
	#[must_use]
	pub fn from_name(name: &str) -> Option<Self> {
		Self::ALL.into_iter().find(|f| f.name() == name)
	}

	/// f(a, b).
	#[inline]
	pub(crate) fn value<T: RealScalar>(self, a: T, b: T) -> T {
		match self {
			Self::Add => a + b,
			Self::Subtract => a - b,
			Self::Multiply => a * b,
			Self::Divide => a / b,
			Self::Power => a.powf(b),
			Self::Maximum => a.max(b),
			Self::Minimum => a.min(b),
			// max(a, b) + ln(1 + e^{−|a − b|}); a = b also covers a = b = ±∞,
			// where a − b is not a number.
			Self::LogAddExp => {
				if a == b {
					a + T::from_f64_const(std::f64::consts::LN_2)
				} else {
					a.max(b) + (-(a - b).abs()).exp().ln_1p()
				}
			}
		}
	}

	/// ∂f/∂a.
	#[inline]
	pub(crate) fn partial_a<T: RealScalar>(self, a: T, b: T) -> T {
		match self {
			Self::Add | Self::Subtract => T::one(),
			Self::Multiply => b,
			Self::Divide => b.recip(),
			Self::Power => b * a.powf(b - T::one()),
			Self::Maximum => step(a, b),
			Self::Minimum => step(b, a),
			Self::LogAddExp => sigmoid(a, b),
		}
	}

	/// ∂f/∂b, given y = f(a, b).
	#[inline]
	pub(crate) fn partial_b<T: RealScalar>(self, a: T, b: T, y: T) -> T {
		match self {
			Self::Add => T::one(),
			Self::Subtract => -T::one(),
			Self::Multiply => a,
			Self::Divide => -y / b,
			Self::Power => y * a.ln(),
			Self::Maximum => step(b, a),
			Self::Minimum => step(a, b),
			Self::LogAddExp => sigmoid(b, a),
		}
	}
}

/// The sign of x, 0 at 0.
#[inline]
fn sign<T: RealScalar>(x: T) -> T {
	if x > T::zero() {
		T::one()
	} else if x < T::zero() {
		-T::one()
	} else {
		T::zero()
	}
}

/// ∂ln(eᵃ + eᵇ)/∂a = 1/(1 + e^{b − a}), ½ for a = b (also ±∞).
#[inline]
fn sigmoid<T: RealScalar>(a: T, b: T) -> T {
	if a == b {
		T::one() / (T::one() + T::one())
	} else {
		(T::one() + (b - a).exp()).recip()
	}
}

/// ∂max(a, b)/∂a: 1 for a > b, ½ for a = b, 0 otherwise.
#[inline]
fn step<T: RealScalar>(a: T, b: T) -> T {
	if a > b {
		T::one()
	} else if a < b {
		T::zero()
	} else {
		T::one() / (T::one() + T::one())
	}
}

/// An operation of a recording.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operation {
	/// A function of one argument, entry-wise; the result has the shape of
	/// the operand.
	Elementwise(Elementwise),
	/// A function of two arguments, entry-wise, with scalar broadcasting.
	Binary(Binary),
	/// The sum of the entries: a scalar.
	Sum,
	/// The sum of the products of the entries of two operands of the same
	/// shape: aᵀb for vectors, tr(AᵀB) for matrices.
	Dot,
	/// The Euclidean norm, Frobenius for matrices, |a| for scalars; its
	/// gradient a/‖a‖ is taken as 0 at a = 0.
	Norm,
	/// The trace of a square matrix.
	Trace,
	/// The transpose of a matrix.
	Transpose,
	/// The product AB of two matrices.
	MatMul,
	/// The product Ax of a matrix and a vector.
	MatVec,
	/// The product Aᵀx of the transpose of a matrix and a vector.
	MatTVec,
	/// The outer product uvᵀ of two vectors.
	Outer,
	/// The entry `i` of a vector.
	Element(usize),
	/// The entry `(i, j)` of a matrix.
	MatrixElement(usize, usize),
	/// The column `j` of a matrix.
	Column(usize),
	/// The row `i` of a matrix, as a vector.
	Row(usize),
	/// The sums of the columns of a matrix: a vector with an entry per
	/// column.
	ColumnSums,
	/// The sums of the rows of a matrix: a vector with an entry per row.
	RowSums,
}

/// The operations without parameters other than their operands, in the
/// order of the declaration.
const UNPARAMETERISED: [Operation; 11] = [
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

impl Operation {
	/// The number of operands.
	#[must_use]
	pub const fn arity(self) -> usize {
		match self {
			Self::Binary(_)
			| Self::Dot
			| Self::MatMul
			| Self::MatVec
			| Self::MatTVec
			| Self::Outer => 2,
			_ => 1,
		}
	}

	/// The name of the operation.
	#[must_use]
	pub const fn name(self) -> &'static str {
		match self {
			Self::Elementwise(f) => f.name(),
			Self::Binary(f) => f.name(),
			Self::Sum => "sum",
			Self::Dot => "dot",
			Self::Norm => "norm",
			Self::Trace => "trace",
			Self::Transpose => "transpose",
			Self::MatMul => "matmul",
			Self::MatVec => "mat_vec",
			Self::MatTVec => "mat_t_vec",
			Self::Outer => "outer",
			Self::Element(_) | Self::MatrixElement(..) => "element",
			Self::Column(_) => "column",
			Self::Row(_) => "row",
			Self::ColumnSums => "column_sums",
			Self::RowSums => "row_sums",
		}
	}

	/// The operations found by their names: the entry-wise functions and
	/// the operations without parameters. [`Self::Element`],
	/// [`Self::MatrixElement`], [`Self::Column`] and [`Self::Row`] take
	/// indices, and are not.
	pub fn named() -> impl Iterator<Item = Self> {
		Elementwise::ALL
			.into_iter()
			.map(Self::Elementwise)
			.chain(Binary::ALL.into_iter().map(Self::Binary))
			.chain(UNPARAMETERISED)
	}

	/// The operation named `name`, among [`Self::named`].
	#[must_use]
	pub fn from_name(name: &str) -> Option<Self> {
		Self::named().find(|op| op.name() == name)
	}

	/// The shape of the result for operands of the given shapes.
	///
	/// # Errors
	///
	/// A [`ShapeError`] if the operation does not apply to operands of
	/// these numbers, kinds or shapes.
	pub fn output_shape(self, operands: &[Shape]) -> Result<Shape, ShapeError> {
		if operands.len() != self.arity() {
			return Err(ShapeError::Arity {
				operation: self,
				expected: self.arity(),
				given: operands.len(),
			});
		}
		let first = operands[0];
		let second = || operands[1];
		let mismatch = || ShapeError::Mismatch {
			operation: self,
			left: first,
			right: second(),
		};
		match self {
			Self::Elementwise(_) => Ok(first),
			Self::Binary(_) => match (first, second()) {
				(a, b) if a == b => Ok(a),
				(Shape::Scalar, b) => Ok(b),
				(a, Shape::Scalar) => Ok(a),
				_ => Err(mismatch()),
			},
			Self::Sum | Self::Norm => Ok(Shape::Scalar),
			Self::Dot => {
				if first == second() {
					Ok(Shape::Scalar)
				} else {
					Err(mismatch())
				}
			}
			Self::Trace => {
				let (rows, cols) = self.matrix(first)?;
				if rows == cols {
					Ok(Shape::Scalar)
				} else {
					Err(ShapeError::NotSquare {
						operation: self,
						shape: first,
					})
				}
			}
			Self::Transpose => {
				let (rows, cols) = self.matrix(first)?;
				Ok(Shape::Matrix(cols, rows))
			}
			Self::MatMul => {
				let ((rows, inner), (inner_b, cols)) =
					(self.matrix(first)?, self.matrix(second())?);
				if inner == inner_b {
					Ok(Shape::Matrix(rows, cols))
				} else {
					Err(mismatch())
				}
			}
			Self::MatVec | Self::MatTVec => {
				let ((rows, cols), n) = (self.matrix(first)?, self.vector(second())?);
				let (input, output) = if self == Self::MatVec {
					(cols, rows)
				} else {
					(rows, cols)
				};
				if n == input {
					Ok(Shape::Vector(output))
				} else {
					Err(mismatch())
				}
			}
			Self::Outer => Ok(Shape::Matrix(self.vector(first)?, self.vector(second())?)),
			Self::Element(i) => {
				self.in_bounds(i, self.vector(first)?)?;
				Ok(Shape::Scalar)
			}
			Self::MatrixElement(i, j) => {
				let (rows, cols) = self.matrix(first)?;
				self.in_bounds(i, rows)?;
				self.in_bounds(j, cols)?;
				Ok(Shape::Scalar)
			}
			Self::Column(j) => {
				let (rows, cols) = self.matrix(first)?;
				self.in_bounds(j, cols)?;
				Ok(Shape::Vector(rows))
			}
			Self::Row(i) => {
				let (rows, cols) = self.matrix(first)?;
				self.in_bounds(i, rows)?;
				Ok(Shape::Vector(cols))
			}
			Self::ColumnSums => Ok(Shape::Vector(self.matrix(first)?.1)),
			Self::RowSums => Ok(Shape::Vector(self.matrix(first)?.0)),
		}
	}

	const fn matrix(self, shape: Shape) -> Result<(usize, usize), ShapeError> {
		match shape {
			Shape::Matrix(rows, cols) => Ok((rows, cols)),
			_ => Err(ShapeError::Kind {
				operation: self,
				expected: "a matrix",
				shape,
			}),
		}
	}

	const fn vector(self, shape: Shape) -> Result<usize, ShapeError> {
		match shape {
			Shape::Vector(n) => Ok(n),
			_ => Err(ShapeError::Kind {
				operation: self,
				expected: "a vector",
				shape,
			}),
		}
	}

	const fn in_bounds(self, index: usize, len: usize) -> Result<(), ShapeError> {
		if index < len {
			Ok(())
		} else {
			Err(ShapeError::OutOfBounds {
				operation: self,
				index,
				len,
			})
		}
	}
}

impl fmt::Display for Operation {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.name())
	}
}

/// Why an operation does not apply to its operands.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeError {
	/// The operation takes another number of operands.
	Arity {
		/// The operation.
		operation: Operation,
		/// The number of operands it takes.
		expected: usize,
		/// The number of operands given.
		given: usize,
	},
	/// An operand is not of a kind the operation takes.
	Kind {
		/// The operation.
		operation: Operation,
		/// The kind it takes, such as "a matrix".
		expected: &'static str,
		/// The shape of the operand.
		shape: Shape,
	},
	/// The shapes of the operands do not fit together.
	Mismatch {
		/// The operation.
		operation: Operation,
		/// The shape of the first operand.
		left: Shape,
		/// The shape of the second operand.
		right: Shape,
	},
	/// The operand is not a square matrix.
	NotSquare {
		/// The operation.
		operation: Operation,
		/// The shape of the operand.
		shape: Shape,
	},
	/// An index is out of range.
	OutOfBounds {
		/// The operation.
		operation: Operation,
		/// The index.
		index: usize,
		/// The length of the dimension indexed.
		len: usize,
	},
}

impl fmt::Display for ShapeError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Arity {
				operation,
				expected,
				given,
			} => {
				let plural = if *expected == 1 { "" } else { "s" };
				write!(
					f,
					"{operation} takes {expected} operand{plural}, got {given}"
				)
			}
			Self::Kind {
				operation,
				expected,
				shape,
			} => write!(f, "{operation} takes {expected}, got shape {shape}"),
			Self::Mismatch {
				operation,
				left,
				right,
			} => write!(f, "{operation}: incompatible shapes {left} and {right}"),
			Self::NotSquare { operation, shape } => {
				write!(f, "{operation} takes a square matrix, got shape {shape}")
			}
			Self::OutOfBounds {
				operation,
				index,
				len,
			} => write!(
				f,
				"{operation}: index {index} is out of bounds for size {len}"
			),
		}
	}
}

impl Error for ShapeError {}
