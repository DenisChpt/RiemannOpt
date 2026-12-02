//! Variables: handles to the values of a recording, and their shapes.
//!
//! A variable is an index into the arena of its kind. The typed handles
//! [`SVar`], [`VVar`] and [`MVar`] let the compiler check the kinds of the
//! operands of the typed methods of [`AdSession`](crate::AdSession); [`Var`]
//! carries the kind at run time, for code that only knows it then, such as
//! an interpreter.
//!
//! A variable belongs to the recording that created it: using it in
//! another one refers to an unrelated value, or panics if the index is out
//! of range.

use std::fmt;

/// The kind of a value: a scalar, a vector or a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
	/// A scalar.
	Scalar,
	/// A column vector.
	Vector,
	/// A matrix.
	Matrix,
}

/// The shape of a value, displayed in NumPy notation: `()`, `(n,)` or
/// `(m, n)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
	/// A scalar.
	Scalar,
	/// A vector of the given length.
	Vector(usize),
	/// A matrix with the given numbers of rows and columns.
	Matrix(usize, usize),
}

impl Shape {
	/// The kind of the values of this shape.
	#[must_use]
	pub const fn kind(self) -> Kind {
		match self {
			Self::Scalar => Kind::Scalar,
			Self::Vector(_) => Kind::Vector,
			Self::Matrix(..) => Kind::Matrix,
		}
	}

	/// The number of entries.
	#[must_use]
	pub const fn size(self) -> usize {
		match self {
			Self::Scalar => 1,
			Self::Vector(n) => n,
			Self::Matrix(rows, cols) => rows * cols,
		}
	}
}

impl fmt::Display for Shape {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Scalar => write!(f, "()"),
			Self::Vector(n) => write!(f, "({n},)"),
			Self::Matrix(rows, cols) => write!(f, "({rows}, {cols})"),
		}
	}
}

/// A scalar variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SVar(pub(crate) u32);

/// A vector variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VVar(pub(crate) u32);

/// A matrix variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MVar(pub(crate) u32);

/// A variable of any kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Var {
	/// A scalar variable.
	Scalar(SVar),
	/// A vector variable.
	Vector(VVar),
	/// A matrix variable.
	Matrix(MVar),
}

impl Var {
	/// The kind of the variable.
	#[must_use]
	pub const fn kind(self) -> Kind {
		match self {
			Self::Scalar(_) => Kind::Scalar,
			Self::Vector(_) => Kind::Vector,
			Self::Matrix(_) => Kind::Matrix,
		}
	}

	/// The scalar variable, if the variable is a scalar.
	#[must_use]
	pub const fn as_scalar(self) -> Option<SVar> {
		match self {
			Self::Scalar(v) => Some(v),
			_ => None,
		}
	}

	/// The vector variable, if the variable is a vector.
	#[must_use]
	pub const fn as_vector(self) -> Option<VVar> {
		match self {
			Self::Vector(v) => Some(v),
			_ => None,
		}
	}

	/// The matrix variable, if the variable is a matrix.
	#[must_use]
	pub const fn as_matrix(self) -> Option<MVar> {
		match self {
			Self::Matrix(v) => Some(v),
			_ => None,
		}
	}

	/// The variable of the given kind at `index` in its arena.
	pub(crate) const fn new(kind: Kind, index: u32) -> Self {
		match kind {
			Kind::Scalar => Self::Scalar(SVar(index)),
			Kind::Vector => Self::Vector(VVar(index)),
			Kind::Matrix => Self::Matrix(MVar(index)),
		}
	}

	/// The index of the variable in the arena of its kind.
	pub(crate) const fn index(self) -> usize {
		(match self {
			Self::Scalar(SVar(i)) | Self::Vector(VVar(i)) | Self::Matrix(MVar(i)) => i,
		}) as usize
	}
}

impl From<SVar> for Var {
	fn from(v: SVar) -> Self {
		Self::Scalar(v)
	}
}

impl From<VVar> for Var {
	fn from(v: VVar) -> Self {
		Self::Vector(v)
	}
}

impl From<MVar> for Var {
	fn from(v: MVar) -> Self {
		Self::Matrix(v)
	}
}

mod sealed {
	pub trait Sealed {}
	impl Sealed for super::SVar {}
	impl Sealed for super::VVar {}
	impl Sealed for super::MVar {}
}

/// A typed variable: [`SVar`], [`VVar`] or [`MVar`].
pub trait Variable: Copy + Into<Var> + sealed::Sealed {
	/// The kind of the variable.
	const KIND: Kind;

	/// The typed variable that `var` is, `var` being of kind [`Self::KIND`].
	#[doc(hidden)]
	fn from_var(var: Var) -> Self;
}

impl Variable for SVar {
	const KIND: Kind = Kind::Scalar;

	fn from_var(var: Var) -> Self {
		var.as_scalar().expect("a scalar variable")
	}
}

impl Variable for VVar {
	const KIND: Kind = Kind::Vector;

	fn from_var(var: Var) -> Self {
		var.as_vector().expect("a vector variable")
	}
}

impl Variable for MVar {
	const KIND: Kind = Kind::Matrix;

	fn from_var(var: Var) -> Self {
		var.as_matrix().expect("a matrix variable")
	}
}

/// The kind of the result of an entry-wise operation on `Self` and `Rhs`:
/// two variables of the same kind, or a scalar with an array, the scalar
/// being broadcast.
pub trait Broadcast<Rhs: Variable>: Variable {
	/// The kind of the result.
	type Output: Variable;
}

impl Broadcast<Self> for SVar {
	type Output = Self;
}
impl Broadcast<Self> for VVar {
	type Output = Self;
}
impl Broadcast<Self> for MVar {
	type Output = Self;
}
impl Broadcast<VVar> for SVar {
	type Output = VVar;
}
impl Broadcast<SVar> for VVar {
	type Output = Self;
}
impl Broadcast<MVar> for SVar {
	type Output = MVar;
}
impl Broadcast<SVar> for MVar {
	type Output = Self;
}
