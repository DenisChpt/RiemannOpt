//! The inputs of a function: how a point enters a recording.

use std::fmt::Debug;

use riemannopt_core::linalg::{
	LinAlgBackend, MatrixOps, MatrixView, RealScalar, VectorOps, VectorView,
};

use crate::pool::Pool;
use crate::session::AdSession;
use crate::var::{MVar, VVar, Var};

/// The variables a point is recorded as: [`VVar`] for vectors, [`MVar`]
/// for matrices, and pairs of inputs for pairs of points, the points of
/// product manifolds.
///
/// The trait is sealed; its methods are internal.
pub trait Input<T: RealScalar, B: LinAlgBackend<T>>:
	Copy + Debug + Send + Sync + 'static + private::Sealed
{
	/// The points.
	type Point: Clone + Debug + Send + Sync;

	/// Records `point` as an input of `session`.
	#[doc(hidden)]
	fn record(session: &mut AdSession<T, B>, point: &Self::Point) -> Self;

	/// Calls `f` on each variable of the input.
	#[doc(hidden)]
	fn visit(self, f: &mut impl FnMut(Var));

	/// The input whose variables are those of `self` mapped by `f`.
	#[doc(hidden)]
	#[must_use]
	fn remap(self, f: &impl Fn(Var) -> Var) -> Self;

	/// Writes `point` into the slots of the input.
	#[doc(hidden)]
	fn write(self, values: &mut Pool<T, B>, point: &Self::Point);

	/// Copies the adjoints of the input into `gradient`.
	#[doc(hidden)]
	fn read(self, adjoints: &Pool<T, B>, gradient: &mut Self::Point);

	/// A point of the shape of `point`, with entries 0.
	#[doc(hidden)]
	fn zeros_like(point: &Self::Point) -> Self::Point;

	/// Whether `a` and `b` have the same entries.
	#[doc(hidden)]
	fn same(a: &Self::Point, b: &Self::Point) -> bool;

	/// y ← x.
	#[doc(hidden)]
	fn copy(x: &Self::Point, y: &mut Self::Point);

	/// y ← y + αx.
	#[doc(hidden)]
	fn axpy(alpha: T, x: &Self::Point, y: &mut Self::Point);

	/// y ← αy.
	#[doc(hidden)]
	fn scale(alpha: T, y: &mut Self::Point);

	/// The sum of the squares of the entries.
	#[doc(hidden)]
	fn norm_squared(x: &Self::Point) -> T;
}

mod private {
	pub trait Sealed {}
	impl Sealed for super::VVar {}
	impl Sealed for super::MVar {}
	impl<A: Sealed, B: Sealed> Sealed for (A, B) {}
}

impl<T: RealScalar, B: LinAlgBackend<T>> Input<T, B> for VVar {
	type Point = B::Vector;

	fn record(session: &mut AdSession<T, B>, point: &Self::Point) -> Self {
		session.input_vector(point)
	}

	fn visit(self, f: &mut impl FnMut(Var)) {
		f(self.into());
	}

	fn remap(self, f: &impl Fn(Var) -> Var) -> Self {
		f(self.into()).as_vector().expect("a vector")
	}

	fn write(self, values: &mut Pool<T, B>, point: &Self::Point) {
		values.vector_mut(self).copy_from(point);
	}

	fn read(self, adjoints: &Pool<T, B>, gradient: &mut Self::Point) {
		gradient.copy_from(adjoints.vector(self));
	}

	fn zeros_like(point: &Self::Point) -> Self::Point {
		B::Vector::zeros(point.len())
	}

	fn same(a: &Self::Point, b: &Self::Point) -> bool {
		a.as_slice() == b.as_slice()
	}

	fn copy(x: &Self::Point, y: &mut Self::Point) {
		y.copy_from(x);
	}

	fn axpy(alpha: T, x: &Self::Point, y: &mut Self::Point) {
		y.axpy(alpha, x, T::one());
	}

	fn scale(alpha: T, y: &mut Self::Point) {
		y.scale_mut(alpha);
	}

	fn norm_squared(x: &Self::Point) -> T {
		x.norm_squared()
	}
}

impl<T: RealScalar, B: LinAlgBackend<T>> Input<T, B> for MVar {
	type Point = B::Matrix;

	fn record(session: &mut AdSession<T, B>, point: &Self::Point) -> Self {
		session.input_matrix(point)
	}

	fn visit(self, f: &mut impl FnMut(Var)) {
		f(self.into());
	}

	fn remap(self, f: &impl Fn(Var) -> Var) -> Self {
		f(self.into()).as_matrix().expect("a matrix")
	}

	fn write(self, values: &mut Pool<T, B>, point: &Self::Point) {
		values.matrix_mut(self).copy_from(point);
	}

	fn read(self, adjoints: &Pool<T, B>, gradient: &mut Self::Point) {
		gradient.copy_from(adjoints.matrix(self));
	}

	fn zeros_like(point: &Self::Point) -> Self::Point {
		B::Matrix::zeros(point.nrows(), point.ncols())
	}

	fn same(a: &Self::Point, b: &Self::Point) -> bool {
		(a.nrows(), a.ncols()) == (b.nrows(), b.ncols())
			&& (0..a.ncols()).all(|j| a.column_as_slice(j) == b.column_as_slice(j))
	}

	fn copy(x: &Self::Point, y: &mut Self::Point) {
		y.copy_from(x);
	}

	fn axpy(alpha: T, x: &Self::Point, y: &mut Self::Point) {
		y.mat_axpy(alpha, x, T::one());
	}

	fn scale(alpha: T, y: &mut Self::Point) {
		y.scale_mut(alpha);
	}

	fn norm_squared(x: &Self::Point) -> T {
		x.frobenius_dot(x)
	}
}

impl<T, B, X1, X2> Input<T, B> for (X1, X2)
where
	T: RealScalar,
	B: LinAlgBackend<T>,
	X1: Input<T, B>,
	X2: Input<T, B>,
{
	type Point = (X1::Point, X2::Point);

	fn record(session: &mut AdSession<T, B>, point: &Self::Point) -> Self {
		(X1::record(session, &point.0), X2::record(session, &point.1))
	}

	fn visit(self, f: &mut impl FnMut(Var)) {
		self.0.visit(f);
		self.1.visit(f);
	}

	fn remap(self, f: &impl Fn(Var) -> Var) -> Self {
		(self.0.remap(f), self.1.remap(f))
	}

	fn write(self, values: &mut Pool<T, B>, point: &Self::Point) {
		self.0.write(values, &point.0);
		self.1.write(values, &point.1);
	}

	fn read(self, adjoints: &Pool<T, B>, gradient: &mut Self::Point) {
		self.0.read(adjoints, &mut gradient.0);
		self.1.read(adjoints, &mut gradient.1);
	}

	fn zeros_like(point: &Self::Point) -> Self::Point {
		(X1::zeros_like(&point.0), X2::zeros_like(&point.1))
	}

	fn same(a: &Self::Point, b: &Self::Point) -> bool {
		X1::same(&a.0, &b.0) && X2::same(&a.1, &b.1)
	}

	fn copy(x: &Self::Point, y: &mut Self::Point) {
		X1::copy(&x.0, &mut y.0);
		X2::copy(&x.1, &mut y.1);
	}

	fn axpy(alpha: T, x: &Self::Point, y: &mut Self::Point) {
		X1::axpy(alpha, &x.0, &mut y.0);
		X2::axpy(alpha, &x.1, &mut y.1);
	}

	fn scale(alpha: T, y: &mut Self::Point) {
		X1::scale(alpha, &mut y.0);
		X2::scale(alpha, &mut y.1);
	}

	fn norm_squared(x: &Self::Point) -> T {
		X1::norm_squared(&x.0) + X2::norm_squared(&x.1)
	}
}
