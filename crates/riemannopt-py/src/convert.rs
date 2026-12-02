//! Conversions and checks at the `NumPy` boundary.
//!
//! A solve copies its initial point from `NumPy` once and its result back
//! once; the optimisation loop runs on Rust buffers without the GIL. Arrays
//! of any memory layout are accepted (C order, Fortran order or strided).
//!
//! Arguments are validated here and raise `ValueError` before any
//! computation starts: the Rust code downstream checks dimensions only with
//! debug assertions.

use std::fmt;

use numpy::ndarray::{ArrayView1, ArrayView2, Ix1, Ix2};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyString};
use riemannopt_core::linalg::{LinAlgBackend, MatrixOps, MatrixView, VectorOps};

pub type T = f64;
pub type B = riemannopt_core::linalg::DefaultBackend;
pub type Vec64 = <B as LinAlgBackend<T>>::Vector;
pub type Mat64 = <B as LinAlgBackend<T>>::Matrix;

/// A `ValueError` with the given message.
pub fn value_error(message: impl Into<String>) -> PyErr {
	PyValueError::new_err(message.into())
}

/// Python's `repr` of a float, such as `1e-06` or `-1.0`.
pub fn float_repr(py: Python<'_>, value: f64) -> PyResult<String> {
	Ok(PyFloat::new(py, value).repr()?.to_string())
}

/// Python's `repr` of a string, such as `'hager-zhang'`.
pub fn str_repr(py: Python<'_>, value: &str) -> PyResult<String> {
	Ok(PyString::new(py, value).repr()?.to_string())
}

/// Python's `repr` of an optional float: the float, or `None`.
pub fn optional_float_repr(py: Python<'_>, value: Option<f64>) -> PyResult<String> {
	value.map_or_else(|| Ok("None".to_owned()), |v| float_repr(py, v))
}

/// Shape of an array crossing the boundary, displayed in `NumPy` notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
	Vector(usize),
	Matrix(usize, usize),
}

impl Shape {
	/// Shape of an array with dimensions `dims`, if it is 1-D or 2-D.
	pub const fn of_array(dims: &[usize]) -> Option<Self> {
		match *dims {
			[n] => Some(Self::Vector(n)),
			[rows, cols] => Some(Self::Matrix(rows, cols)),
			_ => None,
		}
	}
}

impl fmt::Display for Shape {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Vector(n) => write!(f, "({n},)"),
			Self::Matrix(rows, cols) => write!(f, "({rows}, {cols})"),
		}
	}
}

/// Copies a vector into a new 1-D array.
pub fn vector_to_numpy(py: Python<'_>, vector: &Vec64) -> Py<PyAny> {
	PyArray1::from_slice(py, vector.as_slice())
		.into_any()
		.unbind()
}

/// Copies a matrix into a new 2-D array in C order.
pub fn matrix_to_numpy(py: Python<'_>, matrix: &Mat64) -> PyResult<Py<PyAny>> {
	let (rows, cols) = (matrix.nrows(), matrix.ncols());
	let mut data = Vec::with_capacity(rows * cols);
	for i in 0..rows {
		data.extend((0..cols).map(|j| MatrixView::get(matrix, i, j)));
	}
	let array = PyArray1::from_vec(py, data).reshape([rows, cols])?;
	Ok(array.into_any().unbind())
}

/// Copies an array that must be 1-D.
pub fn vector_from_numpy(array: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<Vec64> {
	let view = array
		.as_array()
		.into_dimensionality::<Ix1>()
		.map_err(|_| value_error("expected a 1-D array"))?;
	Ok(vector_from_view(view))
}

/// Copies an array that must be 2-D.
pub fn matrix_from_numpy(array: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<Mat64> {
	let view = array
		.as_array()
		.into_dimensionality::<Ix2>()
		.map_err(|_| value_error("expected a 2-D array"))?;
	Ok(matrix_from_view(view))
}

fn vector_from_view(view: ArrayView1<'_, f64>) -> Vec64 {
	view.as_slice().map_or_else(
		|| Vec64::from_fn(view.len(), |i| view[i]),
		Vec64::from_slice,
	)
}

/// One slice copy for Fortran order, element-wise otherwise.
fn matrix_from_view(view: ArrayView2<'_, f64>) -> Mat64 {
	let (rows, cols) = view.dim();
	view.t().as_slice().map_or_else(
		|| Mat64::from_fn(rows, cols, |i, j| view[[i, j]]),
		|columns| Mat64::from_column_slice(rows, cols, columns),
	)
}

/// Copies a 1-D array.
pub fn numpy_1d_to_col(array: &PyReadonlyArray1<'_, f64>) -> Vec64 {
	vector_from_view(array.as_array())
}

/// Copies a 2-D array.
pub fn numpy_2d_to_mat(array: &PyReadonlyArray2<'_, f64>) -> Mat64 {
	matrix_from_view(array.as_array())
}

/// The symmetric part ½(A + Aᵀ) of a square matrix, `name` naming the
/// argument in the error raised when `A` is not square.
pub fn symmetric_part(array: &PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<Mat64> {
	let view = array.as_array();
	let (rows, cols) = view.dim();
	if rows != cols || rows == 0 {
		return Err(value_error(format!(
			"{name} must be a non-empty square matrix, got shape {}",
			Shape::Matrix(rows, cols)
		)));
	}
	Ok(Mat64::from_fn(rows, cols, |i, j| {
		f64::midpoint(view[[i, j]], view[[j, i]])
	}))
}
