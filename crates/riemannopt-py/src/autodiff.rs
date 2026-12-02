//! The graphs of cost functions traced from Python.
//!
//! The tracer of `riemannopt._tracing` calls a cost function once and
//! records the operations it applies to its argument on a tracing
//! [`AdSession`] through a [`PyGraph`]; building the problem compiles the
//! recording into a [`Function`], which the solver evaluates and
//! differentiates without Python, without the GIL, and without allocating.
//!
//! The operations are those of `riemannopt-autodiff`, found by their names,
//! which are those of NumPy's universal functions where they have one.

use std::sync::atomic::{AtomicU64, Ordering};

use numpy::{AllowTypeChange, PyArrayLikeDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyFrozenSet, PyTuple};
use riemannopt_autodiff::{AdSession, AutoDiffProblem, Function, Operation, Shape, Var};

use crate::convert::{B, Mat64, Shape as PointShape, Vec64, value_error};
use crate::problem::PyProblem;

/// Identifies the graph a node belongs to.
static NEXT_GRAPH: AtomicU64 = AtomicU64::new(0);

/// The names of the operations a graph records by name, for the tracer.
pub(crate) fn operations(py: Python<'_>) -> PyResult<Bound<'_, PyFrozenSet>> {
	let names: Vec<&str> = Operation::named().map(Operation::name).collect();
	PyFrozenSet::new(py, names)
}

/// A value of a graph: its input, a constant, or the result of an
/// operation.
#[pyclass(name = "Node", module = "riemannopt._native", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PyNode {
	graph: u64,
	var: Var,
	shape: Shape,
}

#[pymethods]
impl PyNode {
	/// Shape of the value, as a NumPy shape.
	#[getter]
	fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
		match self.shape {
			Shape::Scalar => Ok(PyTuple::empty(py)),
			Shape::Vector(n) => PyTuple::new(py, [n]),
			Shape::Matrix(rows, cols) => PyTuple::new(py, [rows, cols]),
		}
	}

	fn __repr__(&self) -> String {
		format!("Node({:?}, shape={})", self.var, self.shape)
	}
}

/// The graph of a cost function, recorded by ``riemannopt._tracing``.
///
/// It has one input, created by ``input``, which the operations combine
/// with constants into the scalar cost passed to ``build_problem``. Shapes
/// are checked as operations are recorded.
#[pyclass(name = "Graph", module = "riemannopt._native")]
pub struct PyGraph {
	id: u64,
	/// The recording, until the problem is built.
	session: Option<AdSession<f64, B>>,
	input: Option<Var>,
}

impl PyGraph {
	fn session(&mut self) -> PyResult<&mut AdSession<f64, B>> {
		self.session
			.as_mut()
			.ok_or_else(|| value_error("the expression comes from a cost function already traced"))
	}

	fn node(&mut self, var: Var) -> PyResult<PyNode> {
		let shape = self.session()?.shape(var);
		Ok(PyNode {
			graph: self.id,
			var,
			shape,
		})
	}

	/// The variables of `nodes`, which must belong to this graph.
	fn vars(&self, nodes: &[PyNode]) -> PyResult<Vec<Var>> {
		nodes
			.iter()
			.map(|node| {
				if node.graph == self.id {
					Ok(node.var)
				} else {
					Err(value_error("the node belongs to another graph"))
				}
			})
			.collect()
	}

	fn record(&mut self, operation: Operation, operands: &[PyNode]) -> PyResult<PyNode> {
		let vars = self.vars(operands)?;
		let var = self
			.session()?
			.apply(operation, &vars)
			.map_err(|error| value_error(error.to_string()))?;
		self.node(var)
	}
}

#[pymethods]
impl PyGraph {
	#[new]
	fn new() -> Self {
		Self {
			id: NEXT_GRAPH.fetch_add(1, Ordering::Relaxed),
			session: Some(AdSession::tracing()),
			input: None,
		}
	}

	/// The variable of the cost function: a vector or matrix of `shape`.
	fn input(&mut self, shape: Vec<usize>) -> PyResult<PyNode> {
		if self.input.is_some() {
			return Err(value_error("the graph already has an input"));
		}
		let shape = match *shape.as_slice() {
			[n] if n > 0 => Shape::Vector(n),
			[rows, cols] if rows > 0 && cols > 0 => Shape::Matrix(rows, cols),
			_ => {
				return Err(value_error(format!(
					"the input is a non-empty vector or matrix, got shape {shape:?}"
				)));
			}
		};
		let var = self.session()?.input(shape);
		self.input = Some(var);
		self.node(var)
	}

	/// A constant, copied from `value`: a number, a vector or a matrix.
	fn constant(&mut self, value: PyArrayLikeDyn<'_, f64, AllowTypeChange>) -> PyResult<PyNode> {
		let view = value.as_array();
		let session = self.session()?;
		let var = match *value.shape() {
			[] => session.constant_scalar(view[[]]).into(),
			[n] => session
				.constant_vector(&Vec64::from_fn(n, |i| view[[i]]))
				.into(),
			[rows, cols] => session
				.constant_matrix(&Mat64::from_fn(rows, cols, |i, j| view[[i, j]]))
				.into(),
			ref shape => {
				return Err(value_error(format!(
					"constants have at most 2 dimensions, got shape {shape:?}"
				)));
			}
		};
		self.node(var)
	}

	/// The operation `name` applied to `operands`.
	///
	/// Raises:
	///     TypeError: If no operation has this name.
	///     ValueError: If the operation does not apply to operands of these
	///         numbers or shapes.
	#[pyo3(signature = (name, *operands))]
	fn apply(&mut self, name: &str, operands: Vec<PyNode>) -> PyResult<PyNode> {
		let operation = Operation::from_name(name)
			.ok_or_else(|| PyTypeError::new_err(format!("no operation is named {name:?}")))?;
		self.record(operation, &operands)
	}

	/// The entry `i` of a vector.
	fn element(&mut self, a: PyNode, i: usize) -> PyResult<PyNode> {
		self.record(Operation::Element(i), &[a])
	}

	/// The entry `(i, j)` of a matrix.
	fn matrix_element(&mut self, a: PyNode, i: usize, j: usize) -> PyResult<PyNode> {
		self.record(Operation::MatrixElement(i, j), &[a])
	}

	/// The column `j` of a matrix.
	fn column(&mut self, a: PyNode, j: usize) -> PyResult<PyNode> {
		self.record(Operation::Column(j), &[a])
	}

	/// The row `i` of a matrix.
	fn row(&mut self, a: PyNode, i: usize) -> PyResult<PyNode> {
		self.record(Operation::Row(i), &[a])
	}

	/// The problem of minimising `loss` over the input; `description` names
	/// it in error messages. The graph records nothing afterwards.
	fn build_problem(&mut self, loss: PyNode, description: String) -> PyResult<PyProblem> {
		let [loss] = self.vars(&[loss])?[..] else {
			unreachable!("one node")
		};
		let loss = loss
			.as_scalar()
			.ok_or_else(|| value_error("the loss must be a scalar"))?;
		let input = self
			.input
			.ok_or_else(|| value_error("the graph has no input"))?;
		let session = self.session.take().ok_or_else(|| {
			value_error("the expression comes from a cost function already traced")
		})?;
		let shape = session.shape(input);
		Ok(match (input, shape) {
			(Var::Vector(x), Shape::Vector(n)) => PyProblem::traced_vector(
				AutoDiffProblem::from_function(Function::new(session, x, loss)),
				PointShape::Vector(n),
				description,
			),
			(Var::Matrix(x), Shape::Matrix(rows, cols)) => PyProblem::traced_matrix(
				AutoDiffProblem::from_function(Function::new(session, x, loss)),
				PointShape::Matrix(rows, cols),
				description,
			),
			_ => unreachable!("inputs are vectors or matrices"),
		})
	}

	fn __repr__(&self) -> String {
		let instructions = self
			.session
			.as_ref()
			.map_or(0, AdSession::instruction_count);
		format!("Graph({instructions} instructions)")
	}
}
