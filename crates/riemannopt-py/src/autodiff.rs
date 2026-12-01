//! Cost functions recorded from Python and differentiated in Rust.
//!
//! An [`PyAdSession`] records the operations called on it into a graph,
//! checking operand shapes as it goes. Building a problem compiles the part
//! of the graph the loss depends on; every evaluation of the cost then
//! replays it on the problem's [`AdSession`], without Python, without the
//! GIL and without allocation once the session's arenas are warm.

use std::sync::atomic::{AtomicU64, Ordering};

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use riemannopt_autodiff::{AdSession, MVar, SVar, VVar};
use riemannopt_core::linalg::{MatrixView, VectorView};

use crate::convert::{B, Mat64, Shape, Vec64, numpy_1d_to_col, numpy_2d_to_mat, value_error};
use crate::problem::PyProblem;

// ════════════════════════════════════════════════════════════════════════
//  Variable handles
// ════════════════════════════════════════════════════════════════════════

/// Identifies the session a variable belongs to.
static NEXT_SESSION: AtomicU64 = AtomicU64::new(0);

/// A scalar node of an `AdSession` graph.
#[pyclass(name = "ScalarVar", module = "riemannopt", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct ScalarVar {
	session: u64,
	node: u32,
}

/// A vector node of an `AdSession` graph.
#[pyclass(name = "VectorVar", module = "riemannopt", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct VectorVar {
	session: u64,
	node: u32,
	len: usize,
}

/// A matrix node of an `AdSession` graph.
#[pyclass(name = "MatrixVar", module = "riemannopt", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct MatrixVar {
	session: u64,
	node: u32,
	rows: usize,
	cols: usize,
}

#[pymethods]
impl ScalarVar {
	/// Shape of the value, `()`.
	#[getter]
	fn shape<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
		PyTuple::empty(py)
	}

	fn __repr__(&self) -> String {
		format!("ScalarVar(node={})", self.node)
	}
}

#[pymethods]
impl VectorVar {
	/// Shape of the value, `(n,)`.
	#[getter]
	const fn shape(&self) -> (usize,) {
		(self.len,)
	}

	fn __repr__(&self) -> String {
		format!("VectorVar(node={}, shape=({},))", self.node, self.len)
	}
}

#[pymethods]
impl MatrixVar {
	/// Shape of the value, `(rows, cols)`.
	#[getter]
	const fn shape(&self) -> (usize, usize) {
		(self.rows, self.cols)
	}

	fn __repr__(&self) -> String {
		format!(
			"MatrixVar(node={}, shape=({}, {}))",
			self.node, self.rows, self.cols
		)
	}
}

// ════════════════════════════════════════════════════════════════════════
//  Graph
// ════════════════════════════════════════════════════════════════════════

/// Operation of a node. Operands are earlier nodes, except for constants
/// whose first argument indexes the constant tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
	Input,
	ConstScalar,
	ConstVector,
	ConstMatrix,
	AddS,
	SubS,
	MulS,
	DivS,
	PowS,
	NegS,
	ExpS,
	LogS,
	SqrtS,
	SinS,
	CosS,
	AbsS,
	AddV,
	SubV,
	ComponentMulV,
	NegV,
	ScaleV,
	Dot,
	NormV,
	NormSqV,
	SumV,
	AddM,
	SubM,
	NegM,
	ScaleM,
	MatMul,
	MatVec,
	TransposeM,
	TraceM,
	FrobDot,
	LinearLayer,
	QuadForm,
}

impl Op {
	/// Number of node operands.
	const fn arity(self) -> usize {
		match self {
			Self::Input | Self::ConstScalar | Self::ConstVector | Self::ConstMatrix => 0,
			Self::NegS
			| Self::ExpS
			| Self::LogS
			| Self::SqrtS
			| Self::SinS
			| Self::CosS
			| Self::AbsS
			| Self::NegV
			| Self::NormV
			| Self::NormSqV
			| Self::SumV
			| Self::NegM
			| Self::TransposeM
			| Self::TraceM => 1,
			Self::LinearLayer => 3,
			_ => 2,
		}
	}
}

#[derive(Debug, Clone, Copy)]
struct Node {
	op: Op,
	args: [u32; 3],
}

impl Node {
	fn operands(&self) -> &[u32] {
		&self.args[..self.op.arity()]
	}
}

/// Recorded operations, in topological order, and their constants.
#[derive(Clone, Default)]
struct Graph {
	nodes: Vec<Node>,
	scalars: Vec<f64>,
	vectors: Vec<Vec64>,
	matrices: Vec<Mat64>,
	/// The input node and its shape.
	input: Option<(u32, Shape)>,
}

/// A session variable of any kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Var {
	S(SVar),
	V(VVar),
	M(MVar),
}

// Operand kinds are checked when the graph is recorded.
impl Var {
	fn scalar(self) -> SVar {
		match self {
			Self::S(v) => v,
			_ => unreachable!("operand kinds are checked at recording"),
		}
	}

	fn vector(self) -> VVar {
		match self {
			Self::V(v) => v,
			_ => unreachable!("operand kinds are checked at recording"),
		}
	}

	fn matrix(self) -> MVar {
		match self {
			Self::M(v) => v,
			_ => unreachable!("operand kinds are checked at recording"),
		}
	}
}

/// The part of a graph a loss depends on, ready to be replayed.
pub(crate) struct CompiledGraph {
	graph: Graph,
	/// Session variable of every node. A session hands out variables in
	/// the order of the calls made on it since its last reset, so the
	/// replay that follows the input of the problem always produces these.
	vars: Vec<Var>,
	loss: SVar,
	input: Shape,
}

impl CompiledGraph {
	/// Keeps the nodes the loss depends on (and the input), renumbered, and
	/// fixes their session variables by a first replay.
	fn new(graph: &Graph, loss: u32) -> PyResult<Self> {
		let (input, shape) = graph.input.ok_or_else(|| {
			value_error("the session has no input: call input_vector or input_matrix")
		})?;
		let mut needed = vec![false; graph.nodes.len()];
		needed[loss as usize] = true;
		for node in (0..=loss as usize).rev() {
			if needed[node] {
				for &operand in graph.nodes[node].operands() {
					needed[operand as usize] = true;
				}
			}
		}
		if !needed[input as usize] {
			return Err(value_error("the loss does not depend on the input"));
		}

		let mut index = vec![0_u32; graph.nodes.len()];
		let mut nodes = Vec::new();
		for (old, node) in graph.nodes.iter().enumerate() {
			if needed[old] {
				index[old] = u32::try_from(nodes.len()).expect("fewer nodes than recorded");
				let mut renumbered = *node;
				for k in 0..node.op.arity() {
					renumbered.args[k] = index[node.args[k] as usize];
				}
				nodes.push(renumbered);
			}
		}
		let graph = Graph {
			nodes,
			scalars: graph.scalars.clone(),
			vectors: graph.vectors.clone(),
			matrices: graph.matrices.clone(),
			input: None,
		};

		let mut session = AdSession::<f64, B>::new();
		let input = match shape {
			Shape::Vector(n) => Var::V(session.input_vector(&Vec64::zeros(n))),
			Shape::Matrix(rows, cols) => Var::M(session.input_matrix(&Mat64::zeros(rows, cols))),
			Shape::Scalar => unreachable!("inputs are vectors or matrices"),
		};
		let mut vars = Vec::with_capacity(graph.nodes.len());
		for node in &graph.nodes {
			let var = graph.eval(node, &vars, &mut session, input);
			vars.push(var);
		}
		let loss = vars[index[loss as usize] as usize].scalar();
		Ok(Self {
			graph,
			vars,
			loss,
			input: shape,
		})
	}

	/// Shape of the input.
	pub(crate) const fn input_shape(&self) -> Shape {
		self.input
	}

	/// Replays the graph on `session`, freshly reset with `input` as its
	/// first variable, and returns the loss.
	fn replay(&self, session: &mut AdSession<f64, B>, input: Var) -> SVar {
		for (node, &expected) in self.graph.nodes.iter().zip(&self.vars) {
			let var = self.graph.eval(node, &self.vars, session, input);
			debug_assert_eq!(var, expected, "replay diverged from compilation");
		}
		self.loss
	}

	pub(crate) fn replay_vector(&self, session: &mut AdSession<f64, B>, input: VVar) -> SVar {
		self.replay(session, Var::V(input))
	}

	pub(crate) fn replay_matrix(&self, session: &mut AdSession<f64, B>, input: MVar) -> SVar {
		self.replay(session, Var::M(input))
	}
}

impl Graph {
	/// Evaluates `node` on `session`, its operands being given by `vars`.
	fn eval(&self, node: &Node, vars: &[Var], session: &mut AdSession<f64, B>, input: Var) -> Var {
		let [a, b, c] = node.args;
		let s = |k: u32| vars[k as usize].scalar();
		let v = |k: u32| vars[k as usize].vector();
		let m = |k: u32| vars[k as usize].matrix();
		match node.op {
			Op::Input => input,
			Op::ConstScalar => Var::S(session.constant_scalar(self.scalars[a as usize])),
			Op::ConstVector => Var::V(session.constant_vector(&self.vectors[a as usize])),
			Op::ConstMatrix => Var::M(session.constant_matrix(&self.matrices[a as usize])),
			Op::AddS => Var::S(session.add_s(s(a), s(b))),
			Op::SubS => Var::S(session.sub_s(s(a), s(b))),
			Op::MulS => Var::S(session.mul_s(s(a), s(b))),
			Op::DivS => Var::S(session.div_s(s(a), s(b))),
			Op::PowS => Var::S(session.pow_s(s(a), s(b))),
			Op::NegS => Var::S(session.neg_s(s(a))),
			Op::ExpS => Var::S(session.exp_s(s(a))),
			Op::LogS => Var::S(session.log_s(s(a))),
			Op::SqrtS => Var::S(session.sqrt_s(s(a))),
			Op::SinS => Var::S(session.sin_s(s(a))),
			Op::CosS => Var::S(session.cos_s(s(a))),
			Op::AbsS => Var::S(session.abs_s(s(a))),
			Op::AddV => Var::V(session.add_v(v(a), v(b))),
			Op::SubV => Var::V(session.sub_v(v(a), v(b))),
			Op::ComponentMulV => Var::V(session.component_mul_v(v(a), v(b))),
			Op::NegV => Var::V(session.neg_v(v(a))),
			Op::ScaleV => Var::V(session.scale_v(s(a), v(b))),
			Op::Dot => Var::S(session.dot(v(a), v(b))),
			Op::NormV => Var::S(session.norm_v(v(a))),
			Op::NormSqV => Var::S(session.norm_sq_v(v(a))),
			Op::SumV => Var::S(session.sum_v(v(a))),
			Op::AddM => Var::M(session.add_m(m(a), m(b))),
			Op::SubM => Var::M(session.sub_m(m(a), m(b))),
			Op::NegM => Var::M(session.neg_m(m(a))),
			Op::ScaleM => Var::M(session.scale_m(s(a), m(b))),
			Op::MatMul => Var::M(session.mat_mul(m(a), m(b))),
			Op::MatVec => Var::V(session.mat_vec(m(a), v(b))),
			Op::TransposeM => Var::M(session.transpose_m(m(a))),
			Op::TraceM => Var::S(session.trace_m(m(a))),
			Op::FrobDot => Var::S(session.frob_dot(m(a), m(b))),
			Op::LinearLayer => Var::V(session.linear_layer(m(a), v(b), v(c))),
			Op::QuadForm => Var::S(session.quad_form(v(a), m(b))),
		}
	}
}

// ════════════════════════════════════════════════════════════════════════
//  Python-facing session
// ════════════════════════════════════════════════════════════════════════

/// Records a cost function from operations on variables.
///
/// Create one input with ``input_vector`` or ``input_matrix``, combine it
/// with constants, then pass the scalar loss to ``build_vector_problem`` or
/// ``build_matrix_problem``. Shapes are checked as operations are recorded.
#[pyclass(name = "AdSession", module = "riemannopt")]
pub struct PyAdSession {
	id: u64,
	graph: Graph,
}

fn mismatch(op: &str, a: Shape, b: Shape) -> PyErr {
	value_error(format!("{op}: incompatible shapes {a} and {b}"))
}

impl PyAdSession {
	/// Checks that a variable comes from this session.
	fn own(&self, session: u64) -> PyResult<()> {
		if session == self.id {
			Ok(())
		} else {
			Err(value_error("the variable belongs to another AdSession"))
		}
	}

	fn push(&mut self, op: Op, args: [u32; 3]) -> PyResult<u32> {
		let node = u32::try_from(self.graph.nodes.len())
			.map_err(|_| value_error("the graph exceeds 2³² nodes"))?;
		self.graph.nodes.push(Node { op, args });
		Ok(node)
	}

	fn scalar(&mut self, op: Op, args: [u32; 3]) -> PyResult<ScalarVar> {
		let node = self.push(op, args)?;
		Ok(ScalarVar {
			session: self.id,
			node,
		})
	}

	fn vector(&mut self, op: Op, args: [u32; 3], len: usize) -> PyResult<VectorVar> {
		let node = self.push(op, args)?;
		Ok(VectorVar {
			session: self.id,
			node,
			len,
		})
	}

	fn matrix(&mut self, op: Op, args: [u32; 3], rows: usize, cols: usize) -> PyResult<MatrixVar> {
		let node = self.push(op, args)?;
		Ok(MatrixVar {
			session: self.id,
			node,
			rows,
			cols,
		})
	}

	fn scalar_unary(&mut self, op: Op, a: ScalarVar) -> PyResult<ScalarVar> {
		self.own(a.session)?;
		self.scalar(op, [a.node, 0, 0])
	}

	fn scalar_binary(&mut self, op: Op, a: ScalarVar, b: ScalarVar) -> PyResult<ScalarVar> {
		self.own(a.session)?;
		self.own(b.session)?;
		self.scalar(op, [a.node, b.node, 0])
	}

	/// Checks two vectors of the same length.
	fn same_len(&self, name: &str, a: VectorVar, b: VectorVar) -> PyResult<[u32; 3]> {
		self.own(a.session)?;
		self.own(b.session)?;
		if a.len != b.len {
			return Err(mismatch(name, Shape::Vector(a.len), Shape::Vector(b.len)));
		}
		Ok([a.node, b.node, 0])
	}

	/// Checks two matrices of the same shape.
	fn same_shape(&self, name: &str, a: MatrixVar, b: MatrixVar) -> PyResult<[u32; 3]> {
		self.own(a.session)?;
		self.own(b.session)?;
		if (a.rows, a.cols) != (b.rows, b.cols) {
			return Err(mismatch(
				name,
				Shape::Matrix(a.rows, a.cols),
				Shape::Matrix(b.rows, b.cols),
			));
		}
		Ok([a.node, b.node, 0])
	}

	fn input(&mut self, shape: Shape) -> PyResult<u32> {
		if let Some((_, existing)) = self.graph.input {
			return Err(value_error(format!(
				"the session already has an input, of shape {existing}"
			)));
		}
		let node = self.push(Op::Input, [0; 3])?;
		self.graph.input = Some((node, shape));
		Ok(node)
	}

	fn compile(&self, loss: ScalarVar) -> PyResult<CompiledGraph> {
		self.own(loss.session)?;
		CompiledGraph::new(&self.graph, loss.node)
	}
}

#[pymethods]
impl PyAdSession {
	#[new]
	fn new() -> Self {
		Self {
			id: NEXT_SESSION.fetch_add(1, Ordering::Relaxed),
			graph: Graph::default(),
		}
	}

	// ── Input and constants ─────────────────────────────────────────

	/// The variable of a problem whose points are vectors of length `n`.
	fn input_vector(&mut self, n: usize) -> PyResult<VectorVar> {
		if n == 0 {
			return Err(value_error("the input must have at least one entry"));
		}
		let node = self.input(Shape::Vector(n))?;
		Ok(VectorVar {
			session: self.id,
			node,
			len: n,
		})
	}

	/// The variable of a problem whose points are `rows`×`cols` matrices.
	fn input_matrix(&mut self, rows: usize, cols: usize) -> PyResult<MatrixVar> {
		if rows == 0 || cols == 0 {
			return Err(value_error("the input must have at least one entry"));
		}
		let node = self.input(Shape::Matrix(rows, cols))?;
		Ok(MatrixVar {
			session: self.id,
			node,
			rows,
			cols,
		})
	}

	fn constant_scalar(&mut self, value: f64) -> PyResult<ScalarVar> {
		let index = self.graph.scalars.len();
		self.graph.scalars.push(value);
		self.scalar(Op::ConstScalar, [constant_index(index)?, 0, 0])
	}

	/// A constant vector, copied from `data`.
	fn constant_vector(&mut self, data: PyReadonlyArray1<'_, f64>) -> PyResult<VectorVar> {
		let vector = numpy_1d_to_col(&data);
		let len = VectorView::len(&vector);
		let index = self.graph.vectors.len();
		self.graph.vectors.push(vector);
		self.vector(Op::ConstVector, [constant_index(index)?, 0, 0], len)
	}

	/// A constant matrix, copied from `data`.
	fn constant_matrix(&mut self, data: PyReadonlyArray2<'_, f64>) -> PyResult<MatrixVar> {
		let matrix = numpy_2d_to_mat(&data);
		let (rows, cols) = (MatrixView::nrows(&matrix), MatrixView::ncols(&matrix));
		let index = self.graph.matrices.len();
		self.graph.matrices.push(matrix);
		self.matrix(Op::ConstMatrix, [constant_index(index)?, 0, 0], rows, cols)
	}

	// ── Scalars ──────────────────────────────────────────────────────

	/// a + b
	fn add_s(&mut self, a: ScalarVar, b: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_binary(Op::AddS, a, b)
	}
	/// a − b
	fn sub_s(&mut self, a: ScalarVar, b: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_binary(Op::SubS, a, b)
	}
	/// a · b
	fn mul_s(&mut self, a: ScalarVar, b: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_binary(Op::MulS, a, b)
	}
	/// a / b
	fn div_s(&mut self, a: ScalarVar, b: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_binary(Op::DivS, a, b)
	}
	/// a ** b
	fn pow_s(&mut self, a: ScalarVar, b: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_binary(Op::PowS, a, b)
	}
	/// −a
	fn neg_s(&mut self, a: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_unary(Op::NegS, a)
	}
	/// exp(a)
	fn exp_s(&mut self, a: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_unary(Op::ExpS, a)
	}
	/// ln(a)
	fn log_s(&mut self, a: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_unary(Op::LogS, a)
	}
	/// √a
	fn sqrt_s(&mut self, a: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_unary(Op::SqrtS, a)
	}
	/// sin(a)
	fn sin_s(&mut self, a: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_unary(Op::SinS, a)
	}
	/// cos(a)
	fn cos_s(&mut self, a: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_unary(Op::CosS, a)
	}
	/// |a|
	fn abs_s(&mut self, a: ScalarVar) -> PyResult<ScalarVar> {
		self.scalar_unary(Op::AbsS, a)
	}

	// ── Vectors ──────────────────────────────────────────────────────

	/// a + b
	fn add_v(&mut self, a: VectorVar, b: VectorVar) -> PyResult<VectorVar> {
		let args = self.same_len("add_v", a, b)?;
		self.vector(Op::AddV, args, a.len)
	}
	/// a − b
	fn sub_v(&mut self, a: VectorVar, b: VectorVar) -> PyResult<VectorVar> {
		let args = self.same_len("sub_v", a, b)?;
		self.vector(Op::SubV, args, a.len)
	}
	/// Entry-wise product a ⊙ b.
	fn component_mul_v(&mut self, a: VectorVar, b: VectorVar) -> PyResult<VectorVar> {
		let args = self.same_len("component_mul_v", a, b)?;
		self.vector(Op::ComponentMulV, args, a.len)
	}
	/// −a
	fn neg_v(&mut self, a: VectorVar) -> PyResult<VectorVar> {
		self.own(a.session)?;
		self.vector(Op::NegV, [a.node, 0, 0], a.len)
	}
	/// s · v
	fn scale_v(&mut self, s: ScalarVar, v: VectorVar) -> PyResult<VectorVar> {
		self.own(s.session)?;
		self.own(v.session)?;
		self.vector(Op::ScaleV, [s.node, v.node, 0], v.len)
	}
	/// aᵀb
	fn dot(&mut self, a: VectorVar, b: VectorVar) -> PyResult<ScalarVar> {
		let args = self.same_len("dot", a, b)?;
		self.scalar(Op::Dot, args)
	}
	/// ‖v‖ (its gradient is undefined at 0, where it is taken as 0).
	fn norm_v(&mut self, v: VectorVar) -> PyResult<ScalarVar> {
		self.own(v.session)?;
		self.scalar(Op::NormV, [v.node, 0, 0])
	}
	/// ‖v‖²
	fn norm_sq_v(&mut self, v: VectorVar) -> PyResult<ScalarVar> {
		self.own(v.session)?;
		self.scalar(Op::NormSqV, [v.node, 0, 0])
	}
	/// Σᵢ vᵢ
	fn sum_v(&mut self, v: VectorVar) -> PyResult<ScalarVar> {
		self.own(v.session)?;
		self.scalar(Op::SumV, [v.node, 0, 0])
	}

	// ── Matrices ─────────────────────────────────────────────────────

	/// A + B
	fn add_m(&mut self, a: MatrixVar, b: MatrixVar) -> PyResult<MatrixVar> {
		let args = self.same_shape("add_m", a, b)?;
		self.matrix(Op::AddM, args, a.rows, a.cols)
	}
	/// A − B
	fn sub_m(&mut self, a: MatrixVar, b: MatrixVar) -> PyResult<MatrixVar> {
		let args = self.same_shape("sub_m", a, b)?;
		self.matrix(Op::SubM, args, a.rows, a.cols)
	}
	/// −A
	fn neg_m(&mut self, a: MatrixVar) -> PyResult<MatrixVar> {
		self.own(a.session)?;
		self.matrix(Op::NegM, [a.node, 0, 0], a.rows, a.cols)
	}
	/// s · M
	fn scale_m(&mut self, s: ScalarVar, m: MatrixVar) -> PyResult<MatrixVar> {
		self.own(s.session)?;
		self.own(m.session)?;
		self.matrix(Op::ScaleM, [s.node, m.node, 0], m.rows, m.cols)
	}
	/// A B
	fn mat_mul(&mut self, a: MatrixVar, b: MatrixVar) -> PyResult<MatrixVar> {
		self.own(a.session)?;
		self.own(b.session)?;
		if a.cols != b.rows {
			return Err(mismatch(
				"mat_mul",
				Shape::Matrix(a.rows, a.cols),
				Shape::Matrix(b.rows, b.cols),
			));
		}
		self.matrix(Op::MatMul, [a.node, b.node, 0], a.rows, b.cols)
	}
	/// M v
	fn mat_vec(&mut self, m: MatrixVar, v: VectorVar) -> PyResult<VectorVar> {
		self.own(m.session)?;
		self.own(v.session)?;
		if m.cols != v.len {
			return Err(mismatch(
				"mat_vec",
				Shape::Matrix(m.rows, m.cols),
				Shape::Vector(v.len),
			));
		}
		self.vector(Op::MatVec, [m.node, v.node, 0], m.rows)
	}
	/// Aᵀ
	fn transpose_m(&mut self, a: MatrixVar) -> PyResult<MatrixVar> {
		self.own(a.session)?;
		self.matrix(Op::TransposeM, [a.node, 0, 0], a.cols, a.rows)
	}
	/// tr(M), for a square M.
	fn trace_m(&mut self, m: MatrixVar) -> PyResult<ScalarVar> {
		self.own(m.session)?;
		if m.rows != m.cols {
			return Err(value_error(format!(
				"trace_m: the matrix must be square, got shape {}",
				Shape::Matrix(m.rows, m.cols)
			)));
		}
		self.scalar(Op::TraceM, [m.node, 0, 0])
	}
	/// ⟨A, B⟩ = tr(AᵀB)
	fn frob_dot(&mut self, a: MatrixVar, b: MatrixVar) -> PyResult<ScalarVar> {
		let args = self.same_shape("frob_dot", a, b)?;
		self.scalar(Op::FrobDot, args)
	}

	// ── Fused operations ─────────────────────────────────────────────

	/// A x + b
	fn linear_layer(&mut self, a: MatrixVar, x: VectorVar, b: VectorVar) -> PyResult<VectorVar> {
		self.own(a.session)?;
		self.own(x.session)?;
		self.own(b.session)?;
		if a.cols != x.len {
			return Err(mismatch(
				"linear_layer",
				Shape::Matrix(a.rows, a.cols),
				Shape::Vector(x.len),
			));
		}
		if a.rows != b.len {
			return Err(mismatch(
				"linear_layer",
				Shape::Matrix(a.rows, a.cols),
				Shape::Vector(b.len),
			));
		}
		self.vector(Op::LinearLayer, [a.node, x.node, b.node], a.rows)
	}
	/// xᵀ A x, for a square A.
	fn quad_form(&mut self, x: VectorVar, a: MatrixVar) -> PyResult<ScalarVar> {
		self.own(x.session)?;
		self.own(a.session)?;
		if (a.rows, a.cols) != (x.len, x.len) {
			return Err(mismatch(
				"quad_form",
				Shape::Vector(x.len),
				Shape::Matrix(a.rows, a.cols),
			));
		}
		self.scalar(Op::QuadForm, [x.node, a.node, 0])
	}

	// ── Problems ─────────────────────────────────────────────────────

	/// The problem of minimising `loss` over a vector input.
	fn build_vector_problem(&self, loss: ScalarVar) -> PyResult<PyProblem> {
		let graph = self.compile(loss)?;
		match graph.input_shape() {
			Shape::Vector(_) => Ok(PyProblem::autodiff_vector(graph)),
			shape => Err(value_error(format!(
				"the input has shape {shape}: use build_matrix_problem"
			))),
		}
	}

	/// The problem of minimising `loss` over a matrix input.
	fn build_matrix_problem(&self, loss: ScalarVar) -> PyResult<PyProblem> {
		let graph = self.compile(loss)?;
		match graph.input_shape() {
			Shape::Matrix(..) => Ok(PyProblem::autodiff_matrix(graph)),
			shape => Err(value_error(format!(
				"the input has shape {shape}: use build_vector_problem"
			))),
		}
	}

	fn __repr__(&self) -> String {
		let input = self.graph.input.map_or_else(
			|| "no input".to_owned(),
			|(_, shape)| format!("input {shape}"),
		);
		format!("AdSession({} nodes, {input})", self.graph.nodes.len())
	}
}

fn constant_index(index: usize) -> PyResult<u32> {
	u32::try_from(index).map_err(|_| value_error("too many constants"))
}
