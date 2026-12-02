//! Recording sessions.

use riemannopt_core::linalg::{
	LinAlgBackend, MatrixOps, MatrixView, RealScalar, VectorOps, VectorView,
};

use crate::backward::backward_pass;
use crate::forward::forward;
use crate::operation::{Binary, Elementwise, Operation, ShapeError};
use crate::pool::Pool;
use crate::tape::{Activity, Instruction};
use crate::var::{Broadcast, Kind, MVar, SVar, Shape, VVar, Var, Variable};

/// Records operations on scalars, vectors and matrices, then evaluates and
/// differentiates them.
///
/// Each operation appends an instruction to the session and returns a
/// variable for its result, whose shape is checked and known at once; the
/// values are computed on demand, when one is read or when an output is
/// differentiated. The values and adjoints live in arenas that
/// [`reset`](Self::reset) rewinds without freeing: recording and
/// differentiating the same operations again allocates nothing.
///
/// A session evaluates what it records. To evaluate a cost many times, a
/// [`Function`](crate::Function) records it once and replays it.
///
/// # Panics
///
/// The typed methods panic if the shapes of their operands are
/// incompatible, with the message of the [`ShapeError`];
/// [`apply`](Self::apply) returns it instead. A variable belongs to the
/// session that created it, since its last reset: any method panics on a
/// variable whose index is out of the range of this session.
pub struct AdSession<T: RealScalar, B: LinAlgBackend<T>> {
	pub(crate) instructions: Vec<Instruction>,
	pub(crate) activity: Activity,
	pub(crate) inputs: Vec<Var>,
	pub(crate) values: Pool<T, B>,
	pub(crate) adjoints: Pool<T, B>,
	/// The number of instructions evaluated.
	executed: usize,
	/// Whether the adjoints are those of the instructions recorded.
	differentiated: bool,
	/// Whether the inputs are placeholders, the session recording a
	/// function without evaluating it.
	tracing: bool,
}

impl<T: RealScalar, B: LinAlgBackend<T>> Default for AdSession<T, B> {
	fn default() -> Self {
		Self::new()
	}
}

impl<T: RealScalar, B: LinAlgBackend<T>> AdSession<T, B> {
	/// An empty session.
	#[must_use]
	pub const fn new() -> Self {
		Self {
			instructions: Vec::new(),
			activity: Activity::new(),
			inputs: Vec::new(),
			values: Pool::new(),
			adjoints: Pool::new(),
			executed: 0,
			differentiated: false,
			tracing: false,
		}
	}

	/// An empty session that records a function without evaluating it, to
	/// build a [`Function`](crate::Function): its inputs are placeholders,
	/// created by [`input`](Self::input), and only the values that do not
	/// depend on them can be read.
	#[must_use]
	pub const fn tracing() -> Self {
		let mut session = Self::new();
		session.tracing = true;
		session
	}

	/// Removes every recorded operation and variable, keeping the arenas
	/// for the next recording.
	pub fn reset(&mut self) {
		self.instructions.clear();
		self.activity.clear();
		self.inputs.clear();
		self.executed = 0;
		self.differentiated = false;
	}

	/// The number of instructions recorded.
	#[must_use]
	pub const fn instruction_count(&self) -> usize {
		self.instructions.len()
	}

	// ── Inputs and constants ─────────────────────────────────────────

	/// A new slot of `shape`, active or not.
	fn slot(&mut self, shape: Shape, active: bool) -> Var {
		let var = self.activity.push(shape.kind(), active);
		self.values.ensure(var, shape);
		self.differentiated = false;
		var
	}

	fn new_input(&mut self, shape: Shape) -> Var {
		let var = self.slot(shape, true);
		self.inputs.push(var);
		var
	}

	/// An input of the given shape, whose value is zero: the variables the
	/// outputs are differentiated with respect to.
	pub fn input(&mut self, shape: Shape) -> Var {
		let var = self.new_input(shape);
		self.values.zero(var);
		var
	}

	/// A scalar input of value `value`.
	pub fn input_scalar(&mut self, value: T) -> SVar {
		let var = SVar::from_var(self.new_input(Shape::Scalar));
		*self.values.scalar_mut(var) = value;
		var
	}

	/// A vector input, copied from `value`.
	pub fn input_vector(&mut self, value: &B::Vector) -> VVar {
		let var = VVar::from_var(self.new_input(Shape::Vector(value.len())));
		self.values.vector_mut(var).copy_from(value);
		var
	}

	/// A matrix input, copied from `value`.
	pub fn input_matrix(&mut self, value: &B::Matrix) -> MVar {
		let shape = Shape::Matrix(value.nrows(), value.ncols());
		let var = MVar::from_var(self.new_input(shape));
		self.values.matrix_mut(var).copy_from(value);
		var
	}

	/// A scalar constant.
	pub fn constant_scalar(&mut self, value: T) -> SVar {
		let var = SVar::from_var(self.slot(Shape::Scalar, false));
		*self.values.scalar_mut(var) = value;
		var
	}

	/// A vector constant, copied from `value`.
	pub fn constant_vector(&mut self, value: &B::Vector) -> VVar {
		let var = VVar::from_var(self.slot(Shape::Vector(value.len()), false));
		self.values.vector_mut(var).copy_from(value);
		var
	}

	/// A matrix constant, copied from `value`.
	pub fn constant_matrix(&mut self, value: &B::Matrix) -> MVar {
		let shape = Shape::Matrix(value.nrows(), value.ncols());
		let var = MVar::from_var(self.slot(shape, false));
		self.values.matrix_mut(var).copy_from(value);
		var
	}

	// ── Recording ────────────────────────────────────────────────────

	/// Panics unless `var` is a variable of this session.
	#[track_caller]
	fn check(&self, var: Var) {
		assert!(
			var.index() < self.activity.len(var.kind()),
			"{var:?} is not a variable of this session"
		);
	}

	/// Records `operation` on `operands`, and returns the variable of its
	/// result.
	///
	/// # Errors
	///
	/// A [`ShapeError`] if the operation does not apply to operands of
	/// these numbers, kinds or shapes; nothing is recorded then.
	#[track_caller]
	pub fn apply(&mut self, operation: Operation, operands: &[Var]) -> Result<Var, ShapeError> {
		if operands.len() != operation.arity() {
			return Err(ShapeError::Arity {
				operation,
				expected: operation.arity(),
				given: operands.len(),
			});
		}
		let mut shapes = [Shape::Scalar; 2];
		for (shape, &var) in shapes.iter_mut().zip(operands) {
			self.check(var);
			*shape = self.values.shape(var);
		}
		let out = operation.output_shape(&shapes[..operands.len()])?;
		let active = operands.iter().any(|&var| self.activity.is_active(var));
		let out = self.slot(out, active);
		self.instructions.push(Instruction {
			operation,
			operands: [operands[0], *operands.get(1).unwrap_or(&operands[0])],
			out,
		});
		Ok(out)
	}

	/// [`apply`](Self::apply) for typed operands and result.
	#[track_caller]
	fn record<V: Variable>(&mut self, operation: Operation, operands: &[Var]) -> V {
		match self.apply(operation, operands) {
			Ok(out) => V::from_var(out),
			Err(error) => panic!("{error}"),
		}
	}

	/// f(a), entry-wise.
	#[track_caller]
	pub fn elementwise<V: Variable>(&mut self, f: Elementwise, a: V) -> V {
		self.record(Operation::Elementwise(f), &[a.into()])
	}

	/// −a
	#[track_caller]
	pub fn neg<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Negative, a)
	}

	/// |a|, entry-wise; the derivative at 0 is taken as 0.
	#[track_caller]
	pub fn abs<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Absolute, a)
	}

	/// a², entry-wise.
	#[track_caller]
	pub fn square<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Square, a)
	}

	/// √a, entry-wise; differentiable for a > 0.
	#[track_caller]
	pub fn sqrt<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Sqrt, a)
	}

	/// eᵃ, entry-wise.
	#[track_caller]
	pub fn exp<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Exp, a)
	}

	/// eᵃ − 1, entry-wise, accurate near 0.
	#[track_caller]
	pub fn exp_m1<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Expm1, a)
	}

	/// ln a, entry-wise, for a > 0.
	#[track_caller]
	pub fn ln<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Log, a)
	}

	/// ln(1 + a), entry-wise, accurate near 0, for a > −1.
	#[track_caller]
	pub fn ln_1p<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Log1p, a)
	}

	/// sin a, entry-wise.
	#[track_caller]
	pub fn sin<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Sin, a)
	}

	/// cos a, entry-wise.
	#[track_caller]
	pub fn cos<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Cos, a)
	}

	/// tanh a, entry-wise.
	#[track_caller]
	pub fn tanh<V: Variable>(&mut self, a: V) -> V {
		self.elementwise(Elementwise::Tanh, a)
	}

	/// f(a, b), entry-wise: `a` and `b` have the same shape, or one is a
	/// scalar, broadcast to the shape of the other.
	#[track_caller]
	pub fn binary<A, C>(&mut self, f: Binary, a: A, b: C) -> A::Output
	where
		A: Broadcast<C>,
		C: Variable,
	{
		self.record(Operation::Binary(f), &[a.into(), b.into()])
	}

	/// a + b, entry-wise (see [`binary`](Self::binary)).
	#[track_caller]
	pub fn add<A: Broadcast<C>, C: Variable>(&mut self, a: A, b: C) -> A::Output {
		self.binary(Binary::Add, a, b)
	}

	/// a − b, entry-wise (see [`binary`](Self::binary)).
	#[track_caller]
	pub fn sub<A: Broadcast<C>, C: Variable>(&mut self, a: A, b: C) -> A::Output {
		self.binary(Binary::Subtract, a, b)
	}

	/// a · b, entry-wise (see [`binary`](Self::binary)): the scaling of an
	/// array by a scalar, or the Hadamard product of two arrays.
	#[track_caller]
	pub fn mul<A: Broadcast<C>, C: Variable>(&mut self, a: A, b: C) -> A::Output {
		self.binary(Binary::Multiply, a, b)
	}

	/// a / b, entry-wise (see [`binary`](Self::binary)).
	#[track_caller]
	pub fn div<A: Broadcast<C>, C: Variable>(&mut self, a: A, b: C) -> A::Output {
		self.binary(Binary::Divide, a, b)
	}

	/// aᵇ, entry-wise (see [`binary`](Self::binary)); differentiable in b
	/// for a > 0.
	#[track_caller]
	pub fn powf<A: Broadcast<C>, C: Variable>(&mut self, a: A, b: C) -> A::Output {
		self.binary(Binary::Power, a, b)
	}

	/// max(a, b), entry-wise (see [`binary`](Self::binary)).
	#[track_caller]
	pub fn max<A: Broadcast<C>, C: Variable>(&mut self, a: A, b: C) -> A::Output {
		self.binary(Binary::Maximum, a, b)
	}

	/// min(a, b), entry-wise (see [`binary`](Self::binary)).
	#[track_caller]
	pub fn min<A: Broadcast<C>, C: Variable>(&mut self, a: A, b: C) -> A::Output {
		self.binary(Binary::Minimum, a, b)
	}

	/// ln(eᵃ + eᵇ), entry-wise and without overflow (see
	/// [`binary`](Self::binary)); `ln_add_exp(0, a)` is the softplus of a.
	#[track_caller]
	pub fn ln_add_exp<A: Broadcast<C>, C: Variable>(&mut self, a: A, b: C) -> A::Output {
		self.binary(Binary::LogAddExp, a, b)
	}

	/// The sum of the entries.
	#[track_caller]
	pub fn sum<V: Variable>(&mut self, a: V) -> SVar {
		self.record(Operation::Sum, &[a.into()])
	}

	/// The sum of the products of the entries of `a` and `b`: aᵀb for
	/// vectors, tr(AᵀB) for matrices.
	#[track_caller]
	pub fn dot<V: Variable>(&mut self, a: V, b: V) -> SVar {
		self.record(Operation::Dot, &[a.into(), b.into()])
	}

	/// The Euclidean norm, Frobenius for matrices; its gradient is taken as
	/// 0 at 0.
	#[track_caller]
	pub fn norm<V: Variable>(&mut self, a: V) -> SVar {
		self.record(Operation::Norm, &[a.into()])
	}

	/// tr(A), for a square A.
	#[track_caller]
	pub fn trace(&mut self, a: MVar) -> SVar {
		self.record(Operation::Trace, &[a.into()])
	}

	/// Aᵀ
	#[track_caller]
	pub fn transpose(&mut self, a: MVar) -> MVar {
		self.record(Operation::Transpose, &[a.into()])
	}

	/// AB
	#[track_caller]
	pub fn matmul(&mut self, a: MVar, b: MVar) -> MVar {
		self.record(Operation::MatMul, &[a.into(), b.into()])
	}

	/// Ax
	#[track_caller]
	pub fn mat_vec(&mut self, a: MVar, x: VVar) -> VVar {
		self.record(Operation::MatVec, &[a.into(), x.into()])
	}

	/// Aᵀx
	#[track_caller]
	pub fn mat_t_vec(&mut self, a: MVar, x: VVar) -> VVar {
		self.record(Operation::MatTVec, &[a.into(), x.into()])
	}

	/// uvᵀ
	#[track_caller]
	pub fn outer(&mut self, u: VVar, v: VVar) -> MVar {
		self.record(Operation::Outer, &[u.into(), v.into()])
	}

	/// The entry `i` of a vector.
	#[track_caller]
	pub fn element(&mut self, a: VVar, i: usize) -> SVar {
		self.record(Operation::Element(i), &[a.into()])
	}

	/// The entry `(i, j)` of a matrix.
	#[track_caller]
	pub fn matrix_element(&mut self, a: MVar, i: usize, j: usize) -> SVar {
		self.record(Operation::MatrixElement(i, j), &[a.into()])
	}

	/// The column `j` of a matrix.
	#[track_caller]
	pub fn column(&mut self, a: MVar, j: usize) -> VVar {
		self.record(Operation::Column(j), &[a.into()])
	}

	/// The row `i` of a matrix, as a vector.
	#[track_caller]
	pub fn row(&mut self, a: MVar, i: usize) -> VVar {
		self.record(Operation::Row(i), &[a.into()])
	}

	/// The sums of the columns of a matrix, one entry per column.
	#[track_caller]
	pub fn column_sums(&mut self, a: MVar) -> VVar {
		self.record(Operation::ColumnSums, &[a.into()])
	}

	/// The sums of the rows of a matrix, one entry per row.
	#[track_caller]
	pub fn row_sums(&mut self, a: MVar) -> VVar {
		self.record(Operation::RowSums, &[a.into()])
	}

	// ── Evaluation ───────────────────────────────────────────────────

	/// The shape of the value of `var`.
	#[track_caller]
	pub fn shape(&self, var: impl Into<Var>) -> Shape {
		let var = var.into();
		self.check(var);
		self.values.shape(var)
	}

	/// Whether the value of `var` depends on an input.
	#[track_caller]
	pub fn is_active(&self, var: impl Into<Var>) -> bool {
		let var = var.into();
		self.check(var);
		self.activity.is_active(var)
	}

	/// Evaluates the instructions recorded since the last evaluation;
	/// tracing, only those that do not depend on an input.
	fn evaluate(&mut self) {
		for instruction in &self.instructions[self.executed..] {
			if !(self.tracing && self.activity.is_active(instruction.out)) {
				forward(&mut self.values, instruction);
			}
		}
		self.executed = self.instructions.len();
	}

	/// Panics if the value of `var` is unknown: tracing, the values that
	/// depend on an input are.
	#[track_caller]
	fn readable(&self, var: Var) {
		self.check(var);
		assert!(
			!(self.tracing && self.activity.is_active(var)),
			"a tracing session does not evaluate the values that depend on its inputs"
		);
	}

	/// The value of a scalar.
	///
	/// # Panics
	///
	/// In a [`tracing`](Self::tracing) session, if it depends on an input.
	#[track_caller]
	pub fn value(&mut self, v: SVar) -> T {
		self.readable(v.into());
		self.evaluate();
		self.values.scalar(v)
	}

	/// The value of a vector.
	///
	/// # Panics
	///
	/// In a [`tracing`](Self::tracing) session, if it depends on an input.
	#[track_caller]
	pub fn vector_value(&mut self, v: VVar) -> &B::Vector {
		self.readable(v.into());
		self.evaluate();
		self.values.vector(v)
	}

	/// The value of a matrix.
	///
	/// # Panics
	///
	/// In a [`tracing`](Self::tracing) session, if it depends on an input.
	#[track_caller]
	pub fn matrix_value(&mut self, v: MVar) -> &B::Matrix {
		self.readable(v.into());
		self.evaluate();
		self.values.matrix(v)
	}

	/// Differentiates `output`: the gradients of the active values are
	/// then available from [`gradient_scalar`](Self::gradient_scalar),
	/// [`gradient_vector`](Self::gradient_vector) and
	/// [`gradient_matrix`](Self::gradient_matrix).
	///
	/// # Panics
	///
	/// In a [`tracing`](Self::tracing) session.
	#[track_caller]
	pub fn backward(&mut self, output: SVar) {
		assert!(!self.tracing, "a tracing session does not differentiate");
		self.check(output.into());
		self.evaluate();
		for kind in [Kind::Scalar, Kind::Vector, Kind::Matrix] {
			for i in 0..self.activity.len(kind) {
				let var = Var::new(kind, u32::try_from(i).expect("fewer than 2³² slots"));
				self.adjoints.ensure(var, self.values.shape(var));
			}
		}
		backward_pass(
			&self.instructions,
			&self.activity,
			&self.values,
			&mut self.adjoints,
			output,
		);
		self.differentiated = true;
	}

	/// Panics unless the last output differentiated has a gradient with
	/// respect to `var`.
	#[track_caller]
	fn differentiable(&self, var: Var) {
		self.check(var);
		assert!(
			self.differentiated,
			"no output has been differentiated since the last recording"
		);
		assert!(
			self.activity.is_active(var),
			"{var:?} does not depend on an input: its gradient is zero"
		);
	}

	/// The gradient of the last output differentiated with respect to `v`.
	///
	/// # Panics
	///
	/// If no output has been differentiated since the last operation was
	/// recorded, or if `v` does not depend on an input.
	#[track_caller]
	pub fn gradient_scalar(&self, v: SVar) -> T {
		self.differentiable(v.into());
		self.adjoints.scalar(v)
	}

	/// The gradient of the last output differentiated with respect to `v`.
	///
	/// # Panics
	///
	/// As [`gradient_scalar`](Self::gradient_scalar).
	#[track_caller]
	pub fn gradient_vector(&self, v: VVar) -> &B::Vector {
		self.differentiable(v.into());
		self.adjoints.vector(v)
	}

	/// The gradient of the last output differentiated with respect to `v`.
	///
	/// # Panics
	///
	/// As [`gradient_scalar`](Self::gradient_scalar).
	#[track_caller]
	pub fn gradient_matrix(&self, v: MVar) -> &B::Matrix {
		self.differentiable(v.into());
		self.adjoints.matrix(v)
	}
}
