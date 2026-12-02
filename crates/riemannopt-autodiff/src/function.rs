//! Functions: recordings compiled once and replayed at every evaluation.

use std::fmt;

use riemannopt_core::linalg::{LinAlgBackend, RealScalar};

use crate::backward::backward_pass;
use crate::forward::forward;
use crate::input::Input;
use crate::pool::Pool;
use crate::session::AdSession;
use crate::tape::{Activity, Instruction};
use crate::var::{Kind, SVar, Var};

/// A scalar function of an input `X`, recorded once and evaluated or
/// differentiated any number of times.
///
/// Building a function compiles its recording:
///
/// - the values that do not depend on the input, constants and what is
///   computed from them alone, are computed once and kept;
/// - the instructions the output does not depend on are dropped.
///
/// An evaluation writes the point into the input and replays the remaining
/// instructions, all of which depend on the input, in a
/// [`FunctionWorkspace`]: constants are neither copied again nor
/// differentiated. A function is immutable and can be shared between
/// threads, each evaluating it in its own workspace; once a workspace
/// exists, evaluations allocate nothing.
///
/// ```
/// use riemannopt_autodiff::{Function, VVar};
/// use riemannopt_core::linalg::{DefaultBackend, Mat, MatrixOps, Vec, VectorOps};
///
/// // f(x) = xᵀAx, ∇f(x) = (A + Aᵀ)x.
/// let a = Mat::<f64>::from_fn(2, 2, |i, j| [[1.0, 2.0], [0.0, 3.0]][i][j]);
/// let x = Vec::<f64>::from_fn(2, |i| [1.0, -1.0][i]);
/// let f = Function::<f64, DefaultBackend, VVar>::record(&x, |s, x| {
///     let a = s.constant_matrix(&a);
///     let ax = s.mat_vec(a, x);
///     s.dot(x, ax)
/// });
///
/// let mut workspace = f.workspace();
/// let mut gradient = Vec::<f64>::zeros(2);
/// let value = f.value_and_gradient(&mut workspace, &x, &mut gradient);
/// assert_eq!(value, 2.0);
/// assert_eq!((gradient[0], gradient[1]), (0.0, -4.0));
/// ```
pub struct Function<T: RealScalar, B: LinAlgBackend<T>, X: Input<T, B>> {
	/// The instructions to replay, all with an active output.
	instructions: Vec<Instruction>,
	activity: Activity,
	/// The values of the constants, and slots for the others.
	template: Pool<T, B>,
	input: X,
	output: SVar,
}

/// The memory of the evaluations of a [`Function`].
pub struct FunctionWorkspace<T: RealScalar, B: LinAlgBackend<T>> {
	values: Pool<T, B>,
	adjoints: Pool<T, B>,
}

impl<T: RealScalar, B: LinAlgBackend<T>, X: Input<T, B>> Function<T, B, X> {
	/// The function `f` records, of inputs of the shape of `point`.
	///
	/// `f` is called once, on a [tracing](AdSession::tracing) session: it
	/// cannot read the values that depend on its input, nor branch on them.
	/// A cost that does is evaluated by an [`AdSession`] instead.
	pub fn record(point: &X::Point, f: impl FnOnce(&mut AdSession<T, B>, X) -> SVar) -> Self {
		let mut session = AdSession::tracing();
		let input = X::record(&mut session, point);
		let output = f(&mut session, input);
		Self::new(session, input, output)
	}

	/// The function of `input` that `session` computes as `output`.
	///
	/// # Panics
	///
	/// If `input` is not made of inputs of `session`, or `output` is not a
	/// variable of it.
	#[must_use]
	pub fn new(mut session: AdSession<T, B>, input: X, output: SVar) -> Self {
		input.visit(&mut |var| {
			assert!(
				session.inputs.contains(&var),
				"{var:?} is not an input of the session"
			);
		});
		assert!(
			(output.0 as usize) < session.activity.len(Kind::Scalar),
			"{output:?} is not a variable of the session"
		);
		let activity = &session.activity;

		// The values that do not depend on the input, computed once.
		for instruction in &session.instructions {
			if !activity.is_active(instruction.out) {
				forward(&mut session.values, instruction);
			}
		}

		// The slots the output depends on: the operands of the active
		// instructions it depends on, and the input.
		let mut needed = Slots::new(activity);
		needed.insert(output.into());
		for instruction in session.instructions.iter().rev() {
			if needed.contains(instruction.out) && activity.is_active(instruction.out) {
				for &operand in instruction.operands() {
					needed.insert(operand);
				}
			}
		}
		input.visit(&mut |var| needed.insert(var));

		// Kept slots, renumbered in their order, which keeps each output
		// after its operands.
		let renumbering = needed.renumbering();
		let rename = |var: Var| renumbering.rename(var);
		let mut kept_activity = Activity::new();
		for kind in [Kind::Scalar, Kind::Vector, Kind::Matrix] {
			for (i, &kept) in needed.arena(kind).iter().enumerate() {
				if kept {
					let var = Var::new(kind, index(i));
					kept_activity.push(kind, activity.is_active(var));
				}
			}
		}
		let instructions = session
			.instructions
			.iter()
			.filter(|instruction| {
				activity.is_active(instruction.out) && needed.contains(instruction.out)
			})
			.map(|instruction| Instruction {
				operation: instruction.operation,
				operands: instruction.operands.map(rename),
				out: rename(instruction.out),
			})
			.collect();
		let template = Pool {
			scalars: keep(session.values.scalars, needed.arena(Kind::Scalar)),
			vectors: keep(session.values.vectors, needed.arena(Kind::Vector)),
			matrices: keep(session.values.matrices, needed.arena(Kind::Matrix)),
		};
		Self {
			instructions,
			activity: kept_activity,
			template,
			input: input.remap(&rename),
			output: rename(output.into()).as_scalar().expect("a scalar output"),
		}
	}

	/// The number of instructions an evaluation replays.
	#[must_use]
	pub const fn instruction_count(&self) -> usize {
		self.instructions.len()
	}

	/// The memory to evaluate the function in.
	#[must_use]
	pub fn workspace(&self) -> FunctionWorkspace<T, B> {
		FunctionWorkspace {
			values: self.template.clone(),
			adjoints: self.template.clone(),
		}
	}

	/// f(x).
	pub fn value(&self, workspace: &mut FunctionWorkspace<T, B>, x: &X::Point) -> T {
		self.input.write(&mut workspace.values, x);
		for instruction in &self.instructions {
			forward(&mut workspace.values, instruction);
		}
		workspace.values.scalar(self.output)
	}

	/// f(x), and ∇f(x) written into `gradient`.
	pub fn value_and_gradient(
		&self,
		workspace: &mut FunctionWorkspace<T, B>,
		x: &X::Point,
		gradient: &mut X::Point,
	) -> T {
		let value = self.value(workspace, x);
		backward_pass(
			&self.instructions,
			&self.activity,
			&workspace.values,
			&mut workspace.adjoints,
			self.output,
		);
		self.input.read(&workspace.adjoints, gradient);
		value
	}
}

impl<T: RealScalar, B: LinAlgBackend<T>, X: Input<T, B>> fmt::Debug for Function<T, B, X> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("Function")
			.field("input", &self.input)
			.field("instructions", &self.instructions.len())
			.finish_non_exhaustive()
	}
}

fn index(i: usize) -> u32 {
	u32::try_from(i).expect("fewer than 2³² slots")
}

/// The elements of `arena` whose flag is set, in order.
fn keep<E>(arena: Vec<E>, flags: &[bool]) -> Vec<E> {
	arena
		.into_iter()
		.zip(flags)
		.filter_map(|(element, &kept)| kept.then_some(element))
		.collect()
}

/// A set of slots of a recording.
struct Slots {
	scalars: Vec<bool>,
	vectors: Vec<bool>,
	matrices: Vec<bool>,
}

impl Slots {
	fn new(activity: &Activity) -> Self {
		Self {
			scalars: vec![false; activity.len(Kind::Scalar)],
			vectors: vec![false; activity.len(Kind::Vector)],
			matrices: vec![false; activity.len(Kind::Matrix)],
		}
	}

	fn arena(&self, kind: Kind) -> &[bool] {
		match kind {
			Kind::Scalar => &self.scalars,
			Kind::Vector => &self.vectors,
			Kind::Matrix => &self.matrices,
		}
	}

	fn insert(&mut self, var: Var) {
		let arena = match var.kind() {
			Kind::Scalar => &mut self.scalars,
			Kind::Vector => &mut self.vectors,
			Kind::Matrix => &mut self.matrices,
		};
		arena[var.index()] = true;
	}

	fn contains(&self, var: Var) -> bool {
		self.arena(var.kind())[var.index()]
	}

	/// The new index of each slot of the set: its rank in its arena.
	fn renumbering(&self) -> Renumbering {
		let ranks = |flags: &[bool]| {
			let mut next = 0;
			flags
				.iter()
				.map(|&kept| {
					let rank = next;
					next += u32::from(kept);
					rank
				})
				.collect()
		};
		Renumbering {
			scalars: ranks(&self.scalars),
			vectors: ranks(&self.vectors),
			matrices: ranks(&self.matrices),
		}
	}
}

/// The new indices of the slots kept by a compilation.
struct Renumbering {
	scalars: Vec<u32>,
	vectors: Vec<u32>,
	matrices: Vec<u32>,
}

impl Renumbering {
	fn rename(&self, var: Var) -> Var {
		let ranks = match var.kind() {
			Kind::Scalar => &self.scalars,
			Kind::Vector => &self.vectors,
			Kind::Matrix => &self.matrices,
		};
		Var::new(var.kind(), ranks[var.index()])
	}
}
