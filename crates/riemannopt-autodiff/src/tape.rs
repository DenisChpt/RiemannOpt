//! The tape: the instructions of a recording, and which values they make
//! depend on the inputs.

use crate::operation::Operation;
use crate::var::{Kind, Var};

/// An operation applied to recorded values, writing a new one.
#[derive(Clone, Copy, Debug)]
pub struct Instruction {
	pub operation: Operation,
	/// The operands; only the first `operation.arity()` are meaningful.
	pub operands: [Var; 2],
	pub out: Var,
}

impl Instruction {
	/// The operands of the operation.
	pub fn operands(&self) -> &[Var] {
		&self.operands[..self.operation.arity()]
	}
}

/// Whether each slot holds an active value, one that depends on an input.
///
/// The lengths of its arenas are the numbers of slots of the recording.
/// Only active values are differentiated: the adjoints of constants and of
/// values computed from constants alone are never computed.
#[derive(Clone, Debug, Default)]
pub struct Activity {
	scalars: Vec<bool>,
	vectors: Vec<bool>,
	matrices: Vec<bool>,
}

impl Activity {
	pub const fn new() -> Self {
		Self {
			scalars: Vec::new(),
			vectors: Vec::new(),
			matrices: Vec::new(),
		}
	}

	const fn arena(&self, kind: Kind) -> &Vec<bool> {
		match kind {
			Kind::Scalar => &self.scalars,
			Kind::Vector => &self.vectors,
			Kind::Matrix => &self.matrices,
		}
	}

	const fn arena_mut(&mut self, kind: Kind) -> &mut Vec<bool> {
		match kind {
			Kind::Scalar => &mut self.scalars,
			Kind::Vector => &mut self.vectors,
			Kind::Matrix => &mut self.matrices,
		}
	}

	/// Whether `var` holds an active value.
	pub fn is_active(&self, var: Var) -> bool {
		self.arena(var.kind())[var.index()]
	}

	/// The number of slots of `kind`.
	pub const fn len(&self, kind: Kind) -> usize {
		self.arena(kind).len()
	}

	/// Adds a slot of `kind`, and returns its variable.
	pub fn push(&mut self, kind: Kind, active: bool) -> Var {
		let arena = self.arena_mut(kind);
		let index = u32::try_from(arena.len()).expect("an arena holds at most 2³² slots");
		arena.push(active);
		Var::new(kind, index)
	}

	/// Every active slot.
	pub fn active(&self) -> impl Iterator<Item = Var> + '_ {
		[Kind::Scalar, Kind::Vector, Kind::Matrix]
			.into_iter()
			.flat_map(move |kind| {
				self.arena(kind)
					.iter()
					.enumerate()
					.filter(|&(_, &active)| active)
					.map(move |(i, _)| {
						Var::new(kind, u32::try_from(i).expect("fewer than 2³² slots"))
					})
			})
	}

	/// Removes every slot, keeping the capacity.
	pub fn clear(&mut self) {
		self.scalars.clear();
		self.vectors.clear();
		self.matrices.clear();
	}
}
