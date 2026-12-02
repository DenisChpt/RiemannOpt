//! Problems whose cost is differentiated automatically.

use std::fmt;

use riemannopt_core::linalg::LinAlgBackend;
use riemannopt_core::manifold::Manifold;
use riemannopt_core::problem::Problem;
use riemannopt_core::types::Scalar;

use crate::function::{Function, FunctionWorkspace};
use crate::input::Input;
use crate::session::AdSession;
use crate::var::SVar;

/// A cost recorded by a closure.
pub type Cost<T, B, X> = fn(&mut AdSession<T, B>, X) -> SVar;

/// A [`Problem`] whose cost is recorded on an [`AdSession`] and
/// differentiated automatically.
///
/// The cost is a closure recording f(x) from the input `x`: a [`VVar`] for
/// manifolds of vectors, an [`MVar`] for manifolds of matrices, a pair for
/// product manifolds. The Euclidean gradient is exact; the solvers receive
/// its Riemannian conversion by the manifold. Hessian-vector products are
/// central differences of the exact gradient, ∇²f(x)v ≈ (∇f(x + hv) −
/// ∇f(x − hv))/2h, accurate to about ε^{2/3} relatively; ∇f(x) is computed
/// once for all the products at the same point.
///
/// [`new`](Self::new) records the cost once per solve, into a [`Function`];
/// [`dynamic`](Self::dynamic) records it at every evaluation, for costs
/// that read or branch on the values of their input;
/// [`from_function`](Self::from_function) takes a function already
/// recorded.
///
/// ```
/// use riemannopt_autodiff::{AutoDiffProblem, VVar};
/// use riemannopt_core::linalg::{DefaultBackend, Mat, MatrixOps, Vec, VectorOps};
/// use riemannopt_core::manifold::Sphere;
/// use riemannopt_core::preconditioner::IdentityPreconditioner;
/// use riemannopt_core::solver::{LBFGS, LBFGSConfig, Solver, StoppingCriterion};
///
/// // f(x) = xᵀAx on the unit sphere of ℝ³, minimal at the eigenvalue 1 of A.
/// let a = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { [3.0, 1.0, 2.0][i] } else { 0.0 });
/// let problem = AutoDiffProblem::<f64, DefaultBackend, VVar, _>::new(move |s, x| {
///     let a = s.constant_matrix(&a);
///     let ax = s.mat_vec(a, x);
///     s.dot(x, ax)
/// });
/// let sphere = Sphere::<f64, DefaultBackend>::new(3);
/// let x0 = Vec::<f64>::from_fn(3, |_| 3f64.sqrt().recip());
/// let stop = StoppingCriterion::new().with_gradient_tolerance(1e-10);
///
/// let result = LBFGS::new(LBFGSConfig::default())
///     .solve(&problem, &sphere, &x0, &mut IdentityPreconditioner, &stop);
/// assert!((result.value - 1.0).abs() < 1e-10);
/// ```
///
/// [`VVar`]: crate::VVar
/// [`MVar`]: crate::MVar
pub struct AutoDiffProblem<T, B, X, F = Cost<T, B, X>>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	X: Input<T, B>,
{
	source: Source<T, B, X, F>,
}

enum Source<T: Scalar, B: LinAlgBackend<T>, X: Input<T, B>, F> {
	Function(Function<T, B, X>),
	Compiled(F),
	Dynamic(F),
}

impl<T, B, X, F> AutoDiffProblem<T, B, X, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	X: Input<T, B>,
	F: Fn(&mut AdSession<T, B>, X) -> SVar,
{
	/// The problem whose cost `f` records, once per solve: `f` cannot read
	/// the values that depend on its input (see [`Function::record`]).
	pub const fn new(f: F) -> Self {
		Self {
			source: Source::Compiled(f),
		}
	}

	/// The problem whose cost `f` records at every evaluation, on a session
	/// that evaluates it: `f` may read the values of its input and branch
	/// on them. Its constants are copied at every evaluation.
	pub const fn dynamic(f: F) -> Self {
		Self {
			source: Source::Dynamic(f),
		}
	}
}

impl<T, B, X> AutoDiffProblem<T, B, X>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	X: Input<T, B>,
{
	/// The problem whose cost is `function`.
	pub const fn from_function(function: Function<T, B, X>) -> Self {
		Self {
			source: Source::Function(function),
		}
	}
}

impl<T, B, X, F> fmt::Debug for AutoDiffProblem<T, B, X, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	X: Input<T, B>,
{
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let source = match &self.source {
			Source::Function(_) => "function",
			Source::Compiled(_) => "compiled",
			Source::Dynamic(_) => "dynamic",
		};
		f.debug_struct("AutoDiffProblem")
			.field("source", &source)
			.finish()
	}
}

/// The workspace of an [`AutoDiffProblem`].
pub struct AutoDiffWorkspace<T: Scalar, B: LinAlgBackend<T>, X: Input<T, B>> {
	engine: Engine<T, B, X>,
	/// ∇f at `at`, if `cached`.
	gradient: X::Point,
	at: X::Point,
	cached: bool,
	/// x ± hv, and ∇f there.
	shifted: X::Point,
	plus: X::Point,
	minus: X::Point,
}

enum Engine<T: Scalar, B: LinAlgBackend<T>, X: Input<T, B>> {
	/// A function, owned when compiled for the solve.
	Function {
		compiled: Option<Function<T, B, X>>,
		memory: FunctionWorkspace<T, B>,
	},
	Dynamic(AdSession<T, B>),
}

impl<T, B, X, F> AutoDiffProblem<T, B, X, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	X: Input<T, B>,
	F: Fn(&mut AdSession<T, B>, X) -> SVar,
{
	/// f(x), and ∇f(x) into `gradient` if given.
	fn evaluate(
		&self,
		engine: &mut Engine<T, B, X>,
		x: &X::Point,
		gradient: Option<&mut X::Point>,
	) -> T {
		match (engine, &self.source) {
			(Engine::Function { compiled, memory }, source) => {
				let ((Some(function), _) | (None, Source::Function(function))) =
					(compiled.as_ref(), source)
				else {
					unreachable!("a compiled cost has its function in the workspace")
				};
				match gradient {
					Some(gradient) => function.value_and_gradient(memory, x, gradient),
					None => function.value(memory, x),
				}
			}
			(Engine::Dynamic(session), Source::Dynamic(f)) => {
				session.reset();
				let input = X::record(session, x);
				let output = f(session, input);
				if let Some(gradient) = gradient {
					session.backward(output);
					input.read(&session.adjoints, gradient);
				}
				session.value(output)
			}
			(Engine::Dynamic(_), _) => unreachable!("only a dynamic cost has a session"),
		}
	}

	/// f(x), and ∇f(x) into the workspace, kept for the Hessian-vector
	/// products at x.
	fn evaluate_gradient(&self, ws: &mut AutoDiffWorkspace<T, B, X>, x: &X::Point) -> T {
		let value = self.evaluate(&mut ws.engine, x, Some(&mut ws.gradient));
		X::copy(x, &mut ws.at);
		ws.cached = true;
		value
	}
}

impl<T, B, X, F, M> Problem<T, M> for AutoDiffProblem<T, B, X, F>
where
	T: Scalar,
	B: LinAlgBackend<T>,
	X: Input<T, B>,
	M: Manifold<T, Point = X::Point, TangentVector = X::Point>,
	F: Fn(&mut AdSession<T, B>, X) -> SVar + Send + Sync,
{
	type Workspace = AutoDiffWorkspace<T, B, X>;

	fn create_workspace(&self, _manifold: &M, proto_point: &M::Point) -> Self::Workspace {
		let engine = match &self.source {
			Source::Function(function) => Engine::Function {
				compiled: None,
				memory: function.workspace(),
			},
			Source::Compiled(f) => {
				let function = Function::record(proto_point, f);
				Engine::Function {
					memory: function.workspace(),
					compiled: Some(function),
				}
			}
			Source::Dynamic(_) => Engine::Dynamic(AdSession::new()),
		};
		let zeros = || X::zeros_like(proto_point);
		AutoDiffWorkspace {
			engine,
			gradient: zeros(),
			at: zeros(),
			cached: false,
			shifted: zeros(),
			plus: zeros(),
			minus: zeros(),
		}
	}

	fn cost(
		&self,
		point: &M::Point,
		ws: &mut Self::Workspace,
		_manifold_ws: &mut M::Workspace,
	) -> T {
		self.evaluate(&mut ws.engine, point, None)
	}

	fn riemannian_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		self.evaluate_gradient(ws, point);
		manifold.euclidean_to_riemannian_gradient(point, &ws.gradient, result, manifold_ws);
	}

	fn cost_and_gradient(
		&self,
		manifold: &M,
		point: &M::Point,
		gradient: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) -> T {
		let value = self.evaluate_gradient(ws, point);
		manifold.euclidean_to_riemannian_gradient(point, &ws.gradient, gradient, manifold_ws);
		value
	}

	fn riemannian_hessian_vector_product(
		&self,
		manifold: &M,
		point: &M::Point,
		vector: &M::TangentVector,
		result: &mut M::TangentVector,
		ws: &mut Self::Workspace,
		manifold_ws: &mut M::Workspace,
	) {
		if !(ws.cached && X::same(&ws.at, point)) {
			self.evaluate_gradient(ws, point);
		}
		// h = ε^{1/3}/max(1, ‖v‖) balances the O(h²) truncation error of
		// central differences against the O(ε/h) rounding error.
		let h = T::FD_CENTRAL_STEP / T::one().max(X::norm_squared(vector).sqrt());
		X::copy(point, &mut ws.shifted);
		X::axpy(h, vector, &mut ws.shifted);
		self.evaluate(&mut ws.engine, &ws.shifted, Some(&mut ws.plus));
		X::copy(point, &mut ws.shifted);
		X::axpy(-h, vector, &mut ws.shifted);
		self.evaluate(&mut ws.engine, &ws.shifted, Some(&mut ws.minus));
		// (∇f(x + hv) − ∇f(x − hv))/2h, into `plus`.
		X::axpy(-T::one(), &ws.minus, &mut ws.plus);
		X::scale((h + h).recip(), &mut ws.plus);
		manifold.euclidean_to_riemannian_hessian(
			point,
			&ws.gradient,
			&ws.plus,
			vector,
			result,
			manifold_ws,
		);
	}
}
