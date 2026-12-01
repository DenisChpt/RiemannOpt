//! Finite-difference checks of user-supplied derivatives.
//!
//! Both checks compare an analytic quantity with a central finite difference
//! along the retraction curve c(t) = R_x(tξ), for which c(0) = x and
//! c'(0) = ξ whatever the retraction. They allocate and are meant for tests
//! and debugging, not for the optimisation loop.
//!
//! The step is h = ε^{1/3}·max(1, ‖ξ‖)⁻¹, which balances the O(h²)
//! truncation error of central differences against the O(ε/h) rounding error.

use num_traits::Float;

use crate::{manifold::Manifold, problem::Problem, types::Scalar};

/// Relative error |a − b| / max(1, |a|, |b|).
fn relative_error<T: Scalar + Float>(a: T, b: T) -> T {
	Float::abs(a - b) / T::one().max(Float::abs(a)).max(Float::abs(b))
}

fn step<T: Scalar + Float, M: Manifold<T>>(
	manifold: &M,
	point: &M::Point,
	direction: &M::TangentVector,
	man_ws: &mut M::Workspace,
) -> T {
	T::FD_CENTRAL_STEP / T::one().max(manifold.norm(point, direction, man_ws))
}

/// Relative error between ⟨grad f(x), ξ⟩_x and the central difference
/// (f(R_x(hξ)) − f(R_x(−hξ))) / 2h.
///
/// A correct gradient gives an error of order ε^{2/3} ≈ 1e-10 (f64) for a
/// well-scaled cost.
pub fn gradient_error<T, M, P>(
	problem: &P,
	manifold: &M,
	point: &M::Point,
	direction: &M::TangentVector,
) -> T
where
	T: Scalar + Float,
	M: Manifold<T>,
	P: Problem<T, M>,
{
	let mut ws = problem.create_workspace(manifold, point);
	let mut man_ws = manifold.create_workspace(point);
	let h = step(manifold, point, direction, &mut man_ws);

	let mut grad = manifold.allocate_tangent();
	problem.riemannian_gradient(manifold, point, &mut grad, &mut ws, &mut man_ws);
	let analytic = manifold.inner_product(point, &grad, direction, &mut man_ws);

	let mut step_vec = manifold.allocate_tangent();
	let mut moved = manifold.allocate_point();
	let mut cost_at = |t: T| {
		manifold.copy_tangent(&mut step_vec, direction);
		manifold.scale_tangent(t, &mut step_vec);
		manifold.retract(point, &step_vec, &mut moved, &mut man_ws);
		problem.cost(&moved, &mut ws, &mut man_ws)
	};
	let numeric = (cost_at(h) - cost_at(-h)) / (h + h);
	relative_error(analytic, numeric)
}

/// Relative error ‖H_fd − Hess f(x)\[ξ\]‖_x / max(1, ‖Hess f(x)\[ξ\]‖_x), with
///
/// ```text
/// H_fd = (T_{c(h)→x} grad f(c(h)) − T_{c(−h)→x} grad f(c(−h))) / 2h,   c(t) = R_x(tξ),
/// ```
///
/// and T the manifold's `vector_transport`. See [`hessian_error_with`] for
/// when this is a valid check.
pub fn hessian_error<T, M, P>(
	problem: &P,
	manifold: &M,
	point: &M::Point,
	direction: &M::TangentVector,
) -> T
where
	T: Scalar + Float,
	M: Manifold<T>,
	P: Problem<T, M>,
{
	hessian_error_with(
		problem,
		manifold,
		point,
		direction,
		|from, to, v, out, ws| {
			manifold.vector_transport(from, to, v, out, ws);
		},
	)
}

/// [`hessian_error`] with an explicit transport `transport(from, to, v,
/// out, manifold_ws)`.
///
/// H_fd → Hess f(x)\[ξ\] as h → 0 whenever the derivative of t ↦ T_{c(t)→x}
/// at t = 0 vanishes, which holds for
/// - Riemannian submanifolds of a Euclidean space with transport by
///   orthogonal projection: Hess f(x)\[ξ\] = Proj_x(D grad f(x)\[ξ\])
///   (Boumal, *An introduction to optimization on smooth manifolds*,
///   Cor. 5.16), and Proj_x is fixed along the curve;
/// - the parallel transport of the Levi-Civita connection along geodesics,
///   by definition of the covariant derivative.
///
/// It fails for other transports, e.g. the identity transport of a
/// non-Euclidean metric on an open set (SPD, Poincaré ball): pass the
/// parallel transport explicitly there.
pub fn hessian_error_with<T, M, P, F>(
	problem: &P,
	manifold: &M,
	point: &M::Point,
	direction: &M::TangentVector,
	transport: F,
) -> T
where
	T: Scalar + Float,
	M: Manifold<T>,
	P: Problem<T, M>,
	F: Fn(&M::Point, &M::Point, &M::TangentVector, &mut M::TangentVector, &mut M::Workspace),
{
	let mut ws = problem.create_workspace(manifold, point);
	let mut man_ws = manifold.create_workspace(point);
	let h = step(manifold, point, direction, &mut man_ws);

	let mut hess = manifold.allocate_tangent();
	problem.riemannian_hessian_vector_product(
		manifold,
		point,
		direction,
		&mut hess,
		&mut ws,
		&mut man_ws,
	);

	let mut step_vec = manifold.allocate_tangent();
	let mut moved = manifold.allocate_point();
	let mut grad = manifold.allocate_tangent();
	let mut transported_plus = manifold.allocate_tangent();
	let mut transported_minus = manifold.allocate_tangent();
	for (t, out) in [(h, &mut transported_plus), (-h, &mut transported_minus)] {
		manifold.copy_tangent(&mut step_vec, direction);
		manifold.scale_tangent(t, &mut step_vec);
		manifold.retract(point, &step_vec, &mut moved, &mut man_ws);
		let mut moved_ws = problem.create_workspace(manifold, &moved);
		problem.riemannian_gradient(manifold, &moved, &mut grad, &mut moved_ws, &mut man_ws);
		transport(&moved, point, &grad, out, &mut man_ws);
	}

	// transported_plus ← H_fd − Hess f(x)[ξ]
	manifold.axpy_tangent(-T::one(), &transported_minus, &mut transported_plus);
	manifold.scale_tangent((h + h).recip(), &mut transported_plus);
	manifold.axpy_tangent(-T::one(), &hess, &mut transported_plus);

	let error = manifold.norm(point, &transported_plus, &mut man_ws);
	error / T::one().max(manifold.norm(point, &hess, &mut man_ws))
}
