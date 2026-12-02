"""Built-in problems: validation, values and gradients, minimisers."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

import riemannopt as ro
from support import (
    MATRIX_MODELS,
    ROUNDING,
    VECTOR_MODELS,
    Array,
    Model,
    evaluate,
    norm,
    orthonormal,
    symmetric_with_spectrum,
    unit_columns,
)


@dataclass(frozen=True)
class Reference:
    """A problem of the bindings and its NumPy model."""

    problem: ro.Problem
    cost: Callable[[Array], float]
    gradient: Callable[[Array], Array]
    """The Euclidean gradient ∇f."""


# The matrices are not symmetric, so that the values check that only their
# symmetric part is used.


def rayleigh_quotient(rng: np.random.Generator, shape: tuple[int, ...]) -> Reference:
    """f(x) = xᵀAx, ∇f = (A + Aᵀ)x."""
    a = rng.standard_normal((shape[0], shape[0]))
    return Reference(
        ro.problems.RayleighQuotient(a), lambda x: float(x @ a @ x), lambda x: (a + a.T) @ x
    )


def quadratic_cost(rng: np.random.Generator, shape: tuple[int, ...]) -> Reference:
    """f(x) = ½xᵀAx + bᵀx + c, ∇f = ½(A + Aᵀ)x + b."""
    a = rng.standard_normal((shape[0], shape[0]))
    b = rng.standard_normal(shape[0])
    return Reference(
        ro.problems.QuadraticCost(a, b, 0.7),
        lambda x: float(x @ a @ x / 2 + b @ x + 0.7),
        lambda x: (a + a.T) @ x / 2 + b,
    )


def rosenbrock(rng: np.random.Generator, shape: tuple[int, ...]) -> Reference:
    """f(x) = Σᵢ 100(xᵢ₊₁ − xᵢ²)² + (1 − xᵢ)²."""

    def cost(x: Array) -> float:
        return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

    def gradient(x: Array) -> Array:
        g = np.zeros_like(x)
        r = x[1:] - x[:-1] ** 2
        g[:-1] = -400 * x[:-1] * r - 2 * (1 - x[:-1])
        g[1:] += 200 * r
        return g

    return Reference(ro.problems.Rosenbrock(), cost, gradient)


def brockett_cost(rng: np.random.Generator, shape: tuple[int, ...]) -> Reference:
    """f(X) = −tr(XᵀAX), ∇f = −(A + Aᵀ)X."""
    a = rng.standard_normal((shape[0], shape[0]))
    return Reference(
        ro.problems.BrockettCost(a),
        lambda x: -float(np.trace(x.T @ a @ x)),
        lambda x: -(a + a.T) @ x,
    )


def procrustes(rng: np.random.Generator, shape: tuple[int, ...]) -> Reference:
    """f(X) = ½‖AX − B‖², ∇f = Aᵀ(AX − B)."""
    a = rng.standard_normal((7, shape[0]))
    b = rng.standard_normal((7, shape[1]))
    return Reference(
        ro.problems.OrthogonalProcrustes(a, b),
        lambda x: norm(a @ x - b) ** 2 / 2,
        lambda x: a.T @ (a @ x - b),
    )


@pytest.mark.parametrize("model", VECTOR_MODELS, ids=str)
@pytest.mark.parametrize("reference", [rayleigh_quotient, quadratic_cost, rosenbrock])
def test_vector_problems_on_every_vector_manifold(
    model: Model,
    reference: Callable[[np.random.Generator, tuple[int, ...]], Reference],
    rng: np.random.Generator,
) -> None:
    built = reference(rng, model.shape)
    x = model.draw(rng)
    value, gradient_norm = evaluate(built.problem, model.manifold, x)
    assert value == pytest.approx(built.cost(x), rel=ROUNDING)
    assert gradient_norm == pytest.approx(model.gradient_norm(x, built.gradient(x)), rel=ROUNDING)


@pytest.mark.parametrize("model", MATRIX_MODELS, ids=str)
@pytest.mark.parametrize("reference", [brockett_cost, procrustes])
def test_matrix_problems_on_every_matrix_manifold(
    model: Model,
    reference: Callable[[np.random.Generator, tuple[int, ...]], Reference],
    rng: np.random.Generator,
) -> None:
    built = reference(rng, model.shape)
    x = model.draw(rng)
    value, gradient_norm = evaluate(built.problem, model.manifold, x)
    assert value == pytest.approx(built.cost(x), rel=ROUNDING)
    assert gradient_norm == pytest.approx(model.gradient_norm(x, built.gradient(x)), rel=ROUNDING)


# ── Minimisers ────────────────────────────────────────────────────────
#
# Trust regions converge quadratically: once the gradient norm is below
# 1e-10, the iterate is within about 1e-10/μ of the set of minimisers, μ being
# the smallest nonzero eigenvalue of the Hessian there (about 0.5 for
# Rosenbrock, at least 1 for the others), and the value within rounding of
# the minimum.


def minimise(problem: ro.Problem, manifold: ro.Manifold, x0: Array) -> ro.SolverResult:
    result = ro.minimize(
        problem,
        manifold,
        x0,
        solver=ro.TrustRegion(),
        max_iterations=200,
        gradient_tolerance=1e-10,
    )
    assert result.termination_reason == ro.TerminationReason.CONVERGED
    return result


def test_rayleigh_quotient_is_minimised_by_an_eigenvector_of_the_smallest_eigenvalue(
    rng: np.random.Generator,
) -> None:
    eigenvalues = np.arange(1.0, 7.0)
    a = symmetric_with_spectrum(rng, eigenvalues)
    result = minimise(
        ro.problems.RayleighQuotient(a), ro.Sphere(6), unit_columns(rng.standard_normal(6))
    )
    assert result.value == pytest.approx(1.0, abs=ROUNDING)
    eigenvector = np.linalg.eigh(a)[1][:, 0]
    assert abs(result.point @ eigenvector) == pytest.approx(1.0, abs=ROUNDING)


def test_quadratic_cost_is_minimised_at_the_solution_of_the_linear_system(
    rng: np.random.Generator,
) -> None:
    a = symmetric_with_spectrum(rng, np.arange(1.0, 7.0))
    b = rng.standard_normal(6)
    result = minimise(ro.problems.QuadraticCost(a, b, 0.7), ro.Euclidean(6), rng.standard_normal(6))
    solution = np.linalg.solve(a, -b)
    np.testing.assert_allclose(result.point, solution, atol=1e-9)
    assert result.value == pytest.approx(0.7 + b @ solution / 2, abs=ROUNDING)


def test_rosenbrock_is_minimised_at_ones() -> None:
    x0 = np.array([-1.2, 1.0, -1.2, 1.0])
    result = minimise(ro.problems.Rosenbrock(), ro.Euclidean(4), x0)
    np.testing.assert_allclose(result.point, np.ones(4), atol=1e-9)
    assert result.value == pytest.approx(0.0, abs=ROUNDING)


@pytest.mark.parametrize("factory", [ro.Grassmann, ro.Stiefel])
def test_brockett_cost_is_minimised_by_a_dominant_invariant_subspace(
    factory: Callable[[int, int], ro.Manifold], rng: np.random.Generator
) -> None:
    a = symmetric_with_spectrum(rng, np.arange(1.0, 7.0))
    result = minimise(ro.problems.BrockettCost(a), factory(6, 2), orthonormal(rng, 6, 2))
    assert result.value == pytest.approx(-(6.0 + 5.0), abs=ROUNDING)
    dominant = np.linalg.eigh(a)[1][:, -2:]
    projector = result.point @ result.point.T
    np.testing.assert_allclose(projector, dominant @ dominant.T, atol=1e-9)


def test_procrustes_is_minimised_by_the_polar_factor(rng: np.random.Generator) -> None:
    # With A orthogonal, ½‖AX − B‖² = ½(p + ‖B‖²) − tr(XᵀAᵀB), maximal at
    # the polar factor UVᵀ of AᵀB = UΣVᵀ, where the trace is Σᵢ σᵢ.
    a = orthonormal(rng, 5, 5)
    b = rng.standard_normal((5, 3))
    u, sigma, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    result = minimise(
        ro.problems.OrthogonalProcrustes(a, b), ro.Stiefel(5, 3), orthonormal(rng, 5, 3)
    )
    np.testing.assert_allclose(result.point, u @ vt, atol=1e-9)
    assert result.value == pytest.approx((3 + norm(b) ** 2) / 2 - sigma.sum(), abs=ROUNDING)


# ── Validation ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        pytest.param(
            lambda: ro.problems.RayleighQuotient(np.ones((3, 4))),
            r"A must be a non-empty square matrix, got shape \(3, 4\)",
            id="RayleighQuotient(np.ones((3, 4)))",
        ),
        pytest.param(
            lambda: ro.problems.RayleighQuotient(np.ones((0, 0))),
            r"A must be a non-empty square matrix, got shape \(0, 0\)",
            id="RayleighQuotient(np.ones((0, 0)))",
        ),
        pytest.param(
            lambda: ro.problems.BrockettCost(np.ones((4, 3))),
            r"A must be a non-empty square matrix, got shape \(4, 3\)",
            id="BrockettCost(np.ones((4, 3)))",
        ),
        pytest.param(
            lambda: ro.problems.QuadraticCost(np.ones((2, 3)), np.ones(2)),
            r"A must be a non-empty square matrix, got shape \(2, 3\)",
            id="QuadraticCost(np.ones((2, 3)), np.ones(2))",
        ),
        pytest.param(
            lambda: ro.problems.QuadraticCost(np.eye(3), np.ones(4)),
            r"b must have shape \(3,\), got \(4,\)",
            id="QuadraticCost(np.eye(3), np.ones(4))",
        ),
        pytest.param(
            lambda: ro.problems.OrthogonalProcrustes(np.ones((4, 3)), np.ones((5, 2))),
            r"A and B must have the same number of rows, got shapes \(4, 3\) and \(5, 2\)",
            id="OrthogonalProcrustes(np.ones((4, 3)), np.ones((5, 2)))",
        ),
    ],
)
def test_invalid_data_raise_value_error(factory: Callable[[], ro.Problem], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        factory()


@pytest.mark.parametrize(
    ("problem", "manifold", "message"),
    [
        (
            ro.problems.RayleighQuotient(np.eye(6)),
            ro.Sphere(5),
            r"RayleighQuotient\(<array of shape \(6, 6\)>\) is defined on points of shape \(6,\), "
            r"but the points of Sphere\(5\) have shape \(5,\)",
        ),
        (
            ro.problems.Rosenbrock(),
            ro.Euclidean(1),
            r"Rosenbrock\(\) is defined on vectors of length at least 2, "
            r"but the points of Euclidean\(1\) have shape \(1,\)",
        ),
        (
            ro.problems.Rosenbrock(),
            ro.Stiefel(4, 2),
            r"Rosenbrock\(\) is defined on vectors of length at least 2, "
            r"but the points of Stiefel\(4, 2\) have shape \(4, 2\)",
        ),
        (
            ro.problems.BrockettCost(np.eye(5)),
            ro.Stiefel(4, 2),
            r"BrockettCost\(<array of shape \(5, 5\)>\) is defined on matrices with 5 rows, "
            r"but the points of Stiefel\(4, 2\) have shape \(4, 2\)",
        ),
        (
            ro.problems.BrockettCost(np.eye(4)),
            ro.Sphere(4),
            r"is defined on matrices with 4 rows, but the points of Sphere\(4\) have shape \(4,\)",
        ),
        (
            ro.problems.OrthogonalProcrustes(np.ones((7, 5)), np.ones((7, 3))),
            ro.Stiefel(5, 2),
            r"OrthogonalProcrustes\(<array of shape \(7, 5\)>, <array of shape \(7, 3\)>\) "
            r"is defined on points of shape \(5, 3\), "
            r"but the points of Stiefel\(5, 2\) have shape \(5, 2\)",
        ),
    ],
    ids=["size", "too-short", "matrices", "rows", "vectors", "procrustes"],
)
def test_a_problem_only_runs_on_its_domain(
    problem: ro.Problem, manifold: ro.Manifold, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ro.minimize(problem, manifold, manifold.random_point(seed=0), max_iterations=0)


@pytest.mark.parametrize(
    ("problem", "text"),
    [
        (ro.problems.RayleighQuotient(np.eye(3)), "RayleighQuotient(<array of shape (3, 3)>)"),
        (
            ro.problems.QuadraticCost(np.eye(3), np.zeros(3)),
            "QuadraticCost(<array of shape (3, 3)>, <array of shape (3,)>, c=0.0)",
        ),
        (
            ro.problems.QuadraticCost(np.eye(3), np.zeros(3), c=-2.5),
            "QuadraticCost(<array of shape (3, 3)>, <array of shape (3,)>, c=-2.5)",
        ),
        (ro.problems.Rosenbrock(), "Rosenbrock()"),
        (ro.problems.BrockettCost(np.eye(4)), "BrockettCost(<array of shape (4, 4)>)"),
        (
            ro.problems.OrthogonalProcrustes(np.ones((7, 5)), np.ones((7, 3))),
            "OrthogonalProcrustes(<array of shape (7, 5)>, <array of shape (7, 3)>)",
        ),
    ],
    ids=[
        "RayleighQuotient",
        "QuadraticCost",
        "QuadraticCost-c",
        "Rosenbrock",
        "BrockettCost",
        "OrthogonalProcrustes",
    ],
)
def test_repr_is_the_call_that_created_the_problem(problem: ro.Problem, text: str) -> None:
    assert repr(problem) == text


@pytest.mark.parametrize("name", ro.problems.__all__)
def test_problems_are_classes_of_the_problems_module(name: str) -> None:
    cls = getattr(ro.problems, name)
    assert issubclass(cls, ro.Problem)
    assert cls.__module__ == "riemannopt.problems"
    assert cls.__name__ == name
