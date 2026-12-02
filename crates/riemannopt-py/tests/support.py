"""Short-hands for running solves, and NumPy models of the manifolds.

The models are written from the definitions of the manifolds, independently
of the Rust code, and serve as oracles: the tests compare what the bindings
report with what the models compute.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray

import riemannopt as ro

Array = NDArray[np.float64]

ROUNDING = 1e-12
"""Bound on the rounding errors of the small computations of the tests.

Both sides evaluate the same formulas in different orders, on data of size
at most 10: they agree to a few hundred ulps (about 1e-14), far below this
bound, while any mistake (a wrong formula, sign, factor or argument) gives
an error of order one.
"""


# ── Solves ────────────────────────────────────────────────────────────


Cost = ro.Problem | Callable[[Any], Any]
"""A built-in problem, or a cost function written with NumPy."""


def evaluate(cost: Cost, manifold: ro.Manifold, point: Array) -> tuple[float, float]:
    """f(x) and ‖grad f(x)‖ₓ, as reported by a solve stopped before its first iteration."""
    result = ro.minimize(cost, manifold, point, max_iterations=0, gradient_tolerance=None)
    assert result.iterations == 0
    assert result.gradient_norm is not None
    return result.value, result.gradient_norm


def iterate(
    solver: ro.Solver,
    problem: ro.Problem,
    manifold: ro.Manifold,
    point: Array,
    iterations: int,
    preconditioner: ro.Preconditioner | None = None,
) -> Array:
    """The iterate reached after exactly `iterations` iterations of `solver`."""
    result = ro.minimize(
        problem,
        manifold,
        point,
        solver=solver,
        preconditioner=preconditioner,
        max_iterations=iterations,
        gradient_tolerance=None,
    )
    assert result.iterations == iterations
    return result.point


# ── Data ──────────────────────────────────────────────────────────────


def norm(a: Array) -> float:
    """The Euclidean (Frobenius for matrices) norm."""
    return float(np.linalg.norm(a))


def symmetric_with_spectrum(rng: np.random.Generator, eigenvalues: Array) -> Array:
    """Q diag(eigenvalues) Qᵀ, for a random orthogonal Q."""
    n = len(eigenvalues)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    a: Array = (q * eigenvalues) @ q.T
    return (a + a.T) / 2


def unit_columns(a: Array) -> Array:
    """`a` with each column divided by its norm, a vector being a single column."""
    return a / np.linalg.norm(a, axis=0)


def orthonormal(rng: np.random.Generator, n: int, p: int) -> Array:
    """An n×p matrix with orthonormal columns."""
    q, _ = np.linalg.qr(rng.standard_normal((n, p)))
    return q


# ── Manifolds ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Model:
    """A manifold of the bindings and its NumPy model."""

    call: str
    """The factory call that creates the manifold."""
    manifold: ro.Manifold
    name: str
    dimension: int
    shape: tuple[int, ...]
    contains: Callable[[Array], bool]
    """Whether a point lies on the manifold, up to rounding."""
    draw: Callable[[np.random.Generator], Array]
    """A random point, drawn with NumPy."""
    gradient_norm: Callable[[Array, Array], float]
    """‖grad f(x)‖ₓ, from x and the Euclidean gradient ∇f(x)."""

    def __str__(self) -> str:
        return self.call


def euclidean(n: int) -> Model:
    """ℝⁿ."""
    return Model(
        call=f"Euclidean({n})",
        manifold=ro.Euclidean(n),
        name="Euclidean",
        dimension=n,
        shape=(n,),
        contains=lambda x: bool(np.all(np.isfinite(x))),
        draw=lambda rng: rng.standard_normal(n),
        gradient_norm=lambda x, g: norm(g),
    )


def sphere(n: int) -> Model:
    """The unit sphere of ℝⁿ; grad f = (I − xxᵀ)∇f."""
    return Model(
        call=f"Sphere({n})",
        manifold=ro.Sphere(n),
        name="Sphere",
        dimension=n - 1,
        shape=(n,),
        contains=lambda x: abs(norm(x) - 1) <= ROUNDING,
        draw=lambda rng: unit_columns(rng.standard_normal(n)),
        gradient_norm=lambda x, g: norm(g - float(x @ g) * x),
    )


def hyperbolic(n: int, curvature: float = -1.0) -> Model:
    """The Poincaré ball ‖x‖² < 1/c of curvature −c, with the metric λₓ²⟨·,·⟩.

    λₓ = 2 / (1 − c‖x‖²), so grad f = ∇f / λₓ² and ‖grad f‖ₓ = ‖∇f‖ / λₓ.
    """
    c = -curvature

    def draw(rng: np.random.Generator) -> Array:
        # A radius of 0.6/√c, well inside the ball.
        return 0.6 / sqrt(c) * unit_columns(rng.standard_normal(n))

    return Model(
        call=f"Hyperbolic({n}, curvature={curvature!r})",
        manifold=ro.Hyperbolic(n, curvature=curvature),
        name="Hyperbolic",
        dimension=n,
        shape=(n,),
        contains=lambda x: bool(c * (x @ x) < 1),
        draw=draw,
        gradient_norm=lambda x, g: norm(g) * (1 - c * float(x @ x)) / 2,
    )


def stiefel(n: int, p: int) -> Model:
    """n×p matrices with orthonormal columns; grad f = ∇f − X sym(Xᵀ∇f)."""

    def gradient_norm(x: Array, g: Array) -> float:
        s = x.T @ g
        return norm(g - x @ (s + s.T) / 2)

    return Model(
        call=f"Stiefel({n}, {p})",
        manifold=ro.Stiefel(n, p),
        name="Stiefel",
        dimension=n * p - p * (p + 1) // 2,
        shape=(n, p),
        contains=lambda x: norm(x.T @ x - np.eye(p)) <= ROUNDING,
        draw=lambda rng: orthonormal(rng, n, p),
        gradient_norm=gradient_norm,
    )


def grassmann(n: int, p: int) -> Model:
    """p-dimensional subspaces of ℝⁿ, as orthonormal bases; grad f = (I − XXᵀ)∇f."""
    return Model(
        call=f"Grassmann({n}, {p})",
        manifold=ro.Grassmann(n, p),
        name="Grassmann",
        dimension=p * (n - p),
        shape=(n, p),
        contains=lambda x: norm(x.T @ x - np.eye(p)) <= ROUNDING,
        draw=lambda rng: orthonormal(rng, n, p),
        gradient_norm=lambda x, g: norm(g - x @ (x.T @ g)),
    )


def oblique(n: int, p: int) -> Model:
    """n×p matrices with unit columns; column j of grad f is (I − xⱼxⱼᵀ)(∇f)ⱼ."""
    return Model(
        call=f"Oblique({n}, {p})",
        manifold=ro.Oblique(n, p),
        name="Oblique",
        dimension=(n - 1) * p,
        shape=(n, p),
        contains=lambda x: bool(np.all(np.abs(np.linalg.norm(x, axis=0) - 1) <= ROUNDING)),
        draw=lambda rng: unit_columns(rng.standard_normal((n, p))),
        gradient_norm=lambda x, g: norm(g - x * np.sum(x * g, axis=0)),
    )


def spd(n: int) -> Model:
    """Symmetric positive definite matrices with the affine-invariant metric.

    ⟨ξ, η⟩_P = tr(P⁻¹ξP⁻¹η) and grad f = P sym(∇f) P, so
    ‖grad f‖²_P = tr(sym(∇f) P sym(∇f) P).
    """

    def contains(p: Array) -> bool:
        return norm(p - p.T) <= ROUNDING * norm(p) and bool(np.linalg.eigvalsh(p)[0] > 0)

    def draw(rng: np.random.Generator) -> Array:
        m = rng.standard_normal((n, n))
        p: Array = m @ m.T + np.eye(n)
        return (p + p.T) / 2

    def gradient_norm(p: Array, g: Array) -> float:
        s = (g + g.T) / 2
        return sqrt(float(np.trace(s @ p @ s @ p)))

    return Model(
        call=f"SPD({n})",
        manifold=ro.SPD(n),
        name="SPD",
        dimension=n * (n + 1) // 2,
        shape=(n, n),
        contains=contains,
        draw=draw,
        gradient_norm=gradient_norm,
    )


VECTOR_MODELS = (euclidean(6), sphere(6), hyperbolic(6), hyperbolic(6, curvature=-4.0))
"""Models of every manifold of vectors."""

MATRIX_MODELS = (stiefel(5, 3), grassmann(5, 3), oblique(5, 3), spd(4))
"""Models of every manifold of matrices."""
