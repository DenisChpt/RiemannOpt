"""Arrays crossing the boundary: memory layouts, copies, shapes and membership.

Arrays of any memory layout are copied into the same Rust buffers, so they
give bitwise identical results.
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import ArrayLike

import riemannopt as ro
from support import Array, iterate, orthonormal, symmetric_with_spectrum, unit_columns


def strided(a: Array) -> Array:
    """A view of `a` that skips every other element of a larger array."""
    every_other = tuple(slice(None, None, 2) for _ in a.shape)
    view = np.zeros(tuple(2 * n for n in a.shape))[every_other]
    view[...] = a
    return view


def reversed_view(a: Array) -> Array:
    """A view of `a` with negative strides."""
    backwards = tuple(slice(None, None, -1) for _ in a.shape)
    return np.ascontiguousarray(a[backwards])[backwards]


LAYOUTS = pytest.mark.parametrize(
    "layout",
    [np.ascontiguousarray, np.asfortranarray, strided, reversed_view],
    ids=["C", "Fortran", "strided", "reversed"],
)


@LAYOUTS
def test_matrices_of_any_layout_give_identical_results(
    layout: Callable[[Array], Array], rng: np.random.Generator
) -> None:
    a = rng.standard_normal((8, 5))
    b = rng.standard_normal((8, 3))
    x0 = orthonormal(rng, 5, 3)

    def solve(a: Array, b: Array, x0: Array) -> Array:
        problem = ro.problems.OrthogonalProcrustes(a, b)
        return iterate(ro.LBFGS(), problem, ro.Stiefel(5, 3), x0, 10)

    reference = solve(a, b, x0)
    np.testing.assert_array_equal(solve(layout(a), layout(b), layout(x0)), reference)


@LAYOUTS
def test_vectors_of_any_layout_give_identical_results(
    layout: Callable[[Array], Array], rng: np.random.Generator
) -> None:
    a = symmetric_with_spectrum(rng, np.arange(1.0, 7.0))
    b = rng.standard_normal(6)
    x0 = unit_columns(rng.standard_normal(6))

    def solve(b: Array, x0: Array) -> Array:
        problem = ro.problems.QuadraticCost(a, b, 0.0)
        return iterate(ro.LBFGS(), problem, ro.Sphere(6), x0, 10)

    reference = solve(b, x0)
    np.testing.assert_array_equal(solve(layout(b), layout(x0)), reference)


@pytest.mark.parametrize(
    "convert",
    [lambda a: a.tolist(), lambda a: a.astype(np.int64), lambda a: a.astype(np.float32)],
    ids=["list", "int64", "float32"],
)
def test_problem_data_may_be_any_array_like(
    convert: Callable[[Array], ArrayLike], rng: np.random.Generator
) -> None:
    # Integers are represented exactly in float32 and float64: the converted
    # data are the same.
    a = rng.integers(-5, 6, (4, 4)).astype(np.float64)
    b = rng.integers(-5, 6, 4).astype(np.float64)
    x0 = unit_columns(rng.standard_normal(4))

    def solve(a: ArrayLike, b: ArrayLike) -> Array:
        problem = ro.problems.QuadraticCost(a, b)
        return iterate(ro.LBFGS(), problem, ro.Sphere(4), x0, 10)

    np.testing.assert_array_equal(solve(convert(a), convert(b)), solve(a, b))


def test_the_initial_point_may_be_any_array_like() -> None:
    problem = ro.problems.RayleighQuotient(np.diag([1.0, 2.0, 3.0]))
    for x0 in ([0, 1, 0], np.array([0, 1, 0]), np.array([0, 1, 0], dtype=np.float32)):
        result = ro.minimize(problem, ro.Sphere(3), x0, max_iterations=0, gradient_tolerance=None)
        np.testing.assert_array_equal(result.point, [0.0, 1.0, 0.0])
        assert result.value == 2.0


def test_the_initial_point_is_not_modified(rng: np.random.Generator) -> None:
    x0 = orthonormal(rng, 5, 2)
    copy = x0.copy()
    a = symmetric_with_spectrum(rng, np.arange(1.0, 6.0))
    iterate(ro.LBFGS(), ro.problems.BrockettCost(a), ro.Stiefel(5, 2), x0, 10)
    np.testing.assert_array_equal(x0, copy)


@pytest.mark.parametrize(
    ("manifold", "point", "message"),
    [
        (
            ro.Sphere(6),
            np.ones(5),
            r"shape \(5,\), but the points of Sphere\(6\) have shape \(6,\)",
        ),
        (ro.Sphere(6), np.ones((6, 1)), r"shape \(6, 1\), but the points of Sphere\(6\)"),
        (ro.Stiefel(4, 2), np.ones(8), r"shape \(8,\), but the points of Stiefel\(4, 2\)"),
        (ro.Stiefel(4, 2), np.ones((2, 4)), r"shape \(2, 4\), but the points of Stiefel\(4, 2\)"),
        (ro.Stiefel(4, 2), np.ones((4, 2, 1)), r"shape \[4, 2, 1\], but the points of Stiefel"),
        (ro.Euclidean(1), np.array(1.0), r"shape \[\], but the points of Euclidean\(1\)"),
    ],
    ids=["length", "column", "flat", "transposed", "3-D", "0-D"],
)
def test_the_initial_point_must_have_the_shape_of_the_points(
    manifold: ro.Manifold, point: Array, message: str
) -> None:
    with pytest.raises(ValueError, match=f"x0 has {message}"):
        ro.minimize(ro.problems.Rosenbrock(), manifold, point, max_iterations=0)


@pytest.mark.parametrize(
    ("manifold", "point", "name"),
    [
        (ro.Sphere(3), np.array([1.0, 1.0, 0.0]), "Sphere"),
        (ro.Stiefel(3, 2), np.ones((3, 2)), "Stiefel"),
        (ro.Grassmann(3, 2), 2 * np.eye(3)[:, :2], "Grassmann"),
        (ro.Oblique(3, 2), np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]), "Oblique"),
        (ro.SPD(2), np.array([[1.0, 0.0], [0.0, -1.0]]), "SPD"),
        (ro.SPD(2), np.array([[2.0, 1.0], [0.0, 2.0]]), "SPD"),
        (ro.Hyperbolic(2), np.array([1.0, 0.0]), "Hyperbolic"),
        (ro.Hyperbolic(2, curvature=-4.0), np.array([0.6, 0.0]), "Hyperbolic"),
    ],
    ids=[
        "sphere",
        "stiefel",
        "grassmann",
        "oblique",
        "spd-indefinite",
        "spd-not-symmetric",
        "hyperbolic",
        "hyperbolic-curvature",
    ],
)
def test_the_initial_point_must_lie_on_the_manifold(
    manifold: ro.Manifold, point: Array, name: str
) -> None:
    problem = (
        ro.problems.Rosenbrock()
        if point.ndim == 1
        else ro.problems.BrockettCost(np.eye(point.shape[0]))
    )
    with pytest.raises(ValueError, match=f"the point does not lie on the {name} manifold"):
        ro.minimize(problem, manifold, point, max_iterations=0)


def test_membership_is_checked_up_to_the_square_root_of_epsilon() -> None:
    # √ε ≈ 1.5e-8: above the rounding of any construction of a point, below
    # a modelling error.
    point = np.array([0.6, 0.8, 0.0])
    problem = ro.problems.RayleighQuotient(np.eye(3))
    ro.minimize(problem, ro.Sphere(3), (1 + 1e-10) * point, max_iterations=0)
    with pytest.raises(ValueError, match="does not lie on the Sphere manifold"):
        ro.minimize(problem, ro.Sphere(3), (1 + 1e-6) * point, max_iterations=0)
