"""Manifold factories: validation, description and random points."""

from collections.abc import Callable

import numpy as np
import pytest

import riemannopt as ro
from support import MATRIX_MODELS, VECTOR_MODELS, Model, stop_after

MODELS = pytest.mark.parametrize("model", VECTOR_MODELS + MATRIX_MODELS, ids=str)


@MODELS
def test_dimension(model: Model) -> None:
    assert model.manifold.dimension() == model.dimension


@MODELS
def test_point_shape(model: Model) -> None:
    assert model.manifold.point_shape == model.shape


@MODELS
def test_name(model: Model) -> None:
    assert model.manifold.name() == model.name


@MODELS
def test_repr_shows_the_call_and_the_dimension(model: Model) -> None:
    assert repr(model.manifold) == f"Manifold({model.call}, dimension={model.dimension})"


@MODELS
def test_random_points_lie_on_the_manifold(model: Model) -> None:
    for seed in range(10):
        point = model.manifold.random_point(seed=seed)
        assert point.shape == model.shape
        assert model.contains(point)


@MODELS
def test_random_points_are_valid_initial_points(model: Model) -> None:
    point = model.manifold.random_point(seed=0)
    problem = ro.rosenbrock() if point.ndim == 1 else ro.brockett_cost(np.eye(model.shape[0]))
    ro.solve(ro.LBFGS(), problem, model.manifold, point, stop_after(0))


@MODELS
def test_a_seed_makes_random_points_reproducible(model: Model) -> None:
    first, again, other = (model.manifold.random_point(seed=s) for s in (7, 7, 8))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


@MODELS
def test_random_points_without_a_seed_differ(model: Model) -> None:
    assert not np.array_equal(model.manifold.random_point(), model.manifold.random_point())


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        pytest.param(lambda: ro.sphere(1), r"sphere\(n\) needs n ≥ 2, got 1", id="sphere(1)"),
        pytest.param(
            lambda: ro.euclidean(0), r"euclidean\(n\) needs n ≥ 1, got 0", id="euclidean(0)"
        ),
        pytest.param(
            lambda: ro.stiefel(2, 3),
            r"stiefel\(n, p\) needs 1 ≤ p ≤ n, got n=2, p=3",
            id="stiefel(2, 3)",
        ),
        pytest.param(
            lambda: ro.stiefel(3, 0),
            r"stiefel\(n, p\) needs 1 ≤ p ≤ n, got n=3, p=0",
            id="stiefel(3, 0)",
        ),
        pytest.param(
            lambda: ro.grassmann(3, 3),
            r"grassmann\(n, p\) needs 1 ≤ p < n, got n=3, p=3",
            id="grassmann(3, 3)",
        ),
        pytest.param(
            lambda: ro.grassmann(3, 0),
            r"grassmann\(n, p\) needs 1 ≤ p < n, got n=3, p=0",
            id="grassmann(3, 0)",
        ),
        pytest.param(lambda: ro.spd(0), r"spd\(n\) needs n ≥ 1, got 0", id="spd(0)"),
        pytest.param(
            lambda: ro.hyperbolic(0), r"hyperbolic\(n\) needs n ≥ 1, got 0", id="hyperbolic(0)"
        ),
        pytest.param(
            lambda: ro.hyperbolic(3, curvature=0.0),
            "the curvature must be negative and finite",
            id="hyperbolic(3, curvature=0.0)",
        ),
        pytest.param(
            lambda: ro.hyperbolic(3, curvature=0.5),
            "the curvature must be negative and finite",
            id="hyperbolic(3, curvature=0.5)",
        ),
        pytest.param(
            lambda: ro.hyperbolic(3, curvature=-np.inf),
            "the curvature must be negative and finite",
            id="hyperbolic(3, curvature=-np.inf)",
        ),
        pytest.param(
            lambda: ro.hyperbolic(3, curvature=np.nan),
            "the curvature must be negative and finite",
            id="hyperbolic(3, curvature=np.nan)",
        ),
        pytest.param(
            lambda: ro.oblique(1, 2),
            r"oblique\(n, p\) needs n ≥ 2 and p ≥ 1, got n=1, p=2",
            id="oblique(1, 2)",
        ),
        pytest.param(
            lambda: ro.oblique(3, 0),
            r"oblique\(n, p\) needs n ≥ 2 and p ≥ 1, got n=3, p=0",
            id="oblique(3, 0)",
        ),
    ],
)
def test_invalid_arguments_raise_value_error(
    factory: Callable[[], ro.Manifold], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        factory()
