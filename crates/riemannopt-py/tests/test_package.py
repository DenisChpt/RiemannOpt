"""The public surface of the `riemannopt` package."""

import inspect

import pytest

import riemannopt as ro

CLASSES = [
    ro.Manifold,
    ro.Solver,
    ro.AdSession,
    ro.ScalarVar,
    ro.VectorVar,
    ro.MatrixVar,
    ro.Problem,
    ro.Preconditioner,
    ro.SolverResult,
    ro.StoppingCriterion,
]


def test_all_lists_the_public_names() -> None:
    public = {name for name in vars(ro) if not name.startswith("_")}
    assert set(ro.__all__) == public


def test_classes_belong_to_the_package() -> None:
    for cls in CLASSES:
        assert cls.__module__ == "riemannopt", cls


def test_every_public_function_and_class_is_documented() -> None:
    for name in ro.__all__:
        obj = getattr(ro, name)
        if inspect.isclass(obj) and obj in (ro.Solver, ro.Problem):
            # Created by factories, which carry the documentation.
            continue
        assert inspect.getdoc(obj), name


@pytest.mark.parametrize("base", [ro.Manifold, ro.Solver, ro.Preconditioner])
def test_base_classes_have_no_constructor(base: type) -> None:
    with pytest.raises(TypeError, match=f"cannot create 'riemannopt.{base.__name__}' instances"):
        base()
