"""The public surface of the `riemannopt` package."""

import inspect
from types import ModuleType

import pytest

import riemannopt as ro

MODULES = pytest.mark.parametrize("module", [ro, ro.problems], ids=lambda m: m.__name__)


@MODULES
def test_all_lists_the_public_names(module: ModuleType) -> None:
    public = {name for name in vars(module) if not name.startswith("_")}
    assert set(module.__all__) == public


@MODULES
def test_classes_belong_to_their_module(module: ModuleType) -> None:
    for name in module.__all__:
        obj = getattr(module, name)
        if inspect.isclass(obj):
            assert obj.__module__ == module.__name__, name


@MODULES
def test_every_public_function_and_class_is_documented(module: ModuleType) -> None:
    for name in module.__all__:
        assert inspect.getdoc(getattr(module, name)), name


@pytest.mark.parametrize("base", [ro.Manifold, ro.Problem, ro.Solver, ro.Preconditioner])
def test_base_classes_have_no_constructor(base: type) -> None:
    with pytest.raises(TypeError, match=f"cannot create 'riemannopt.{base.__name__}' instances"):
        base()
