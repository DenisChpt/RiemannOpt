"""Tests of the Python bindings.

The bindings are tested at the boundary between Python and Rust: argument
validation, array conversions, the dispatch of each solver, manifold and
problem to the Rust code, and what the results report. Expected values come
from the NumPy models of `support`. The mathematics behind the bindings
(geometry of the manifolds, derivatives of the problems and of the automatic
differentiation, convergence of the solvers) is tested in Rust, in the
`riemannopt-core` and `riemannopt-autodiff` crates.
"""

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """A generator with a fixed seed, created afresh for each test."""
    return np.random.default_rng(seed=0)
