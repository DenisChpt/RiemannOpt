"""RiemannOpt: Riemannian optimization in Rust.

``minimize`` minimises a cost function over a manifold. The cost is one of
the problems of ``riemannopt.problems``, or a function written with NumPy,
traced once into a graph that the solvers evaluate and differentiate in
Rust. Manifolds, solvers and preconditioners are classes of this package.
"""

from riemannopt import problems
from riemannopt._native import (
    LBFGS,
    SGD,
    SPD,
    Adam,
    ConjugateGradient,
    Euclidean,
    Grassmann,
    Hyperbolic,
    JacobiPreconditioner,
    LBFGSPreconditioner,
    Manifold,
    Newton,
    Oblique,
    Preconditioner,
    Problem,
    Solver,
    SolverResult,
    Sphere,
    Stiefel,
    TerminationReason,
    TrustRegion,
    disable_parallelism,
    enable_parallelism,
    minimize,
)
from riemannopt._tracing import Expression

__all__ = [
    "LBFGS",
    "SGD",
    "SPD",
    "Adam",
    "ConjugateGradient",
    "Euclidean",
    "Expression",
    "Grassmann",
    "Hyperbolic",
    "JacobiPreconditioner",
    "LBFGSPreconditioner",
    "Manifold",
    "Newton",
    "Oblique",
    "Preconditioner",
    "Problem",
    "Solver",
    "SolverResult",
    "Sphere",
    "Stiefel",
    "TerminationReason",
    "TrustRegion",
    "disable_parallelism",
    "enable_parallelism",
    "minimize",
    "problems",
]
