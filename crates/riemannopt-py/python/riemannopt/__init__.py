"""RiemannOpt: Riemannian optimization in Rust."""

from riemannopt._native import (
    # Manifolds
    Manifold,
    sphere,
    stiefel,
    grassmann,
    euclidean,
    spd,
    hyperbolic,
    oblique,
    # Solvers
    Solver,
    sgd as SGD,
    adam as Adam,
    lbfgs as LBFGS,
    cg as CG,
    trust_region as TrustRegion,
    # Automatic differentiation
    AdSession,
    ScalarVar,
    VectorVar,
    MatrixVar,
    # Problems
    Problem,
    rayleigh_quotient,
    quadratic_cost,
    rosenbrock,
    brockett_cost,
    procrustes,
    # Preconditioners
    Preconditioner,
    # Results and stopping criteria
    SolverResult,
    StoppingCriterion,
    # Solving
    solve,
    # Threading
    disable_parallelism,
    enable_parallelism,
)

__all__ = [
    "Manifold", "sphere", "stiefel", "grassmann", "euclidean",
    "spd", "hyperbolic", "oblique",
    "SGD", "Adam", "LBFGS", "CG", "TrustRegion", "Solver",
    "AdSession", "ScalarVar", "VectorVar", "MatrixVar",
    "Problem", "rayleigh_quotient", "quadratic_cost", "rosenbrock",
    "brockett_cost", "procrustes", "Preconditioner",
    "SolverResult", "StoppingCriterion",
    "solve",
    "disable_parallelism", "enable_parallelism",
]
