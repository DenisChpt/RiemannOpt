"""Built-in cost functions, whose gradients and Hessians are written in Rust.

Each problem is defined on the points of given shapes, and minimised with
``riemannopt.minimize`` on any manifold of such points.
"""

from riemannopt._native import (
    BrockettCost,
    OrthogonalProcrustes,
    QuadraticCost,
    RayleighQuotient,
    Rosenbrock,
)

__all__ = [
    "BrockettCost",
    "OrthogonalProcrustes",
    "QuadraticCost",
    "RayleighQuotient",
    "Rosenbrock",
]
