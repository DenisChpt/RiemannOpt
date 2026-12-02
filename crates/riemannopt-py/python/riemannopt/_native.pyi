"""Type stubs of the extension module, documented in its docstrings."""

from collections.abc import Callable
from typing import ClassVar, Literal, TypeAlias, final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing_extensions import disjoint_base

from riemannopt._tracing import Expression

_Array = NDArray[np.float64]

__all__ = [
    "LBFGS",
    "OPERATIONS",
    "SGD",
    "SPD",
    "Adam",
    "BrockettCost",
    "ConjugateGradient",
    "Euclidean",
    "Graph",
    "Grassmann",
    "Hyperbolic",
    "JacobiPreconditioner",
    "LBFGSPreconditioner",
    "Manifold",
    "Newton",
    "Node",
    "Oblique",
    "OrthogonalProcrustes",
    "Preconditioner",
    "Problem",
    "QuadraticCost",
    "RayleighQuotient",
    "Rosenbrock",
    "Solver",
    "SolverResult",
    "Sphere",
    "Stiefel",
    "TerminationReason",
    "TrustRegion",
    "disable_parallelism",
    "enable_parallelism",
    "minimize",
]

# ── Manifolds ─────────────────────────────────────────────────────────

@disjoint_base
class Manifold:
    @property
    def dimension(self) -> int: ...
    @property
    def point_shape(self) -> tuple[int, ...]: ...
    def random_point(self, seed: int | None = None) -> _Array: ...

@final
class Euclidean(Manifold):
    def __new__(cls, n: int) -> Euclidean: ...

@final
class Sphere(Manifold):
    def __new__(cls, n: int) -> Sphere: ...

@final
class Stiefel(Manifold):
    def __new__(cls, n: int, p: int) -> Stiefel: ...

@final
class Grassmann(Manifold):
    def __new__(cls, n: int, p: int) -> Grassmann: ...

@final
class Oblique(Manifold):
    def __new__(cls, n: int, p: int) -> Oblique: ...

@final
class SPD(Manifold):
    def __new__(cls, n: int) -> SPD: ...

@final
class Hyperbolic(Manifold):
    def __new__(cls, n: int, curvature: float = -1.0) -> Hyperbolic: ...

# ── Solvers ───────────────────────────────────────────────────────────

@disjoint_base
class Solver: ...

@final
class SGD(Solver):
    def __new__(
        cls,
        learning_rate: float = 0.01,
        momentum: float = 0.0,
        nesterov: bool = False,
        gradient_clip: float | None = None,
    ) -> SGD: ...

@final
class Adam(Solver):
    def __new__(
        cls,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        amsgrad: bool = False,
        gradient_clip: float | None = None,
    ) -> Adam: ...

@final
class LBFGS(Solver):
    def __new__(cls, memory: int = 10) -> LBFGS: ...

_BetaRule: TypeAlias = Literal[
    "fletcher-reeves", "polak-ribiere", "hestenes-stiefel", "dai-yuan", "hager-zhang", "liu-storey"
]

@final
class ConjugateGradient(Solver):
    def __new__(cls, beta_rule: _BetaRule = "hestenes-stiefel") -> ConjugateGradient: ...

@final
class TrustRegion(Solver):
    def __new__(cls) -> TrustRegion: ...

@final
class Newton(Solver):
    def __new__(cls) -> Newton: ...

# ── Graphs of traced cost functions ───────────────────────────────────

OPERATIONS: frozenset[str]

@final
class Node:
    @property
    def shape(self) -> tuple[int, ...]: ...

@final
class Graph:
    def __new__(cls) -> Graph: ...
    def input(self, shape: list[int]) -> Node: ...
    def constant(self, value: ArrayLike) -> Node: ...
    def apply(self, name: str, *operands: Node) -> Node: ...
    def element(self, a: Node, i: int) -> Node: ...
    def matrix_element(self, a: Node, i: int, j: int) -> Node: ...
    def column(self, a: Node, j: int) -> Node: ...
    def row(self, a: Node, i: int) -> Node: ...
    def build_problem(self, loss: Node, description: str) -> Problem: ...

# ── Problems ──────────────────────────────────────────────────────────

@disjoint_base
class Problem: ...

@final
class RayleighQuotient(Problem):
    def __new__(cls, a: ArrayLike) -> RayleighQuotient: ...

@final
class QuadraticCost(Problem):
    def __new__(cls, a: ArrayLike, b: ArrayLike, c: float = 0.0) -> QuadraticCost: ...

@final
class Rosenbrock(Problem):
    def __new__(cls) -> Rosenbrock: ...

@final
class BrockettCost(Problem):
    def __new__(cls, a: ArrayLike) -> BrockettCost: ...

@final
class OrthogonalProcrustes(Problem):
    def __new__(cls, a: ArrayLike, b: ArrayLike) -> OrthogonalProcrustes: ...

# ── Preconditioners ───────────────────────────────────────────────────

@disjoint_base
class Preconditioner: ...

@final
class JacobiPreconditioner(Preconditioner):
    def __new__(cls, diagonal: ArrayLike, floor: float = 1e-12) -> JacobiPreconditioner: ...

@final
class LBFGSPreconditioner(Preconditioner):
    def __new__(
        cls, memory: int = 10, initial_scale: float | None = None
    ) -> LBFGSPreconditioner: ...

# ── Minimisation ──────────────────────────────────────────────────────

def minimize(
    cost: Problem | Callable[[Expression], object],
    manifold: Manifold,
    x0: ArrayLike | None = None,
    *,
    solver: Solver | None = None,
    preconditioner: Preconditioner | None = None,
    max_iterations: int | None = 1000,
    gradient_tolerance: float | None = 1e-6,
    function_tolerance: float | None = None,
    step_tolerance: float | None = None,
    target_value: float | None = None,
    max_time: float | None = None,
    max_function_evaluations: int | None = None,
) -> SolverResult: ...

@final
class TerminationReason:
    CONVERGED: ClassVar[TerminationReason]
    TARGET_REACHED: ClassVar[TerminationReason]
    FUNCTION_TOLERANCE: ClassVar[TerminationReason]
    STEP_TOLERANCE: ClassVar[TerminationReason]
    MAX_ITERATIONS: ClassVar[TerminationReason]
    MAX_TIME: ClassVar[TerminationReason]
    MAX_FUNCTION_EVALUATIONS: ClassVar[TerminationReason]
    LINE_SEARCH_FAILED: ClassVar[TerminationReason]
    TRUST_REGION_COLLAPSED: ClassVar[TerminationReason]
    NUMERICAL_ERROR: ClassVar[TerminationReason]
    def __eq__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...

@final
class SolverResult:
    @property
    def point(self) -> _Array: ...
    @property
    def value(self) -> float: ...
    @property
    def gradient_norm(self) -> float | None: ...
    @property
    def iterations(self) -> int: ...
    @property
    def function_evaluations(self) -> int: ...
    @property
    def gradient_evaluations(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def duration(self) -> float: ...
    @property
    def termination_reason(self) -> TerminationReason: ...

# ── Threading ─────────────────────────────────────────────────────────

def disable_parallelism() -> None: ...
def enable_parallelism() -> None: ...
