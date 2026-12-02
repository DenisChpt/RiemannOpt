"""Solvers, stopping criteria, preconditioners and results.

On ℝⁿ the retraction is x + v and the vector transport the identity, so the
iterates of SGD and Adam follow from their update formulas: comparing them
with NumPy checks that each parameter reaches the Rust solver.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import pytest

import riemannopt as ro
from support import (
    ROUNDING,
    Array,
    iterate,
    norm,
    symmetric_with_spectrum,
    unit_columns,
)


@dataclass(frozen=True)
class Instance:
    """A problem, the manifold it is minimised on and an initial point."""

    problem: ro.Problem
    manifold: ro.Manifold
    x0: Array

    @property
    def args(self) -> tuple[ro.Problem, ro.Manifold, Array]:
        """The positional arguments of `minimize`."""
        return self.problem, self.manifold, self.x0

    def iterate(
        self, solver: ro.Solver, iterations: int, preconditioner: ro.Preconditioner | None = None
    ) -> Array:
        return iterate(solver, self.problem, self.manifold, self.x0, iterations, preconditioner)


@dataclass(frozen=True)
class Quadratic(Instance):
    """f(x) = ½xᵀAx + bᵀx on ℝⁿ."""

    a: Array
    b: Array

    def gradient(self, x: Array) -> Array:
        return self.a @ x + self.b


@pytest.fixture
def quadratic(rng: np.random.Generator) -> Quadratic:
    """A quadratic on ℝ⁵ of condition number 10."""
    a = symmetric_with_spectrum(rng, np.geomspace(1.0, 10.0, 5))
    b = rng.standard_normal(5)
    return Quadratic(
        ro.problems.QuadraticCost(a, b, 0.0), ro.Euclidean(5), rng.standard_normal(5), a, b
    )


@pytest.fixture
def rayleigh(rng: np.random.Generator) -> Instance:
    """The Rayleigh quotient of a matrix of spectrum 1, …, 10 on the sphere.

    The minimum is 1 and the spectral gap 1, so a gradient norm of 1e-6
    puts the value within 1e-12 of the minimum.
    """
    a = symmetric_with_spectrum(rng, np.arange(1.0, 11.0))
    return Instance(
        ro.problems.RayleighQuotient(a), ro.Sphere(10), unit_columns(rng.standard_normal(10))
    )


def assert_same_point(actual: Array, expected: Array) -> None:
    np.testing.assert_allclose(actual, expected, rtol=ROUNDING, atol=ROUNDING)


# ── Parameters ────────────────────────────────────────────────────────


def test_sgd_steps_along_the_negative_gradient(quadratic: Quadratic) -> None:
    x = quadratic.x0
    for _ in range(3):
        x = x - 0.05 * quadratic.gradient(x)
    assert_same_point(quadratic.iterate(ro.SGD(learning_rate=0.05), 3), x)


def test_sgd_with_heavy_ball_momentum(quadratic: Quadratic) -> None:
    x, v = quadratic.x0, np.zeros(5)
    for _ in range(3):
        v = 0.6 * v + quadratic.gradient(x)
        x = x - 0.05 * v
    assert_same_point(quadratic.iterate(ro.SGD(learning_rate=0.05, momentum=0.6), 3), x)


def test_sgd_with_nesterov_momentum(quadratic: Quadratic) -> None:
    x, v = quadratic.x0, np.zeros(5)
    for _ in range(3):
        g = quadratic.gradient(x)
        v = 0.6 * v + g
        x = x - 0.05 * (g + 0.6 * v)
    solver = ro.SGD(learning_rate=0.05, momentum=0.6, nesterov=True)
    assert_same_point(quadratic.iterate(solver, 3), x)


def test_sgd_clips_the_gradient_norm(quadratic: Quadratic) -> None:
    clip = 0.1
    assert norm(quadratic.gradient(quadratic.x0)) > clip
    x = quadratic.x0
    for _ in range(3):
        g = quadratic.gradient(x)
        x = x - 0.05 * g * min(1.0, clip / norm(g))
    solver = ro.SGD(learning_rate=0.05, gradient_clip=clip)
    assert_same_point(quadratic.iterate(solver, 3), x)


def adam_iterates(
    quadratic: Quadratic, iterations: int, *, amsgrad: bool = False, clip: float = np.inf
) -> Array:
    """Riemannian Adam on ℝⁿ, with α = 0.1, β₁ = 0.8, β₂ = 0.9 and ε = 1e-3.

    It keeps a single second moment for the manifold, the running average of
    ‖g‖², and AMSGrad divides by the largest bias-corrected second moment.
    """
    x, m, v, v_max = quadratic.x0, np.zeros(5), 0.0, 0.0
    for k in range(1, iterations + 1):
        g = quadratic.gradient(x)
        g = g * min(1.0, clip / norm(g))
        m = 0.8 * m + 0.2 * g
        v = 0.9 * v + 0.1 * float(g @ g)
        v_hat = v / (1 - 0.9**k)
        if amsgrad:
            v_max = max(v_max, v_hat)
            v_hat = v_max
        x = x - 0.1 * (m / (1 - 0.8**k)) / (np.sqrt(v_hat) + 1e-3)
    return x


def adam(*, amsgrad: bool = False, gradient_clip: float | None = None) -> ro.Adam:
    """The solver of `adam_iterates`."""
    return ro.Adam(0.1, 0.8, 0.9, 1e-3, amsgrad=amsgrad, gradient_clip=gradient_clip)


def test_adam_update(quadratic: Quadratic) -> None:
    assert_same_point(quadratic.iterate(adam(), 3), adam_iterates(quadratic, 3))


def test_amsgrad_keeps_the_largest_second_moment(quadratic: Quadratic) -> None:
    # Adam's iterates approach the minimum of the quadratic and its
    # bias-corrected second moment decreases: AMSGrad then takes shorter
    # steps.
    expected = adam_iterates(quadratic, 8, amsgrad=True)
    assert not np.allclose(expected, adam_iterates(quadratic, 8))
    assert_same_point(quadratic.iterate(adam(amsgrad=True), 8), expected)


def test_adam_clips_the_gradient_norm(quadratic: Quadratic) -> None:
    clip = 0.1
    assert norm(quadratic.gradient(quadratic.x0)) > clip
    actual = quadratic.iterate(adam(gradient_clip=clip), 3)
    assert_same_point(actual, adam_iterates(quadratic, 3, clip=clip))


def test_lbfgs_memory_reaches_the_solver(quadratic: Quadratic) -> None:
    # The directions with one and five curvature pairs differ from the third
    # iteration on, when a second pair is stored.
    one, five = (quadratic.iterate(ro.LBFGS(memory=m), 4) for m in (1, 5))
    assert not np.allclose(one, five)


BetaRule = Literal[
    "fletcher-reeves", "polak-ribiere", "hestenes-stiefel", "dai-yuan", "hager-zhang", "liu-storey"
]
BETA_RULES: tuple[BetaRule, ...] = get_args(BetaRule)


def test_each_beta_rule_reaches_the_solver(rayleigh: Instance) -> None:
    # The rules differ through their denominators: ‖gₖ‖² (Polak–Ribière)
    # and −⟨dₖ, gₖ⟩ (Liu–Storey) agree while the directions are steepest
    # descents, as here until β, truncated at 0, first becomes positive.
    # The fifth iterates all differ.
    iterates = [rayleigh.iterate(ro.ConjugateGradient(beta_rule=rule), 5) for rule in BETA_RULES]
    for i, first in enumerate(iterates):
        for second in iterates[i + 1 :]:
            assert not np.allclose(first, second)


SOLVERS = pytest.mark.parametrize(
    "solver",
    [
        # Learning rates below 1/L for the Lipschitz constant L ≤ 2(10 − 1) of
        # the gradient of the Rayleigh quotient.
        pytest.param(lambda: ro.SGD(learning_rate=0.05), id="SGD"),
        pytest.param(lambda: ro.SGD(learning_rate=0.02, momentum=0.5), id="SGD-momentum"),
        pytest.param(lambda: ro.Adam(learning_rate=0.05), id="Adam"),
        pytest.param(ro.LBFGS, id="LBFGS"),
        *(
            pytest.param(lambda rule=rule: ro.ConjugateGradient(beta_rule=rule), id=f"CG-{rule}")
            for rule in BETA_RULES
        ),
        pytest.param(ro.TrustRegion, id="TrustRegion"),
        pytest.param(ro.Newton, id="Newton"),
    ],
)


@SOLVERS
def test_every_solver_reaches_the_gradient_tolerance(
    solver: Callable[[], ro.Solver], rayleigh: Instance
) -> None:
    result = ro.minimize(*rayleigh.args, solver=solver(), max_iterations=5000)
    assert result.termination_reason == ro.TerminationReason.CONVERGED
    assert result.converged
    assert result.gradient_norm is not None
    assert result.gradient_norm <= 1e-6
    assert result.value == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("solver", "text"),
    [
        (
            ro.SGD(),
            "SGD(learning_rate=0.01, momentum=0.0, nesterov=False, gradient_clip=None)",
        ),
        (
            ro.SGD(learning_rate=0.1, momentum=0.9, nesterov=True, gradient_clip=5.0),
            "SGD(learning_rate=0.1, momentum=0.9, nesterov=True, gradient_clip=5.0)",
        ),
        (
            ro.Adam(),
            "Adam(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, amsgrad=False, "
            "gradient_clip=None)",
        ),
        (
            ro.Adam(amsgrad=True, gradient_clip=2.0),
            "Adam(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08, amsgrad=True, "
            "gradient_clip=2.0)",
        ),
        (ro.LBFGS(memory=7), "LBFGS(memory=7)"),
        (ro.ConjugateGradient(), "ConjugateGradient(beta_rule='hestenes-stiefel')"),
        (
            ro.ConjugateGradient(beta_rule="dai-yuan"),
            "ConjugateGradient(beta_rule='dai-yuan')",
        ),
        (ro.TrustRegion(), "TrustRegion()"),
        (ro.Newton(), "Newton()"),
    ],
    ids=[
        "SGD",
        "SGD-arguments",
        "Adam",
        "Adam-arguments",
        "LBFGS",
        "CG",
        "CG-arguments",
        "TrustRegion",
        "Newton",
    ],
)
def test_solver_repr_is_the_call_that_created_it(solver: ro.Solver, text: str) -> None:
    assert repr(solver) == text
    assert repr(eval(text, vars(ro))) == text


@SOLVERS
def test_solvers_are_instances_of_their_class(solver: Callable[[], ro.Solver]) -> None:
    instance = solver()
    assert isinstance(instance, ro.Solver)
    assert type(instance).__name__ == repr(instance).split("(")[0]


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        pytest.param(
            lambda: ro.SGD(learning_rate=0.0),
            "learning_rate must be positive and finite, got 0",
            id="SGD(learning_rate=0.0)",
        ),
        pytest.param(
            lambda: ro.SGD(learning_rate=np.inf),
            "learning_rate must be positive and finite",
            id="SGD(learning_rate=np.inf)",
        ),
        pytest.param(
            lambda: ro.SGD(momentum=1.0),
            r"momentum must lie in \[0, 1\), got 1",
            id="SGD(momentum=1.0)",
        ),
        pytest.param(
            lambda: ro.SGD(momentum=-0.1),
            r"momentum must lie in \[0, 1\), got -0.1",
            id="SGD(momentum=-0.1)",
        ),
        pytest.param(
            lambda: ro.SGD(nesterov=True),
            "nesterov=True needs a positive momentum",
            id="SGD(nesterov=True)",
        ),
        pytest.param(
            lambda: ro.SGD(gradient_clip=0.0),
            "gradient_clip must be positive and finite",
            id="SGD(gradient_clip=0.0)",
        ),
        pytest.param(
            lambda: ro.Adam(learning_rate=-1.0),
            "learning_rate must be positive and finite",
            id="Adam(learning_rate=-1.0)",
        ),
        pytest.param(
            lambda: ro.Adam(beta1=1.0), r"beta1 must lie in \[0, 1\), got 1", id="Adam(beta1=1.0)"
        ),
        pytest.param(
            lambda: ro.Adam(beta2=np.nan),
            r"beta2 must lie in \[0, 1\), got NaN",
            id="Adam(beta2=np.nan)",
        ),
        pytest.param(
            lambda: ro.Adam(epsilon=0.0),
            "epsilon must be positive and finite, got 0",
            id="Adam(epsilon=0.0)",
        ),
        pytest.param(
            lambda: ro.Adam(gradient_clip=-1.0),
            "gradient_clip must be positive and finite, got -1",
            id="Adam(gradient_clip=-1.0)",
        ),
        pytest.param(lambda: ro.LBFGS(memory=0), "memory must be at least 1", id="LBFGS(memory=0)"),
        pytest.param(
            lambda: ro.ConjugateGradient(beta_rule="fletcher_reeves"),  # type: ignore[arg-type]
            "beta_rule must be one of 'fletcher-reeves', 'polak-ribiere', 'hestenes-stiefel', "
            "'dai-yuan', 'hager-zhang', 'liu-storey', got 'fletcher_reeves'",
            id="ConjugateGradient(beta_rule='fletcher_reeves')",
        ),
    ],
)
def test_invalid_solver_parameters_raise_value_error(
    factory: Callable[[], ro.Solver], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        factory()


# ── Stopping criteria ─────────────────────────────────────────────────
#
# Each criterion is tested alone, with an iteration budget that stops the
# solve should the criterion fail.

BUDGET = 10_000
CG = ro.ConjugateGradient()


def test_max_iterations(rayleigh: Instance) -> None:
    result = ro.minimize(*rayleigh.args, solver=CG, max_iterations=3, gradient_tolerance=None)
    assert result.termination_reason == ro.TerminationReason.MAX_ITERATIONS
    assert result.iterations == 3
    assert not result.converged


def test_gradient_tolerance(rayleigh: Instance) -> None:
    result = ro.minimize(*rayleigh.args, solver=CG, max_iterations=BUDGET, gradient_tolerance=1e-4)
    assert result.termination_reason == ro.TerminationReason.CONVERGED
    assert result.gradient_norm is not None
    assert result.gradient_norm <= 1e-4


def test_target_value(rayleigh: Instance) -> None:
    result = ro.minimize(
        *rayleigh.args,
        solver=CG,
        max_iterations=BUDGET,
        gradient_tolerance=None,
        target_value=1.5,
    )
    assert result.termination_reason == ro.TerminationReason.TARGET_REACHED
    assert result.value <= 1.5


def test_function_tolerance(rayleigh: Instance) -> None:
    result = ro.minimize(
        *rayleigh.args,
        solver=CG,
        max_iterations=BUDGET,
        gradient_tolerance=None,
        function_tolerance=1e-10,
    )
    assert result.termination_reason == ro.TerminationReason.FUNCTION_TOLERANCE
    assert result.converged


def test_step_tolerance(rayleigh: Instance) -> None:
    result = ro.minimize(
        *rayleigh.args,
        solver=CG,
        max_iterations=BUDGET,
        gradient_tolerance=None,
        step_tolerance=1e-8,
    )
    assert result.termination_reason == ro.TerminationReason.STEP_TOLERANCE
    assert result.converged


def test_max_function_evaluations(rayleigh: Instance) -> None:
    # The budget is checked between iterations: the last line search may
    # exceed it.
    result = ro.minimize(
        *rayleigh.args,
        solver=CG,
        max_iterations=BUDGET,
        gradient_tolerance=None,
        max_function_evaluations=7,
    )
    assert result.termination_reason == ro.TerminationReason.MAX_FUNCTION_EVALUATIONS
    assert result.function_evaluations >= 7


def test_max_time(rayleigh: Instance) -> None:
    result = ro.minimize(
        *rayleigh.args, solver=CG, max_iterations=BUDGET, gradient_tolerance=None, max_time=1e-9
    )
    assert result.termination_reason == ro.TerminationReason.MAX_TIME
    assert not result.converged


def test_a_non_finite_cost_stops_the_solve() -> None:
    problem = ro.problems.RayleighQuotient(np.array([[1.0, np.nan], [np.nan, 1.0]]))
    result = ro.minimize(problem, ro.Sphere(2), np.array([1.0, 0.0]))
    assert result.termination_reason == ro.TerminationReason.NUMERICAL_ERROR
    assert not result.converged


def test_the_defaults_are_lbfgs_1000_iterations_and_a_gradient_norm_of_1e_6(
    rayleigh: Instance,
) -> None:
    implicit = ro.minimize(*rayleigh.args)
    explicit = ro.minimize(
        *rayleigh.args, solver=ro.LBFGS(), max_iterations=1000, gradient_tolerance=1e-6
    )
    np.testing.assert_array_equal(implicit.point, explicit.point)
    assert implicit.iterations == explicit.iterations


def test_without_x0_the_solve_starts_from_a_random_point(rayleigh: Instance) -> None:
    problem, sphere, _ = rayleigh.args
    starts = [ro.minimize(problem, sphere, max_iterations=0).point for _ in range(2)]
    assert not np.array_equal(starts[0], starts[1])
    for start in starts:
        assert norm(start) == pytest.approx(1.0, abs=ROUNDING)
    result = ro.minimize(problem, sphere, max_iterations=BUDGET)
    assert result.value == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("solve", "message"),
    [
        pytest.param(
            lambda i: ro.minimize(*i.args, gradient_tolerance=-1.0),
            "gradient_tolerance must be positive and finite, got -1",
            id="gradient_tolerance=-1.0",
        ),
        pytest.param(
            lambda i: ro.minimize(*i.args, function_tolerance=0.0),
            "function_tolerance must be positive and finite, got 0",
            id="function_tolerance=0.0",
        ),
        pytest.param(
            lambda i: ro.minimize(*i.args, step_tolerance=np.nan),
            "step_tolerance must be positive and finite, got NaN",
            id="step_tolerance=np.nan",
        ),
        pytest.param(
            lambda i: ro.minimize(*i.args, max_time=np.inf),
            "max_time must be positive and finite, got inf",
            id="max_time=np.inf",
        ),
        pytest.param(
            lambda i: ro.minimize(*i.args, max_iterations=None, gradient_tolerance=None),
            "at least one stopping criterion is required",
            id="max_iterations=None, gradient_tolerance=None",
        ),
    ],
)
def test_invalid_criteria_raise_value_error(
    solve: Callable[[Instance], ro.SolverResult], message: str, rayleigh: Instance
) -> None:
    with pytest.raises(ValueError, match=message):
        solve(rayleigh)


# ── Preconditioners ───────────────────────────────────────────────────


def test_jacobi_divides_the_gradient_by_the_diagonal(
    quadratic: Quadratic, rng: np.random.Generator
) -> None:
    diagonal = rng.uniform(1.0, 3.0, 5)
    x = quadratic.x0
    for _ in range(3):
        x = x - 0.05 * quadratic.gradient(x) / diagonal
    pre = ro.JacobiPreconditioner(diagonal)
    assert_same_point(quadratic.iterate(ro.SGD(learning_rate=0.05), 3, pre), x)


def test_jacobi_floor_bounds_the_diagonal_from_below(quadratic: Quadratic) -> None:
    diagonal = np.array([1e-9, 2.0, 1e-9, 2.0, 2.0])
    step = quadratic.gradient(quadratic.x0) / np.maximum(diagonal, 0.5)
    pre = ro.JacobiPreconditioner(diagonal, floor=0.5)
    actual = quadratic.iterate(ro.SGD(learning_rate=0.05), 1, pre)
    assert_same_point(actual, quadratic.x0 - 0.05 * step)


def test_jacobi_matrix_diagonal_scales_each_entry(rng: np.random.Generator) -> None:
    # One SGD step on the oblique manifold: X − η P(P(∇f) ⊘ D), whose
    # columns are then normalised. Entry (i, j) of D must scale entry (i, j)
    # of the gradient: a transposed reading of D would give another point.
    a = symmetric_with_spectrum(rng, np.arange(1.0, 5.0))
    x0 = unit_columns(rng.standard_normal((4, 3)))
    diagonal = rng.uniform(1.0, 3.0, (4, 3))

    def project(v: Array) -> Array:
        return v - x0 * np.sum(x0 * v, axis=0)

    expected = unit_columns(x0 - 0.1 * project(project(-2 * a @ x0) / diagonal))
    brockett = Instance(ro.problems.BrockettCost(a), ro.Oblique(4, 3), x0)
    for layout in (np.ascontiguousarray, np.asfortranarray):
        pre = ro.JacobiPreconditioner(layout(diagonal))
        assert_same_point(brockett.iterate(ro.SGD(learning_rate=0.1), 1, pre), expected)


@pytest.mark.parametrize("solver", [ro.Adam, ro.LBFGS])
def test_adam_and_lbfgs_ignore_the_preconditioner(
    solver: Callable[[], ro.Solver], quadratic: Quadratic
) -> None:
    plain = quadratic.iterate(solver(), 20)
    jacobi = ro.JacobiPreconditioner(np.arange(1.0, 6.0))
    np.testing.assert_array_equal(quadratic.iterate(solver(), 20, jacobi), plain)


@pytest.mark.parametrize("solver", [ro.ConjugateGradient, ro.TrustRegion, ro.Newton])
def test_lbfgs_preconditioner(solver: Callable[[], ro.Solver], rayleigh: Instance) -> None:
    pre = ro.LBFGSPreconditioner(memory=5)
    first = ro.minimize(*rayleigh.args, solver=solver(), preconditioner=pre)
    assert first.termination_reason == ro.TerminationReason.CONVERGED
    # The curvature pairs start empty at each solve.
    again = ro.minimize(*rayleigh.args, solver=solver(), preconditioner=pre)
    np.testing.assert_array_equal(again.point, first.point)


@pytest.mark.parametrize(
    ("preconditioner", "text"),
    [
        (ro.LBFGSPreconditioner(), "LBFGSPreconditioner(memory=10, initial_scale=None)"),
        (
            ro.LBFGSPreconditioner(memory=3, initial_scale=0.5),
            "LBFGSPreconditioner(memory=3, initial_scale=0.5)",
        ),
        (
            ro.JacobiPreconditioner(np.ones((4, 2))),
            "JacobiPreconditioner(<array of shape (4, 2)>, floor=1e-12)",
        ),
    ],
    ids=["lbfgs", "lbfgs-arguments", "jacobi"],
)
def test_preconditioner_repr_is_the_call_that_created_it(
    preconditioner: ro.Preconditioner, text: str
) -> None:
    assert repr(preconditioner) == text


def test_jacobi_diagonal_must_have_the_shape_of_the_points() -> None:
    pre = ro.JacobiPreconditioner(np.ones(5))
    with pytest.raises(
        ValueError, match=r"the Jacobi diagonal has shape \(5,\), but the points have shape \(6,\)"
    ):
        ro.minimize(
            ro.problems.Rosenbrock(), ro.Euclidean(6), np.zeros(6), solver=CG, preconditioner=pre
        )


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        pytest.param(
            lambda: ro.LBFGSPreconditioner(memory=0),
            "memory must be at least 1",
            id="LBFGSPreconditioner(memory=0)",
        ),
        pytest.param(
            lambda: ro.LBFGSPreconditioner(initial_scale=0.0),
            "initial_scale must be positive and finite",
            id="LBFGSPreconditioner(initial_scale=0.0)",
        ),
        pytest.param(
            lambda: ro.JacobiPreconditioner(np.array([1.0, 0.0])),
            "the diagonal entries must be positive and finite",
            id="JacobiPreconditioner(np.array([1.0, 0.0]))",
        ),
        pytest.param(
            lambda: ro.JacobiPreconditioner(np.array([1.0, np.inf])),
            "the diagonal entries must be positive and finite",
            id="JacobiPreconditioner(np.array([1.0, np.inf]))",
        ),
        pytest.param(
            lambda: ro.JacobiPreconditioner(np.ones((2, 2, 2))),
            "the diagonal must be 1-D or 2-D, got 3-D",
            id="JacobiPreconditioner(np.ones((2, 2, 2)))",
        ),
        pytest.param(
            lambda: ro.JacobiPreconditioner(np.ones(2), floor=0.0),
            "floor must be positive and finite",
            id="JacobiPreconditioner(np.ones(2), floor=0.0)",
        ),
    ],
)
def test_invalid_preconditioners_raise_value_error(
    factory: Callable[[], ro.Preconditioner], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        factory()


# ── Results ───────────────────────────────────────────────────────────


def test_result_counts(rayleigh: Instance) -> None:
    result = ro.minimize(*rayleigh.args, max_iterations=5, gradient_tolerance=None)
    assert result.iterations == 5
    # One evaluation at x0, then at least one per iteration.
    assert result.function_evaluations >= 6
    assert result.gradient_evaluations >= 6
    assert result.duration >= 0.0


def test_result_point_is_a_writable_array_converted_once(rayleigh: Instance) -> None:
    result = ro.minimize(*rayleigh.args, max_iterations=5, gradient_tolerance=None)
    assert result.point is result.point
    assert result.point.flags.c_contiguous
    assert result.point.flags.writeable


def test_result_repr(rayleigh: Instance) -> None:
    result = ro.minimize(*rayleigh.args, max_iterations=5, gradient_tolerance=None)
    assert repr(result) == (
        f"SolverResult(termination_reason=TerminationReason.MAX_ITERATIONS, "
        f"value={result.value!r}, iterations=5, duration={result.duration:.3f}s)"
    )


REASONS = [
    "CONVERGED",
    "TARGET_REACHED",
    "FUNCTION_TOLERANCE",
    "STEP_TOLERANCE",
    "MAX_ITERATIONS",
    "MAX_TIME",
    "MAX_FUNCTION_EVALUATIONS",
    "LINE_SEARCH_FAILED",
    "TRUST_REGION_COLLAPSED",
    "NUMERICAL_ERROR",
]


def test_termination_reasons_are_distinct_named_constants() -> None:
    reasons = [getattr(ro.TerminationReason, name) for name in REASONS]
    assert len(set(reasons)) == len(REASONS)
    for name, reason in zip(REASONS, reasons, strict=True):
        assert repr(reason) == f"TerminationReason.{name}"
        assert reason == getattr(ro.TerminationReason, name)


# ── Solves ────────────────────────────────────────────────────────────


@SOLVERS
def test_solvers_are_reusable(solver: Callable[[], ro.Solver], rayleigh: Instance) -> None:
    reused = solver()
    first, second = (rayleigh.iterate(reused, 20) for _ in range(2))
    np.testing.assert_array_equal(second, first)


def test_concurrent_solves_share_their_arguments(rayleigh: Instance) -> None:
    # `minimize` releases the GIL: the solves below run in parallel on the same
    # solver, preconditioner, problem and manifold objects.
    starts = [unit_columns(rayleigh.x0 + 0.1 * k) for k in range(8)]
    solver, pre = ro.ConjugateGradient(), ro.LBFGSPreconditioner()

    def run(start: Array) -> Array:
        return iterate(solver, rayleigh.problem, rayleigh.manifold, start, 30, pre)

    sequential = [run(start) for start in starts]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(run, starts))
    for actual, expected in zip(concurrent, sequential, strict=True):
        np.testing.assert_array_equal(actual, expected)
