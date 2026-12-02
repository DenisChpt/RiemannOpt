# RiemannOpt

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**RiemannOpt** is a library for optimisation on Riemannian manifolds, written
in Rust with Python bindings. Manifolds, cost functions and solvers write into
buffers allocated before the optimisation loop: the loops make no heap
allocation, which the test suite checks for every solver on every manifold.

## Manifolds

| Manifold | Points | Retraction | Vector transport |
|---|---|---|---|
| `Euclidean` | ℝⁿ | x + v | identity |
| `Sphere` | unit vectors of ℝⁿ | (x + v)/‖x + v‖ | parallel transport |
| `Stiefel` | n×p matrices with orthonormal columns | Q factor of X + V | projection |
| `Grassmann` | p-dimensional subspaces of ℝⁿ | Q factor of Y + V | projection |
| `Oblique` | n×p matrices with unit columns | column-wise sphere | parallel transport |
| `SPD` | symmetric positive definite matrices, affine-invariant metric | P + V + ½VP⁻¹V | identity (exact parallel transport available) |
| `Hyperbolic` | Poincaré ball of curvature −c | exponential map | parallel transport |
| `FixedRank` | m×n matrices of rank k, as U diag(σ) Vᵀ | truncated SVD of X + V | projection |
| `PSDCone` | positive semidefinite matrices (interior), flat metric | projection onto the cone | identity |
| `Product` | pairs of points of two manifolds | componentwise | componentwise |

Each manifold also provides the inverse of its retraction, the conversion of
Euclidean gradients and Hessian-vector products to Riemannian ones, and the
geodesic distance.

## Solvers

| Solver | Method |
|---|---|
| `SGD` | gradient descent with a step schedule, heavy-ball or Nesterov momentum |
| `Adam` | Riemannian Adam and AMSGrad (Bécigneul & Ganea, 2019) |
| `ConjugateGradient` | six β formulas, the line search of Hager and Zhang (CG_DESCENT) |
| `LBFGS` | limited-memory BFGS with a strong Wolfe line search |
| `TrustRegion` | Riemannian trust regions with a truncated CG (Steihaug–Toint) |
| `Newton` | inexact Newton with a truncated CG and Armijo backtracking |

SGD, conjugate gradient, trust regions and Newton accept a preconditioner
(Jacobi, L-BFGS). Every solve stops on the first of the criteria given
(iterations, time, cost evaluations, gradient norm, decrease of the cost,
step length, target value) and reports why it stopped.

## Problems

The library includes Rayleigh quotients, Max-Cut relaxations and spherical
k-means on the sphere; Procrustes, ICA and the Brockett cost on the Stiefel
and Grassmann manifolds, with robust PCA; the Fréchet mean, metric learning
and Gaussian mixture covariances on SPD matrices; Poincaré embeddings and
hyperbolic logistic regression; dictionary learning, ICA and phase retrieval
on the oblique manifold; matrix completion and sensing at fixed rank; the
nearest correlation matrix and a Max-Cut SDP on the PSD cone; pose
estimation and coupled factorisations on products; and Rosenbrock,
Rastrigin, ridge and logistic regression in ℝⁿ. Their gradients and Hessians
are checked against finite differences.

Cost functions of your own implement the `Problem` trait, or are written with
the reverse-mode automatic differentiation of `riemannopt-autodiff`.

## Example

```rust
use riemannopt::core::linalg::{DefaultBackend, LinAlgBackend, MatrixOps, VectorOps};
use riemannopt::prelude::*;

/// The smallest eigenvalue of A = diag(1, …, n), as the minimum of xᵀAx on
/// the unit sphere.
fn smallest_eigenvalue<B: LinAlgBackend<f64>>(n: usize) -> f64 {
    let a = B::Matrix::from_fn(n, n, |i, j| if i == j { (i + 1) as f64 } else { 0.0 });
    let problem = RayleighQuotient::<f64, B>::new(a);
    let sphere = Sphere::<f64, B>::new(n);
    let x0 = B::Vector::from_fn(n, |_| (n as f64).sqrt().recip());
    let stop = StoppingCriterion::new().with_gradient_tolerance(1e-10);

    let mut solver = TrustRegion::new(TrustRegionConfig::default());
    let result = solver.solve(&problem, &sphere, &x0, &mut IdentityPreconditioner, &stop);
    assert!(result.termination_reason.is_success());
    result.value
}

assert!((smallest_eigenvalue::<DefaultBackend>(10) - 1.0).abs() < 1e-12);
```

The same from Python:

```python
import numpy as np
import riemannopt as ro

a = np.diag(np.arange(1.0, 11.0))
x0 = np.full(10, 10**-0.5)
result = ro.minimize(
    ro.problems.RayleighQuotient(a),
    ro.Sphere(10),
    x0,
    solver=ro.TrustRegion(),
    gradient_tolerance=1e-10,
)
assert abs(result.value - 1.0) < 1e-12
```

A cost function written with NumPy is traced: `minimize` calls it once, on
an `Expression` standing for the point, and the solver evaluates and
differentiates the recorded operations in Rust, without the GIL and without
calling back into Python.

```python
import numpy as np
import riemannopt as ro

a = np.diag(np.arange(1.0, 6.0))
result = ro.minimize(lambda x: -np.trace(x.T @ a @ x), ro.Stiefel(5, 2))
assert abs(result.value + 9.0) < 1e-9
```

## Crates

```text
crates/
├── riemannopt-core      # linear algebra backends, manifolds, problems, solvers
├── riemannopt-autodiff  # reverse-mode automatic differentiation
├── riemannopt-py        # Python bindings (PyO3, rust-numpy)
└── riemannopt           # facade re-exporting the two first
```

Linear algebra goes through the `LinAlgBackend` trait: faer by default,
nalgebra with the `nalgebra-backend` feature (whose decompositions allocate).

## Development

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features
cargo test --workspace --all-features

uv run ruff format --check
uv run ruff check
uv run mypy                               # the package and its tests
uv run python -m mypy.stubtest riemannopt # the stubs, against the module
uv run pytest
```

The Rust tests check the mathematics: the geometry of the manifolds, the
derivatives of the problems and of the automatic differentiation, the
convergence of the solvers, and the absence of allocations in their loops.
The Python tests check the bindings at their boundary (validation, array
conversions, dispatch to the Rust code, parameters of the solvers, tracing
of cost functions) against NumPy references. `uv run` builds the extension module into the environment,
and rebuilds it whenever the Rust sources change.

Rust 1.100 or later, Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

## License

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@software{riemannopt2025,
  author = {Chaput, Denis},
  title = {RiemannOpt: Riemannian Optimization in Rust},
  year = {2025},
  url = {https://github.com/DenisChpt/RiemannOpt}
}
```
