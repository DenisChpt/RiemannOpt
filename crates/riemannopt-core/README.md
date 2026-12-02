# riemannopt-core

The mathematical core of [RiemannOpt](https://github.com/DenisChpt/RiemannOpt):
linear algebra backends, manifolds, cost functions, preconditioners and
solvers.

## Design

- **No allocation in the loops.** Every operation writes into a buffer given
  by the caller and takes its scratch space from a workspace created once
  (`Manifold::create_workspace`, `Problem::create_workspace`,
  `Preconditioner::create_workspace`), decompositions included. The tests
  count the allocations of every solver on every manifold.
- **No `Result` on the hot path.** Dimensions are checked by debug
  assertions; invalid configurations panic at construction.
- **Generic over the scalar and the backend.** Code is written for
  `T: Scalar` (`f32`, `f64`) and `B: LinAlgBackend<T>`: faer
  (`faer-backend`, default) or nalgebra (`nalgebra-backend`).

## Modules

| Module | Contents |
|---|---|
| `linalg` | vector, matrix and decomposition traits; faer and nalgebra backends |
| `manifold` | the `Manifold` trait and ten manifolds |
| `problem` | the `Problem` trait, the problems of each manifold, derivative checks, finite-difference Hessians |
| `preconditioner` | identity, Jacobi and L-BFGS preconditioners |
| `solver` | SGD, Adam, conjugate gradient, L-BFGS, trust regions, Newton; stopping criteria |

## Example

```rust
use riemannopt_core::linalg::{DefaultBackend, LinAlgBackend, MatrixOps, MatrixView};
use riemannopt_core::manifold::Stiefel;
use riemannopt_core::preconditioner::IdentityPreconditioner;
use riemannopt_core::problem::stiefel::OrthogonalProcrustes;
use riemannopt_core::solver::{LBFGS, LBFGSConfig, Solver, StoppingCriterion};

/// Recovers the rotation X* from B = A X*, minimising ½‖AX − B‖² over
/// St(3, 3), and returns ‖X − X*‖.
fn procrustes_error<B: LinAlgBackend<f64>>() -> f64 {
    let a = B::Matrix::from_fn(6, 3, |i, j| ((i * 3 + j) as f64).sin());
    // X* rotates the first two axes by a quarter turn.
    let x_star = B::Matrix::from_fn(3, 3, |i, j| match (i, j) {
        (0, 1) => -1.0,
        (1, 0) | (2, 2) => 1.0,
        _ => 0.0,
    });
    let mut b = B::Matrix::zeros(6, 3);
    b.gemm(1.0, a.as_view(), x_star.as_view(), 0.0);

    let problem = OrthogonalProcrustes::<f64, B>::new(a, b);
    let stiefel = Stiefel::<f64, B>::new(3, 3);
    let stop = StoppingCriterion::new().with_gradient_tolerance(1e-10);
    let x = LBFGS::new(LBFGSConfig::default())
        .solve(&problem, &stiefel, &B::Matrix::identity(3), &mut IdentityPreconditioner, &stop)
        .point;
    let mut error = x;
    error.sub_assign(&x_star);
    error.norm()
}

assert!(procrustes_error::<DefaultBackend>() < 1e-9);
```
