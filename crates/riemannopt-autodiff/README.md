# riemannopt-autodiff

Reverse-mode automatic differentiation for
[RiemannOpt](https://github.com/DenisChpt/RiemannOpt).

An `AdSession` records operations on scalar, vector and matrix variables:
recording checks the shapes and appends an instruction, and the values are
computed on demand. A recording is evaluated in one of two ways:

- by the session itself, which evaluates and differentiates what it records
  and records again after a reset: the cost may read the values of its input
  and branch on them;
- by a `Function`, which compiles a recording once. Constants, and the values
  computed from them alone, are computed once and kept; the instructions the
  output does not depend on are dropped; every evaluation replays the rest.

Either way only the values that depend on an input are differentiated, and
once the memory has the size of the recording nothing is allocated. A compiled
gradient costs about twice the evaluation of the cost, the price of the
reverse mode.

`AutoDiffProblem` turns a closure recording the cost into a `Problem` for any
solver, on manifolds of vectors, of matrices, and on products of them. It
compiles the cost once per solve, or records it at every evaluation for costs
that branch on values. Its Hessian-vector products are central differences of
the exact gradient.

```rust
use riemannopt_autodiff::{AutoDiffProblem, VVar};
use riemannopt_core::linalg::{DefaultBackend, Mat, MatrixOps, Vec, VectorOps};
use riemannopt_core::manifold::Sphere;
use riemannopt_core::preconditioner::IdentityPreconditioner;
use riemannopt_core::solver::{Solver, StoppingCriterion, TrustRegion};

// f(x) = xᵀAx + Σ softplus(xᵢ) on the unit sphere of ℝ³, A = diag(3, 1, 2).
let a = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { [3.0, 1.0, 2.0][i] } else { 0.0 });
let problem = AutoDiffProblem::<f64, DefaultBackend, VVar, _>::new(move |s, x| {
    let a = s.constant_matrix(&a);
    let ax = s.mat_vec(a, x);
    let quadratic = s.dot(x, ax);
    let zero = s.constant_scalar(0.0);
    let softplus = s.ln_add_exp(zero, x);
    let smooth = s.sum(softplus);
    s.add(quadratic, smooth)
});
let sphere = Sphere::<f64, DefaultBackend>::new(3);
let x0 = Vec::<f64>::from_fn(3, |_| 3f64.sqrt().recip());
let stop = StoppingCriterion::new().with_gradient_tolerance(1e-10);

let result = TrustRegion::with_default_config()
    .solve(&problem, &sphere, &x0, &mut IdentityPreconditioner, &stop);
assert!(result.termination_reason.is_success());
```

The operations are defined once by `Operation`, for the typed methods of the
session and for interpreters, which record them by value with
`AdSession::apply`:

- functions applied entry-wise to scalars, vectors and matrices (`exp`,
  `ln`, `ln_1p`, `exp_m1`, `sqrt`, `abs`, `square`, `sin`, `cos`, `tanh`);
- functions of two arguments with scalar broadcasting (`add`, `sub`, `mul`,
  `div`, `powf`, `max`, `min`, `ln_add_exp`);
- reductions: sums, inner products, norms, traces, row and column sums;
- linear algebra: products of matrices and vectors, transposes, outer
  products;
- indexing: entries, rows and columns.

At a point where a function is not differentiable, its derivative is the
subgradient of minimum norm: 0 for |x| at 0, ½ for each argument of `max` and
`min` when they are equal.
