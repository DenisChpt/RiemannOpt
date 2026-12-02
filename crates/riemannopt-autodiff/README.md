# riemannopt-autodiff

Reverse-mode automatic differentiation for
[RiemannOpt](https://github.com/DenisChpt/RiemannOpt).

An `AdSession` records operations on scalar, vector and matrix variables,
computing their values as it goes, and back-propagates the adjoint of a
scalar through the recorded tape. Values and adjoints live in arenas that a
reset rewinds without freeing: once a first evaluation has sized them,
recording and differentiating the same cost allocate nothing.

`AutoDiffProblem` (vector points) and `AutoDiffMatProblem` (matrix points)
turn a closure recording the cost into a `Problem` for any solver. Their
Hessian-vector products are central differences of the exact gradient.

```rust
use riemannopt_autodiff::AutoDiffProblem;
use riemannopt_core::linalg::{DefaultBackend, Mat, MatrixOps, Vec, VectorOps};
use riemannopt_core::manifold::Sphere;
use riemannopt_core::preconditioner::IdentityPreconditioner;
use riemannopt_core::solver::{LBFGS, LBFGSConfig, Solver, StoppingCriterion};

// f(x) = xᵀAx on the unit sphere of ℝ³, A = diag(3, 1, 2).
let a = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { [3.0, 1.0, 2.0][i] } else { 0.0 });
let problem = AutoDiffProblem::<f64, DefaultBackend, _>::new(move |s, x| {
    let a = s.constant_matrix(&a);
    let ax = s.mat_vec(a, x);
    s.dot(x, ax)
});
let sphere = Sphere::<f64, DefaultBackend>::new(3);
let x0 = Vec::<f64>::from_fn(3, |_| 3f64.sqrt().recip());
let stop = StoppingCriterion::new().with_gradient_tolerance(1e-10);

let result = LBFGS::new(LBFGSConfig::default())
    .solve(&problem, &sphere, &x0, &mut IdentityPreconditioner, &stop);
assert!((result.value - 1.0).abs() < 1e-10);
```

Operations: scalar arithmetic, `exp`, `ln`, `sqrt`, `sin`, `cos`, `abs`,
powers; vector sums, entry-wise products, scaling, dot products and norms;
matrix sums, scaling, products, matrix-vector products, transposes, traces
and Frobenius products; affine maps Ax + b and quadratic forms xᵀAx.
