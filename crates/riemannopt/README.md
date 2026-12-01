# riemannopt

Facade of [RiemannOpt](https://github.com/DenisChpt/RiemannOpt): re-exports
`riemannopt-core` as `riemannopt::core` and, with the `autodiff` feature,
`riemannopt-autodiff` as `riemannopt::autodiff`. `riemannopt::prelude`
gathers the manifolds, problems, solvers and preconditioners.

Features: `faer-backend` (default) or `nalgebra-backend` for the linear
algebra, `autodiff` for automatic differentiation.

See the [workspace README](../../README.md) for an overview and an example.
