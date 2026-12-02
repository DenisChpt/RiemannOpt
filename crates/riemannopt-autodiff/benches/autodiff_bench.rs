//! The cost of automatic differentiation against analytic derivatives.
//!
//! Run with `cargo bench -p riemannopt-autodiff`. Each benchmark evaluates
//! the cost and the Riemannian gradient of the same function, written
//! analytically in `riemannopt-core`, recorded once into a function
//! (compiled), and recorded at every evaluation (dynamic).

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use riemannopt_autodiff::{AdSession, AutoDiffProblem, MVar, SVar, VVar};
use riemannopt_core::linalg::{FaerBackend, LinAlgBackend};
use riemannopt_core::manifold::{Manifold, Sphere, Stiefel};
use riemannopt_core::problem::Problem;
use riemannopt_core::problem::grassmann::BrockettCost;
use riemannopt_core::problem::sphere::RayleighQuotient;

type B = FaerBackend;
type Mat64 = <B as LinAlgBackend<f64>>::Matrix;

fn symmetric(n: usize) -> Mat64 {
	let mut rng = StdRng::seed_from_u64(0);
	let a = Mat64::from_fn(n, n, |_, _| StandardNormal.sample(&mut rng));
	Mat64::from_fn(n, n, |i, j| f64::midpoint(a[(i, j)], a[(j, i)]))
}

/// Benchmarks `cost_and_gradient` of `problem` at a random point.
fn bench<M: Manifold<f64>, P: Problem<f64, M>>(
	group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
	name: &str,
	n: usize,
	manifold: &M,
	problem: &P,
) {
	let mut x = manifold.allocate_point();
	manifold.random_point(&mut StdRng::seed_from_u64(1), &mut x);
	let mut gradient = manifold.allocate_tangent();
	let mut ws = problem.create_workspace(manifold, &x);
	let mut manifold_ws = manifold.create_workspace(&x);
	group.bench_with_input(BenchmarkId::new(name, n), &n, |b, _| {
		b.iter(|| {
			black_box(problem.cost_and_gradient(
				manifold,
				black_box(&x),
				&mut gradient,
				&mut ws,
				&mut manifold_ws,
			))
		});
	});
}

fn rayleigh_quotient(c: &mut Criterion) {
	let mut group = c.benchmark_group("rayleigh_quotient");
	for n in [10, 100, 500] {
		let a = symmetric(n);
		let sphere = Sphere::<f64, B>::new(n);
		let cost = |s: &mut AdSession<f64, B>, x: VVar| -> SVar {
			let a = s.constant_matrix(&a);
			let ax = s.mat_vec(a, x);
			s.dot(x, ax)
		};
		bench(
			&mut group,
			"analytic",
			n,
			&sphere,
			&RayleighQuotient::<f64, B>::new(a.clone()),
		);
		bench(
			&mut group,
			"compiled",
			n,
			&sphere,
			&AutoDiffProblem::new(cost),
		);
		bench(
			&mut group,
			"dynamic",
			n,
			&sphere,
			&AutoDiffProblem::dynamic(cost),
		);
	}
	group.finish();
}

fn brockett_cost(c: &mut Criterion) {
	let mut group = c.benchmark_group("brockett_cost");
	for n in [10, 100, 500] {
		let a = symmetric(n);
		let stiefel = Stiefel::<f64, B>::new(n, 5);
		let cost = |s: &mut AdSession<f64, B>, x: MVar| -> SVar {
			let a = s.constant_matrix(&a);
			let ax = s.matmul(a, x);
			let trace = s.dot(x, ax);
			s.neg(trace)
		};
		bench(
			&mut group,
			"analytic",
			n,
			&stiefel,
			&BrockettCost::<f64, B>::new(a.clone()),
		);
		bench(
			&mut group,
			"compiled",
			n,
			&stiefel,
			&AutoDiffProblem::new(cost),
		);
		bench(
			&mut group,
			"dynamic",
			n,
			&stiefel,
			&AutoDiffProblem::dynamic(cost),
		);
	}
	group.finish();
}

criterion_group!(benches, rayleigh_quotient, brockett_cost);
criterion_main!(benches);
