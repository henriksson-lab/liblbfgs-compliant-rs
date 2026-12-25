# liblbfgs-compliant-rs

Faithful pure-Rust implementation of the [libLBFGS](https://github.com/chokkan/liblbfgs) optimization library. No C compiler or external dependencies required.

The API is based on the code from https://github.com/messense/liblbfgs-sys, so this crate should be a drop-in replacement

* 2026-08-01: CI added
* 2026-05-23: Renewed audit, no serious issues found but SIMD disabled by default as better for reproducibility. Benchmark made more faithful
* 2026-05-16: Appears to be a faithful translation

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## Precision

Note that there is a feature "simd". Enabling it makes this crate produce different results from the original liblbfgs - possibly even more precise results.
However, this depends on compiler settings, and compiler, used for liblbfgs. SIMD is therefore opt-in and disabled by default.

With SIMD enabled, this crate may be faster than the original C code for larger problems, but exact
performance depends on CPU, compiler, and whether the C build uses SIMD. See the benchmark section
below for one measured run.

## Usage

Add to your `Cargo.toml`:

```toml
[dependencies]
liblbfgs-compliant-rs = "0.1"
```

### Minimize the Rosenbrock function

```rust
use liblbfgs_compliant_rs::*;

fn main() {
    let mut x = vec![-1.2, 1.0];

    let result = lbfgs(
        &mut x,
        |x, g, _step| {
            // Objective: f(x,y) = (1-x)^2 + 100*(y-x^2)^2
            let f = (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
            // Gradient
            g[0] = -2.0 * (1.0 - x[0]) + 200.0 * (x[1] - x[0] * x[0]) * (-2.0 * x[0]);
            g[1] = 200.0 * (x[1] - x[0] * x[0]);
            f
        },
        None,
        &LbfgsParam::default(),
    ).unwrap();

    println!("Minimum at x = [{}, {}], f(x) = {}", x[0], x[1], result.fx);
    // Output: Minimum at x = [1.000000595052523, 1.0000011922280314], f(x) ≈ 0
}
```

### With progress reporting

```rust
use liblbfgs_compliant_rs::*;

let mut x = vec![-1.2, 1.0];

let result = lbfgs(
    &mut x,
    |x, g, _step| {
        let f = (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
        g[0] = -2.0 * (1.0 - x[0]) + 200.0 * (x[1] - x[0] * x[0]) * (-2.0 * x[0]);
        g[1] = 200.0 * (x[1] - x[0] * x[0]);
        f
    },
    Some(&mut |report| {
        println!("iter {}: fx = {:.6e}", report.k, report.fx);
        true // return false to cancel
    }),
    &LbfgsParam::default(),
).unwrap();
```

### Custom parameters

```rust
use liblbfgs_compliant_rs::*;

let param = LbfgsParam {
    m: 10,                                      // more history corrections
    linesearch: LineSearch::BacktrackingWolfe,   // Wolfe line search
    max_iterations: 100,
    ..Default::default()
};
```

### L1-regularized optimization (OWL-QN)

```rust
use liblbfgs_compliant_rs::*;

let param = LbfgsParam {
    linesearch: LineSearch::BacktrackingWolfe,  // required for OWL-QN
    orthantwise: Some(OrthantWise {
        c: 1.0,     // L1 regularization coefficient
        start: 0,   // start index for L1 norm
        end: -1,    // -1 means all variables
    }),
    ..Default::default()
};
```

## API

### `lbfgs(x, evaluate, progress, param) -> Result<LbfgsResult, LbfgsError>`

- **`x: &mut [f64]`** — initial values, modified in-place to the solution
- **`evaluate: FnMut(&[f64], &mut [f64], f64) -> f64`** — compute objective value and write gradient into the second argument. The third argument is the current line search step size. Returns the objective function value.
- **`progress: Option<&mut dyn FnMut(&ProgressReport) -> bool>`** — optional callback called each iteration. Return `false` to cancel.
- **`param: &LbfgsParam`** — optimization parameters

Returns `Ok(LbfgsResult)` with convergence type and final `fx`, or `Err(LbfgsError)` on failure.

### Line search algorithms

| Variant | Description |
|---------|-------------|
| `LineSearch::MoreThuente` | More-Thuente method with cubic/quadratic interpolation (default) |
| `LineSearch::BacktrackingArmijo` | Backtracking with sufficient decrease only |
| `LineSearch::BacktrackingWolfe` | Backtracking with Wolfe curvature condition |
| `LineSearch::BacktrackingStrongWolfe` | Backtracking with strong Wolfe condition |

### Convergence types

| Variant | Description |
|---------|-------------|
| `Convergence::Gradient` | `\|\|g\|\| / max(1, \|\|x\|\|) <= epsilon` |
| `Convergence::Delta` | Relative improvement < delta over `past` iterations |
| `Convergence::AlreadyMinimized` | Initial point is already a minimizer |

## Performance

Original benchmark baseline: the vendored original C library is libLBFGS
`1.10.0` (`1.10`).

Latest captured run: 2026-07-14, Rust commit `3920187`. Command:
`cargo bench --features compare-c --bench compare_perf -- --nocapture`.
The paired harness compares Rust and the vendored C implementation on
deterministic Rosenbrock workloads. All reported objective values and final
vectors matched exactly to the harness output. Aggregate speedup is **0.92x**
(C time / Rust time; higher is better), so Rust was slightly slower in this
run. The harness reports only process-level RSS (`28,160 KiB` in this capture),
not separate Rust/C RSS values. Raw rows are tracked in
`benchmarks/liblbfgs-compliant-rs.tsv` in the presentation repository.

| N | Rust us | C us | Rust/C ratio | C/Rust speedup | fx abs error | max x abs error |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 15.8 | 15.0 | 1.05x | 0.95x | 0.00e0 | 0.00e0 |
| 100 | 122.1 | 108.2 | 1.13x | 0.89x | 0.00e0 | 0.00e0 |
| 1000 | 1331.5 | 1232.1 | 1.08x | 0.93x | 0.00e0 | 0.00e0 |
| 10000 | 13444.9 | 12488.9 | 1.08x | 0.93x | 0.00e0 | 0.00e0 |

## Verifying against the C library

Enable the `compare-c` feature to build the original C library and run comparison tests:

```bash
git submodule update --init --recursive
cargo test --features compare-c
cargo bench --features compare-c
```

This requires CMake and a C compiler. The comparison tests call both implementations and assert bit-identical results.

## References

- Jorge Nocedal. *Updating Quasi-Newton Matrices with Limited Storage.* Mathematics of Computation, 1980.
- Jorge J. More and David J. Thuente. *Line search algorithm with guaranteed sufficient decrease.* ACM TOMS, 1994.
- Galen Andrew and Jianfeng Gao. *Scalable training of L1-regularized log-linear models.* ICML, 2007.

## Citing

It is not clear how to best cite the original software. Check upstream:

> [libLBFGS](https://github.com/chokkan/liblbfgs) by Naoaki Okazaki — the original C implementation

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029

## License

MIT
