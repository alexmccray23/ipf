# ipf

A Rust implementation of the **Iterative Proportional Fitting** (IPF) algorithm,
also known as raking or biproportional fitting. IPF adjusts the cells of a
contingency table so that its marginal sums match a set of known target
distributions, while preserving the internal structure of the original data as
closely as possible.

Generic over dimensionality (2-D and N-D) and numeric type (any `num_traits::Float`).

## When to use this

IPF is the standard tool for problems of the form: "I have a matrix of counts (or
weights), and I need its row totals and column totals to equal specific values."
Common applications include:

- **Survey weighting** -- adjusting sample cell counts to match known population
  margins from a census or administrative source, then deriving per-record weights
  via `cell_weights`.
- **Origin-destination matrix calibration** -- scaling a trip table so that row
  and column sums match observed production and attraction totals.
- **Contingency table standardization** -- fitting observed cross-tabulations to
  expected marginals for statistical analysis.

## Quick start

```rust
use ipf::{ipf_2d, DenseMatrix, IpfMatrix, cell_weights};

// 2x3 seed matrix (e.g. sample counts by age x region)
let seed = DenseMatrix::from_shape_vec(
    vec![2, 3],
    vec![10.0, 20.0, 30.0,
         40.0, 50.0, 60.0],
).unwrap();

let mut matrix = seed.clone();

// Target marginals from an external source
let row_targets = [120.0, 300.0]; // axis 1: desired row sums
let col_targets = [100.0, 140.0, 180.0]; // axis 0: desired column sums

let report = ipf_2d(&mut matrix, &row_targets, &col_targets).unwrap();

// `Ok` only means the solver ran. Targets the seed cannot satisfy give
// `converged: false`, so always check.
assert!(report.converged, "residual: {}", report.final_residual);
println!("Converged in {} iterations", report.iterations);

// Derive per-cell scaling factors
let weights = cell_weights(&seed, &matrix).unwrap();
```

## Feature flags

None are enabled by default.

| Feature | Effect |
|---|---|
| `serde` | `Serialize`/`Deserialize` for the public data types. `ValidatedConstraints` is serialize-only, so validation can't be bypassed. |
| `ndarray` | Implements `IpfMatrix` for `ndarray::ArrayD`. |
| `diagnostics` | Allows `IpfSolver::diagnostics(true)`, which records the residual of every iteration and stops with `IpfError::Diverged` at the first NaN or infinite cell. |

Each fit is single-threaded. To run many fits, parallelize across them.

## API overview

The library exposes two layers:

### Convenience functions

- `ipf_2d` -- fit a `DenseMatrix` to row and column targets in one call.
- `ipf_2d_flat` -- same, but accepts and returns flat `&[T]` / `Vec<T>` slices.

### Full solver API

For N-dimensional problems or fine-grained control over convergence:

```rust
use ipf::{ConstraintSet, DenseMatrix, IpfMatrix, IpfSolver};

// A reference table supplies mutually consistent targets.
let reference = DenseMatrix::from_fn(vec![4, 3, 2], |idx| {
    (idx[0] + idx[1] + idx[2]) as f64 + 1.0
});

// Complementary constraints (one target per cell in the complementary sub-array)
let constraints = ConstraintSet::new()
    .add_complementary(0, reference.margin(0)).unwrap() // 3 * 2 targets
    .add_complementary(1, reference.margin(1)).unwrap() // 4 * 2 targets
    .add_complementary(2, reference.margin(2)).unwrap() // 4 * 3 targets
    .build().unwrap();

let mut matrix = DenseMatrix::from_fn(vec![4, 3, 2], |_| 1.0);
let report = IpfSolver::new().fit(&mut matrix, &constraints).unwrap();
assert!(report.converged);
```

For 1-D (survey-raking) constraints where each target vector has one entry per
level of the axis (i.e. `targets.len() == shape[axis]`), use `add_1d`. Note the
axis convention difference between the two: `add_complementary(axis, ...)` names
the dimension being *summed away*, while `add_1d(axis, ...)` names the dimension
the targets *belong to*. In 2-D, `add_complementary(0, t)` and `add_1d(1, t)`
describe the same constraint; giving both with different targets is reported as
`IpfError::ContradictoryConstraints`.

```rust
use ipf::{
    ConstraintSet, ConvergenceConfig, ConvergenceCriterion, DenseMatrix, IpfSolver,
};

let mut matrix = DenseMatrix::from_shape_vec(
    vec![3, 2],
    vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
).unwrap();

// 1-D constraints (classical raking: one target per level of each axis)
let constraints = ConstraintSet::new()
    .add_1d(0, vec![30.0, 45.0, 25.0]).unwrap() // shape[0] targets (age)
    .add_1d(1, vec![48.0, 52.0]).unwrap()       // shape[1] targets (region)
    .build().unwrap();

let config = ConvergenceConfig {
    max_iterations: 500,
    tolerance: 1e-8,
    criterion: ConvergenceCriterion::MaxAbsDiff,
};

let report = IpfSolver::with_config(config).fit(&mut matrix, &constraints).unwrap();
assert!(report.converged);
```

### Post-processing

- `cell_weights(original, fitted)` -- element-wise ratio `fitted / original`,
  suitable for assigning a weight to each record in the original data. Handles
  structural zeros (both zero -> weight 0) and detects infeasible cases (original
  zero, fitted nonzero).

### Matrix types

- `DenseMatrix<T>` -- row-major flat `Vec<T>` storage with constructors
  `from_shape_vec`, `zeros`, and `from_fn`.
- `IpfMatrix` trait -- implement this for custom storage backends (e.g. ndarray,
  nalgebra, sparse formats).

## Axis convention

Margins follow numpy semantics -- "sum along axis" collapses that axis:

| Constraint | Axis | Collapses | Result shape (2-D) |
|---|---|---|---|
| Column sums | 0 | rows | `[ncols]` |
| Row sums | 1 | columns | `[nrows]` |

## Convergence criteria

- `MaxAbsDiff` -- largest absolute difference between observed and target margins.
- `SumSquaredDiff` -- sum of squared differences between observed and target margins.
- `MaxRelativeChange` -- largest relative cell change between iterations (requires
  snapshotting). The margins must also meet the `MaxAbsDiff` rule, because cells can
  settle without reaching the targets when a problem is infeasible.

For the margin-based criteria (`MaxAbsDiff`, `SumSquaredDiff`), `tolerance` is
interpreted **relative to the constraint grand total** `G` (clamped to at least 1):
`MaxAbsDiff` converges when `max |target - observed| <= tolerance * G`, and
`SumSquaredDiff` when the sum of squares is `<= tolerance * G^2`. This keeps the
default tolerance (1e-10; about 4e-6 for `f32`, which cannot resolve 1e-10)
meaningful at any target scale -- an absolute 1e-10
would be below f64 resolution for population-scale margins and could never be
met. The cell change in `MaxRelativeChange` is already scale-free and uses
`tolerance` directly.

`ConstraintSet::build` applies the same scaling when checking that constraint
grand totals agree, with the same defaults. Targets that disagree by more, such as
rounded percentages, should be rescaled to a common total before building:
`build_with_tolerance` can accept them as they are, but the fit then cannot
converge more tightly than the mismatch allows.

## Numerical details

- **Structural zeros**: a zero cell in the seed stays zero throughout fitting. A
  zero observed margin paired with a nonzero target is detected and reported as
  `IpfError::StructuralZero` on the first iteration.
- **Float-dust protection**: a margin at or below `min_margin` (default: about
  2.2e-13 for `f64`, 4e-6 for `f32`) times the matrix's own mean margin counts as
  zero, so rounding dust doesn't produce extreme scaling factors. The seed's
  magnitude relative to the targets doesn't matter.
- **Non-finite guards**: NaN or infinite targets are rejected at constraint
  construction (`IpfError::NonFiniteTarget`), and a NaN appearing in the seed
  or during fitting stops iteration immediately with `converged: false` and a
  NaN `final_residual` rather than reporting spurious convergence.
- **Non-negative input**: negative targets and negative seed cells are rejected
  (`IpfError::NegativeTarget`, `IpfError::NegativeSeed`), since IPF is not
  defined for them.
- **Axis validation**: a constraint whose axis is out of bounds for the matrix
  is reported as `IpfError::AxisOutOfBounds` instead of panicking.
- **Zero-allocation hot loop**: for `DenseMatrix`, all scratch buffers are
  allocated before iteration begins (recording diagnostics excepted). `ndarray`
  arrays and matrices without flat storage may allocate while iterating.

## License

MIT
