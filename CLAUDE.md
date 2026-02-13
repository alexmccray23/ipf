# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`ipf` is a Rust library implementing the Iterative Proportional Fitting (IPF/raking) algorithm for adjusting contingency tables/matrices to match known marginal distributions. The library is generic over dimensionality and numeric types, with a focus on correctness and numerical stability.

## Development Commands

```bash
# Build the library
cargo build
cargo build --release

# Run tests
cargo test
cargo test --release

# Run a specific test
cargo test test_name

# Linting (use cargo nag for stricter checks)
cargo clippy
cargo nag

# Auto-fix lints where possible
cargo fixnags

# Check without building
cargo check

# Run benchmarks (once implemented)
cargo bench

# Build documentation
cargo doc --open
```

## Architecture Overview

The library follows a **trait-based composable design** that separates the fitting algorithm from data representation. This allows users to bring their own matrix types (ndarray, nalgebra, etc.) while providing a built-in `DenseMatrix<T>` for out-of-the-box usage.

### Core Design Principles

1. **Correctness first** — convergence guarantees and numerical stability over raw speed
2. **Generic dimensionality** — 2D as primary case, with N-dimensional generalization
3. **Composable API** — users can plug in custom matrix types via the `IpfMatrix` trait
4. **Zero-copy hot loop** — all scratch space pre-allocated before iteration begins

### Module Structure

- **types.rs**: `IpfMatrix` trait and `DenseMatrix<T>` implementation
- **engine.rs**: `IpfSolver<T>` — main IPF algorithm implementation
- **marginals.rs**: Constraint specification (`ConstraintSet`, `ValidatedConstraints`)
- **convergence.rs**: Convergence criteria and diagnostics
- **error.rs**: Comprehensive error types for validation and runtime failures
- **ndim/**: N-dimensional generalization support
- **utils.rs**: Numerical helpers

### Key Abstractions

**IpfMatrix Trait**: The abstraction layer allowing custom matrix types. Implementations must provide:
- Shape information (`shape()`, `ndim()`)
- Element access (`get()`, `set()`)
- Margin computation (`margin(axis)`) — sum along an axis

**Constraint Validation**: Constraints flow through a builder pattern:
1. `ConstraintSet::new()` — start building constraints
2. `.add(axis, targets)` — add marginal targets for an axis
3. `.build()` — validate consistency (grand totals match across axes) and produce `ValidatedConstraints<T>`

This ensures errors are caught early at the API boundary rather than during iteration.

**Convergence Configuration**: Configurable stopping criteria:
- `MaxAbsDiff` — max absolute difference between observed and target margins
- `SumSquaredDiff` — sum of squared differences
- `MaxRelativeChange` — max relative change in any cell between iterations

### Algorithm Flow

The IPF algorithm (in `IpfSolver::fit()`):
1. Pre-allocate scratch buffers (margins, scaling factors)
2. For each iteration:
   - For each constraint (axis, targets):
     - Compute current margins along that axis
     - For each slice: `factor = target / current_margin`
     - Scale all cells in slice by factor
   - Check convergence criterion
3. Return `ConvergenceReport` with diagnostics

**Critical invariant**: No allocations inside the hot loop for performance.

### Error Handling Strategy

The library validates eagerly and reports errors with context:
- `InconsistentMarginals` — row total ≠ column total (caught at constraint build time)
- `ShapeMismatch` — matrix dimensions don't match constraint dimensions
- `StructuralZero` — zero cell in seed with nonzero target (structurally infeasible)
- `NegativeTarget` — constraint validation catches negative values
- `NotConverged` — includes final residual and iteration count

This design makes it hard to misuse the API and provides actionable error messages.

## Testing Strategy

The design spec outlines comprehensive testing:
- **Unit tests**: per-module coverage (margin computation, scaling, convergence, error detection)
- **Property-based tests** (proptest): verify output margins match targets within tolerance
- **Known-answer tests**: textbook 2D raking examples with verified outputs
- **Edge case tests**: all-zero rows, 1×N matrices, near-singular cases, large scaling factors
- **Benchmarks** (criterion): track performance for 100×100, 1000×1000, and 5D tensors

## Current Implementation Status

The codebase currently consists of type definitions and API signatures with `todo!()` placeholders. The architecture is fully specified in `design_spec.txt` but implementation is pending.

When implementing:
1. Start with `DenseMatrix` and basic 2D case
2. Implement core IPF algorithm in `IpfSolver::fit()`
3. Add constraint validation in `ConstraintSet::build()`
4. Implement convergence criteria
5. Add comprehensive tests before optimizing
6. Consider feature flags (ndarray, parallel, serde, diagnostics) after core works

## Numerical Considerations

Handle these edge cases carefully:
- Structural zeros (zero in seed, nonzero target) → detect and error
- All-zero slices with zero targets → skip without division
- Near-epsilon margins → scaling factors explode (consider min_margin threshold)
- NaN/Inf propagation → optionally scan after each pass (diagnostics mode)
