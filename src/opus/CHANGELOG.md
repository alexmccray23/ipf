# Engine Improvements — Changelog & Rationale

## 1. Zero-allocation hot loop via `ScratchBuffers`

**Problem:** The original `apply_constraint` calls `matrix.margin(axis)` which
allocates a new `Vec<T>` on every call. With 1000 iterations × 2 constraints,
that's 2000 allocations in the inner loop — the code even had a comment
acknowledging this.

**Fix:** Introduced a `ScratchBuffers` struct allocated once in `fit()` before
the loop. Added `margin_into(axis, &mut buf)` to the `IpfMatrix` trait so
margin computation writes into the pre-allocated buffer. The `factor_buf` is
also pre-allocated and reused.

**Impact:** Eliminates all allocations inside the iteration loop for the
`MaxAbsDiff` and `SumSquaredDiff` criteria. The residual check still uses the
allocating `margin()` convenience method, which is acceptable since it runs
once per iteration (not once per constraint per iteration).

---

## 2. N-dimensional generalization

**Problem:** `scale_slice_perpendicular` had `assert_eq!(ndim, 2)` — a runtime
panic for any higher-dimensional input despite the design spec calling for N-D
support.

**Fix:** `apply_factors_generic` now works for arbitrary dimensionality by:
- Computing the "margin shape" (original shape with the target axis removed)
- Computing strides for that margin shape
- For each cell, decomposing its flat index into N-D coordinates, then mapping
  the non-axis coordinates onto a margin index to look up the correct factor

The `unflatten` helper converts flat indices to N-D coordinates.

---

## 3. Fast-path trait methods for contiguous scaling

**Problem:** The generic N-D path goes through `get`/`set` per element, which
prevents autovectorization and adds virtual dispatch overhead.

**Fix:** Added two trait methods:
- `supports_fast_axis_scale(axis) -> bool`
- `scale_axis_slice(axis, slice_index, factor)`

A `DenseMatrix` in row-major layout can implement `scale_axis_slice` for
axis=1 (row scaling) as a simple `slice.iter_mut().for_each(|x| *x *= factor)`
on a contiguous slice — this autovectorizes trivially. The engine checks the
fast path first and falls back to the generic path only when needed.

---

## 4. `MaxRelativeChange` convergence criterion implemented

**Problem:** Was a `todo!()` panic.

**Fix:** `ScratchBuffers` conditionally allocates a `prev_cells: Vec<T>` when
the criterion is `MaxRelativeChange`. At the start of each iteration, the
engine snapshots all cells into this buffer. After applying constraints, it
computes `max(|new - old| / max(|old|, epsilon))` across all cells.

Uses `T::epsilon()` as the denominator floor to avoid division by zero on cells
that were zero in the previous iteration.

---

## 5. Early divergence detection

**Problem:** If a numerical issue produces NaN or Inf in a cell, the original
code silently propagates it through subsequent iterations, producing garbage.

**Fix:** When `diagnostics` is enabled, the engine scans all cells after each
full constraint pass and returns `IpfError::Diverged { indices }` if any
non-finite value is found. Gated behind the diagnostics flag to avoid the O(n)
scan cost in production.

Requires adding `IpfError::Diverged { indices: Vec<usize> }` to the error enum.

---

## 6. Up-front constraint shape validation

**Problem:** Shape mismatches between the constraint targets and the matrix
would only surface as index-out-of-bounds panics deep in the iteration loop.

**Fix:** `fit()` now calls `validate_constraint_shape()` for every constraint
before entering the loop, returning a clear `IpfError::ShapeMismatch` error.

---

## 7. Skip no-op scaling factors

**Problem:** Every slice was scaled even when `factor == 1.0` (meaning the
margin already matches the target exactly).

**Fix:** Both the fast path and generic path skip slices where `factor == T::one()`.
For structural zeros (both target and current are zero), the factor is set to
`T::one()` rather than leaving it as `0/0`.

---

## 8. Consistent `ConvergenceReport` type

**Problem:** The original code had two different `ConvergenceReport` types —
the error branch converted to `f64` via `.to_f64().unwrap()`, while the success
branch kept the generic `T`. This is a type error waiting to happen.

**Fix:** Both branches now return `ConvergenceReport<T>` directly, keeping the
generic type consistent throughout.

---

## 9. Removed dead code

`compute_strides` was computed in `fit()` but the result (`strides`) was never
used — only `shape` was passed around. The method is retained as a private
helper (it's needed by `apply_factors_generic`) but the unused binding in
`fit()` is removed.

---

## Trait changes required

The `IpfMatrix` trait needs three new methods:

| Method | Required? | Purpose |
|--------|-----------|---------|
| `margin_into(axis, &mut [T])` | Yes | Zero-alloc margin computation |
| `supports_fast_axis_scale(axis) -> bool` | No (default: false) | Opt-in fast path |
| `scale_axis_slice(axis, idx, factor)` | No (default: panic) | Contiguous scaling |

`margin()` becomes a provided method that delegates to `margin_into()`, so
existing implementations only need to implement `margin_into` and the old
`margin` calls keep working.
