use num_traits::Float;

use crate::convergence::{
    ConvergenceConfig, ConvergenceCriterion, ConvergenceReport, rounding_floor,
};
use crate::error::IpfError;
use crate::layout;
use crate::marginals::{ConstraintKind, ConstraintSet, MarginalConstraint, ValidatedConstraints};
use crate::types::{DenseMatrix, IpfMatrix};

// ---------------------------------------------------------------------------
// Scratch buffers: one allocation before the loop, zero inside it.
// ---------------------------------------------------------------------------

/// All mutable working memory for the solver, allocated once in `fit()`.
struct ScratchBuffers<T: Float + Send + Sync> {
    /// Reusable buffer for margin computation (avoids Vec alloc per call).
    /// Sized to the largest margin across all constraints.
    margin_buf: Vec<T>,

    /// Scaling factors buffer, same size as `margin_buf`.
    factor_buf: Vec<T>,

    /// N-dimensional index scratch space (len == ndim).
    index_buf: Vec<usize>,

    /// Flat copy of previous iteration's matrix, only allocated when the
    /// convergence criterion is `MaxRelativeChange`.
    prev_cells: Option<Vec<T>>,

    /// Per-iteration residuals, only allocated when diagnostics are on.
    #[cfg(feature = "diagnostics")]
    residual_history: Option<Vec<T>>,
}

impl<T: Float + Send + Sync> ScratchBuffers<T> {
    fn new(
        shape: &[usize],
        constraints: &ValidatedConstraints<T>,
        criterion: ConvergenceCriterion,
        diagnostics: bool,
    ) -> Self {
        let max_margin_len = constraints
            .constraints()
            .iter()
            .map(|c| match c.kind {
                ConstraintKind::Complementary => shape
                    .iter()
                    .enumerate()
                    .filter(|&(d, _)| d != c.axis)
                    .map(|(_, &s)| s)
                    .product::<usize>(),
                ConstraintKind::OneDimensional => shape[c.axis],
            })
            .max()
            .unwrap_or(0);

        let max_target_len = constraints
            .constraints()
            .iter()
            .map(|c| c.targets.len())
            .max()
            .unwrap_or(0);

        let margin_len = max_margin_len.max(max_target_len);

        let total_cells: usize = shape.iter().product();
        let prev_cells = match criterion {
            ConvergenceCriterion::MaxRelativeChange => Some(vec![T::zero(); total_cells]),
            _ => None,
        };

        #[cfg(not(feature = "diagnostics"))]
        let _ = diagnostics;

        Self {
            margin_buf: vec![T::zero(); margin_len],
            factor_buf: vec![T::zero(); margin_len],
            index_buf: vec![0usize; shape.len()],
            prev_cells,
            #[cfg(feature = "diagnostics")]
            residual_history: if diagnostics { Some(Vec::new()) } else { None },
        }
    }
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

/// Iterative Proportional Fitting solver.
///
/// Adjusts a seed matrix in-place so that its marginal sums match a set of
/// target constraints. Configure convergence criteria, tolerances, and
/// diagnostics via builder methods before calling [`fit`](Self::fit).
#[derive(Debug, Clone)]
pub struct IpfSolver<T: Float + Send + Sync> {
    config: ConvergenceConfig<T>,
    #[cfg(feature = "diagnostics")]
    diagnostics: bool,
    /// Base threshold for the structural-zero check; see
    /// [`min_margin`](Self::min_margin) for how it is scaled.
    min_margin: T,
}

/// Default `min_margin`: 1000 `f64` epsilons, or [`rounding_floor`] for types
/// too coarse for that. Scaling with `T::epsilon()` alone would make `f32`
/// treat any margin below 1/8000 of the mean as empty.
fn default_min_margin<T: Float>() -> T {
    T::from(f64::EPSILON * 1e3).unwrap().max(rounding_floor())
}

impl<T: Float + Send + Sync> Default for IpfSolver<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Float + Send + Sync> IpfSolver<T> {
    /// Create a solver with default convergence settings (max 1000 iterations,
    /// tolerance 1e-10 relative to the constraint grand total, or about 4e-6
    /// for `f32`, `MaxAbsDiff` criterion). See [`ConvergenceConfig::tolerance`] for the exact scaling.
    ///
    /// # Panics
    ///
    /// Panics if `T` cannot represent the default thresholds (never the case
    /// for `f32`/`f64`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(ConvergenceConfig::default())
    }
    /// Create a solver with a custom [`ConvergenceConfig`].
    ///
    /// # Panics
    ///
    /// Panics if `T` cannot represent the default `min_margin` threshold
    /// (never the case for `f32`/`f64`).
    pub fn with_config(config: ConvergenceConfig<T>) -> Self {
        Self {
            config,
            #[cfg(feature = "diagnostics")]
            diagnostics: false,
            min_margin: default_min_margin(),
        }
    }
    /// Enable or disable runtime diagnostics (NaN/Inf scanning, residual history).
    /// Requires the `diagnostics` feature flag; this is a no-op otherwise.
    #[cfg(feature = "diagnostics")]
    #[must_use]
    pub const fn diagnostics(mut self, enabled: bool) -> Self {
        self.diagnostics = enabled;
        self
    }
    /// No-op stub when the `diagnostics` feature is not enabled.
    #[cfg(not(feature = "diagnostics"))]
    #[must_use]
    pub const fn diagnostics(self, _enabled: bool) -> Self {
        self
    }
    /// Set the base minimum-margin threshold (default: about 2.2e-13 for
    /// `f64`, 4e-6 for `f32`).
    ///
    /// For each constraint, a margin counts as zero when it is at most
    /// `threshold * mean_margin`, where `mean_margin` is the mean of the
    /// matrix's own current margins. This keeps float dust from producing
    /// extreme scaling factors without depending on how the seed's magnitude
    /// compares to the targets'. A target counts as zero when it is below
    /// `threshold * max(mean_target, 1)`.
    ///
    /// A zero margin with a nonzero target is [`IpfError::StructuralZero`].
    #[must_use]
    pub const fn min_margin(mut self, threshold: T) -> Self {
        self.min_margin = threshold;
        self
    }

    /// Run IPF in-place on the given matrix.
    /// This is the primary entry point.
    ///
    /// `Ok` means the solver ran, not that it met the targets: check
    /// [`ConvergenceReport::converged`].
    ///
    /// # Errors
    ///
    /// Bad inputs ([`IpfError::AxisOutOfBounds`], [`IpfError::ShapeMismatch`],
    /// [`IpfError::ContradictoryConstraints`], [`IpfError::NegativeSeed`]) are
    /// detected before any cell is touched.
    /// Errors raised during iteration ([`IpfError::StructuralZero`],
    /// [`IpfError::Diverged`]) leave the matrix in a partially-scaled
    /// intermediate state; keep a copy if you need to recover the seed.
    ///
    /// # Panics
    ///
    /// May panic if the `IpfMatrix` implementation is inconsistent — e.g.
    /// `flat_data()` returning a slice whose length disagrees with
    /// `shape()`. Never panics for `DenseMatrix` or the built-in `ndarray`
    /// implementation.
    pub fn fit<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        constraints: &ValidatedConstraints<T>,
    ) -> Result<ConvergenceReport<T>, IpfError> {
        let shape = matrix.shape().to_vec();
        let strides = layout::compute_strides(&shape);

        Self::validate_constraints(constraints, &shape)?;

        let diagnostics_enabled = {
            #[cfg(feature = "diagnostics")]
            {
                self.diagnostics
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                false
            }
        };
        let mut scratch = ScratchBuffers::new(
            &shape,
            constraints,
            self.config.criterion,
            diagnostics_enabled,
        );

        if let Some(indices) =
            Self::find_cell(matrix, &shape, &mut scratch.index_buf, |v| v < T::zero())
        {
            return Err(IpfError::NegativeSeed { indices });
        }

        let threshold = self.convergence_threshold(self.config.criterion, constraints.grand_total());

        let mut iterations = 0usize;
        let mut converged = false;
        let mut final_residual = T::infinity();

        for iter in 0..self.config.max_iterations {
            iterations = iter + 1;

            // Snapshot cells *before* this iteration if we need relative change.
            if scratch.prev_cells.is_some() {
                // Split borrow: take prev_cells out, snapshot, put back.
                let mut prev = scratch.prev_cells.take().unwrap();
                Self::snapshot_cells(matrix, &mut prev, &shape, &mut scratch.index_buf);
                scratch.prev_cells = Some(prev);
            }

            // Apply each marginal constraint in order.
            for constraint in constraints.constraints() {
                self.apply_constraint(matrix, constraint, &shape, &strides, &mut scratch)?;
            }

            // Early divergence detection: scan for NaN/Inf after each full pass.
            // Gated behind diagnostics to avoid the scan cost in production.
            #[cfg(feature = "diagnostics")]
            if self.diagnostics {
                Self::check_finite(matrix, &shape, &mut scratch.index_buf)?;
            }

            // Compute residual and test convergence.
            let residual =
                self.compute_residual(matrix, constraints, &mut scratch, &shape, &strides);
            final_residual = residual;

            #[cfg(feature = "diagnostics")]
            if let Some(ref mut history) = scratch.residual_history {
                history.push(residual);
            }

            // A NaN residual (NaN/Inf in cells or targets reaching the margin
            // sums) can never recover; stop instead of spinning to
            // max_iterations. `converged` stays false and the NaN residual is
            // reported as-is.
            if residual.is_nan() {
                break;
            }
            // Settled cells alone don't mean the targets were met: on an
            // infeasible problem IPF settles into a cycle that misses them.
            // Keep iterating in that case, since a slow fit looks the same.
            if residual <= threshold
                && (self.config.criterion != ConvergenceCriterion::MaxRelativeChange
                    || self.margins_met(matrix, constraints, &mut scratch, &shape, &strides))
            {
                converged = true;
                break;
            }
        }

        let residual_history = {
            #[cfg(feature = "diagnostics")]
            {
                scratch.residual_history
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                None
            }
        };

        Ok(ConvergenceReport {
            converged,
            iterations,
            final_residual,
            residual_history,
        })
    }

    /// Measure how close `matrix` currently is to satisfying `constraints`,
    /// without modifying the matrix.
    ///
    /// Returns a [`ConvergenceReport`] with `iterations == 0`: `converged`
    /// says whether the current margins already meet the configured
    /// tolerance, and `final_residual` is the current residual. Useful after
    /// external cell edits (e.g. weight trimming) to re-check convergence
    /// without cloning the matrix and running a full [`fit`](Self::fit).
    ///
    /// `MaxRelativeChange` compares successive iterations and has no meaning
    /// for a single snapshot, so this method falls back to `MaxAbsDiff` in
    /// that case.
    ///
    /// # Errors
    ///
    /// Returns [`IpfError::AxisOutOfBounds`] or [`IpfError::ShapeMismatch`]
    /// if the constraints don't match the matrix, or
    /// [`IpfError::ContradictoryConstraints`] if they conflict with each
    /// other. The matrix is never modified.
    pub fn evaluate<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
    ) -> Result<ConvergenceReport<T>, IpfError> {
        let shape = matrix.shape().to_vec();
        let strides = layout::compute_strides(&shape);
        Self::validate_constraints(constraints, &shape)?;

        let criterion = match self.config.criterion {
            ConvergenceCriterion::MaxRelativeChange => ConvergenceCriterion::MaxAbsDiff,
            other => other,
        };
        let mut scratch = ScratchBuffers::new(&shape, constraints, criterion, false);

        let residual = match criterion {
            ConvergenceCriterion::SumSquaredDiff => {
                Self::residual_sum_sq_diff(matrix, constraints, &mut scratch, &shape, &strides)
            }
            _ => Self::residual_max_abs_diff(matrix, constraints, &mut scratch, &shape, &strides),
        };
        let threshold = self.convergence_threshold(criterion, constraints.grand_total());

        Ok(ConvergenceReport {
            converged: !residual.is_nan() && residual <= threshold,
            iterations: 0,
            final_residual: residual,
            residual_history: None,
        })
    }

    /// Convergence threshold for a criterion: margin-based criteria compare
    /// residuals against `tolerance` scaled by the constraint grand total, so
    /// tolerance is relative to the magnitude of the targets. `max(1)` keeps
    /// zero/small-total problems on an absolute scale. `MaxRelativeChange` is
    /// already scale-free. `SumSquaredDiff` residuals scale quadratically,
    /// hence the squared scale.
    fn convergence_threshold(&self, criterion: ConvergenceCriterion, grand_total: T) -> T {
        let scale = grand_total.max(T::one());
        match criterion {
            ConvergenceCriterion::MaxAbsDiff => self.config.tolerance * scale,
            ConvergenceCriterion::SumSquaredDiff => self.config.tolerance * scale * scale,
            ConvergenceCriterion::MaxRelativeChange => self.config.tolerance,
        }
    }

    /// Whether every margin is within tolerance of its target, by the
    /// `MaxAbsDiff` rule. Backs up `MaxRelativeChange`, which never looks at
    /// the targets itself.
    ///
    /// The tolerance is floored at a few epsilons: cells can stop moving
    /// entirely while the summed margins still carry rounding error, and no
    /// further iteration would remove it.
    fn margins_met<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
        scratch: &mut ScratchBuffers<T>,
        shape: &[usize],
        strides: &[usize],
    ) -> bool {
        let scale = constraints.grand_total().max(T::one());
        let threshold = self
            .convergence_threshold(ConvergenceCriterion::MaxAbsDiff, constraints.grand_total())
            .max(rounding_floor::<T>() * scale);
        Self::residual_max_abs_diff(matrix, constraints, scratch, shape, strides) <= threshold
    }

    /// Apply a single marginal constraint to the matrix.
    fn apply_constraint<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        constraint: &MarginalConstraint<T>,
        shape: &[usize],
        strides: &[usize],
        scratch: &mut ScratchBuffers<T>,
    ) -> Result<(), IpfError> {
        let axis = constraint.axis;
        let margin_len = constraint.targets.len();

        // Step 1: Compute current margins into pre-allocated buffer.
        match constraint.kind {
            ConstraintKind::Complementary => {
                matrix.margin_into(axis, &mut scratch.margin_buf[..margin_len]);
            }
            ConstraintKind::OneDimensional => {
                if let Some(data) = matrix.flat_data() {
                    Self::compute_1d_marginal_flat(
                        data,
                        shape,
                        strides,
                        axis,
                        &mut scratch.margin_buf[..margin_len],
                    );
                } else {
                    Self::compute_1d_marginal_generic(
                        matrix,
                        shape,
                        axis,
                        &mut scratch.margin_buf[..margin_len],
                        &mut scratch.index_buf,
                    );
                }
            }
        }

        // Step 2: Compute scaling factors in bulk, checking for structural zeros.
        self.compute_factors(
            constraint,
            &scratch.margin_buf[..margin_len],
            &mut scratch.factor_buf[..margin_len],
        )?;

        // Step 3: Apply factors.
        match constraint.kind {
            ConstraintKind::Complementary => {
                if let Some(data) = matrix.flat_data_mut() {
                    Self::apply_factors_flat(
                        data,
                        shape,
                        strides,
                        axis,
                        &scratch.factor_buf[..margin_len],
                    );
                } else if matrix.supports_fast_axis_scale(axis) {
                    for (i, &factor) in scratch.factor_buf[..margin_len].iter().enumerate() {
                        if factor != T::one() {
                            matrix.scale_axis_slice(axis, i, factor);
                        }
                    }
                } else {
                    Self::apply_factors_generic(
                        matrix,
                        axis,
                        &scratch.factor_buf[..margin_len],
                        shape,
                        &mut scratch.index_buf,
                    );
                }
            }
            ConstraintKind::OneDimensional => {
                if let Some(data) = matrix.flat_data_mut() {
                    Self::scale_1d_flat(
                        data,
                        shape,
                        strides,
                        axis,
                        &scratch.factor_buf[..margin_len],
                    );
                } else {
                    Self::apply_1d_factors_generic(
                        matrix,
                        shape,
                        axis,
                        &scratch.factor_buf[..margin_len],
                        &mut scratch.index_buf,
                    );
                }
            }
        }

        Ok(())
    }

    /// Compute per-margin scaling factors (`target / current`), detecting
    /// structural zeros.
    ///
    /// Margins and targets each get a zero threshold on their own scale. On
    /// the first pass the seed can be many orders of magnitude away from the
    /// targets (sample counts vs. population totals), so judging its margins
    /// by the targets' scale would reject perfectly good seeds.
    fn compute_factors(
        &self,
        constraint: &MarginalConstraint<T>,
        margins: &[T],
        factors: &mut [T],
    ) -> Result<(), IpfError> {
        let margin_len = constraint.targets.len();
        if margin_len == 0 {
            return Ok(());
        }
        let mean_abs = |values: &[T]| {
            values.iter().fold(T::zero(), |acc, &v| acc + v.abs()) / T::from(margin_len).unwrap()
        };
        let zero_target = self.min_margin * mean_abs(&constraint.targets).max(T::one());
        // A NaN or infinite cell leaves no usable scale; fall back to exact
        // zeros and let the residual report the bad cell.
        let mean_margin = mean_abs(margins);
        let zero_margin = if mean_margin.is_finite() {
            self.min_margin * mean_margin
        } else {
            T::zero()
        };

        for (i, (factor, (&target, &current))) in factors
            .iter_mut()
            .zip(constraint.targets.iter().zip(margins))
            .enumerate()
        {
            // `<=` so an all-zero matrix (threshold 0) still counts as zero.
            if current.abs() <= zero_margin {
                if target >= zero_target {
                    return Err(IpfError::StructuralZero {
                        axis: constraint.axis,
                        index: i,
                    });
                }
                // Both effectively zero — factor is irrelevant, set to 1 to avoid 0/0.
                *factor = T::one();
            } else {
                *factor = target / current;
            }
        }
        Ok(())
    }

    /// Apply complementary-margin factors to flat row-major data in a single
    /// sequential pass.
    ///
    /// For a cell with outer coordinate `o` (flattened dims before `axis`)
    /// and inner offset `i` (flattened dims after `axis`, i.e. within one
    /// `strides[axis]` run), the factor index is `o * inner + i` — its
    /// position in the sub-array formed by removing `axis`. Visiting cells in
    /// storage order keeps this cache-friendly, unlike walking one strided
    /// axis-slice per factor.
    fn apply_factors_flat(
        data: &mut [T],
        shape: &[usize],
        strides: &[usize],
        axis: usize,
        factors: &[T],
    ) {
        if data.is_empty() {
            return;
        }
        let inner = strides[axis]; // product of dims after `axis`
        let axis_len = shape[axis];

        if inner == 1 {
            // `axis` is the innermost dimension: each contiguous run of
            // `axis_len` cells shares the factor of its outer coordinate.
            for (chunk, &factor) in data.chunks_mut(axis_len).zip(factors) {
                if factor != T::one() {
                    for v in chunk {
                        *v = *v * factor;
                    }
                }
            }
            return;
        }

        let block = inner * axis_len; // cells per outer coordinate
        for (o, outer_chunk) in data.chunks_mut(block).enumerate() {
            let block_factors = &factors[o * inner..(o + 1) * inner];
            for axis_run in outer_chunk.chunks_mut(inner) {
                for (v, &factor) in axis_run.iter_mut().zip(block_factors) {
                    if factor != T::one() {
                        *v = *v * factor;
                    }
                }
            }
        }
    }

    /// Generic N-dimensional factor application. Works for any `IpfMatrix`
    /// regardless of memory layout, but goes through `get`/`set` per element.
    fn apply_factors_generic<M: IpfMatrix<Scalar = T>>(
        matrix: &mut M,
        axis: usize,
        factors: &[T],
        shape: &[usize],
        index_buf: &mut [usize],
    ) {
        // We iterate over every cell in the matrix. For each cell, the
        // coordinate along the *non-axis* dimensions determines which
        // factor to apply. We use the "margin index" — the position in
        // the flattened margin — to look up the factor.
        //
        // For 2D this is trivial: margin(0) → factor index is the column,
        // margin(1) → factor index is the row.
        //
        // For N-D: the margin index is the cell's position in the sub-array
        // formed by removing `axis` from the shape.

        // Total number of elements.
        let total: usize = shape.iter().product();

        // Strides for the "margin shape" (shape with `axis` removed).
        let margin_shape: Vec<usize> = shape
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != axis)
            .map(|(_, &s)| s)
            .collect();
        let margin_strides = layout::compute_strides(&margin_shape);

        for flat in 0..total {
            // Decompose flat index into N-D coordinates.
            layout::unflatten(flat, shape, index_buf);

            // Compute the margin index from coordinates on all axes except `axis`.
            let mut margin_idx = 0usize;
            let mut stride_pos = 0;
            for (d, &coord) in index_buf.iter().enumerate() {
                if d == axis {
                    continue;
                }
                margin_idx += coord * margin_strides[stride_pos];
                stride_pos += 1;
            }

            let factor = factors[margin_idx];
            if factor == T::one() {
                continue;
            }

            let val = matrix.get(index_buf);
            matrix.set(index_buf, val * factor);
        }
    }

    // -----------------------------------------------------------------------
    // 1-D marginal helpers (OneDimensional constraint kind)
    // -----------------------------------------------------------------------

    /// Compute 1-D marginal on flat data using chunked-stride iteration.
    ///
    /// For each level of `axis`, sums all cells belonging to that level.
    /// Exploits row-major layout: elements for each level form contiguous runs
    /// of length `strides[axis]`, repeating every `strides[axis] * shape[axis]`
    /// elements. This avoids per-element division/modulo.
    fn compute_1d_marginal_flat(
        data: &[T],
        shape: &[usize],
        strides: &[usize],
        axis: usize,
        buf: &mut [T],
    ) {
        let levels = shape[axis];
        let stride = strides[axis];
        let block_size = stride * levels;

        for b in buf.iter_mut() {
            *b = T::zero();
        }
        // A zero-sized dimension anywhere means no cells (and block_size may
        // be 0, which chunks() rejects); the zeroed margins are the answer.
        if data.is_empty() {
            return;
        }
        for block in data.chunks(block_size) {
            // Within a block, level `l` owns the contiguous run of `stride`
            // cells starting at `l * stride`.
            for (b, run) in buf.iter_mut().zip(block.chunks(stride)) {
                let mut sum = T::zero();
                for &v in run {
                    sum = sum + v;
                }
                *b = *b + sum;
            }
        }
    }

    /// Generic 1-D marginal via `get` — works for any `IpfMatrix`.
    fn compute_1d_marginal_generic<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        shape: &[usize],
        axis: usize,
        buf: &mut [T],
        index_buf: &mut [usize],
    ) {
        for b in buf.iter_mut() {
            *b = T::zero();
        }
        let total: usize = shape.iter().product();
        for flat in 0..total {
            layout::unflatten(flat, shape, index_buf);
            let level = index_buf[axis];
            buf[level] = buf[level] + matrix.get(index_buf);
        }
    }

    /// Scale all cells along `axis` by per-level factors on flat data.
    ///
    /// Uses the same chunked-stride iteration as `compute_1d_marginal_flat`.
    fn scale_1d_flat(
        data: &mut [T],
        shape: &[usize],
        strides: &[usize],
        axis: usize,
        factors: &[T],
    ) {
        let levels = shape[axis];
        let stride = strides[axis];
        let block_size = stride * levels;

        // See compute_1d_marginal_flat: empty data means nothing to scale and
        // possibly a zero block_size.
        if data.is_empty() {
            return;
        }
        for block in data.chunks_mut(block_size) {
            for (&factor, run) in factors.iter().zip(block.chunks_mut(stride)) {
                if factor == T::one() {
                    continue;
                }
                for val in run {
                    *val = *val * factor;
                }
            }
        }
    }

    /// Generic 1-D factor application via `get`/`set`.
    fn apply_1d_factors_generic<M: IpfMatrix<Scalar = T>>(
        matrix: &mut M,
        shape: &[usize],
        axis: usize,
        factors: &[T],
        index_buf: &mut [usize],
    ) {
        let total: usize = shape.iter().product();
        for flat in 0..total {
            layout::unflatten(flat, shape, index_buf);
            let level = index_buf[axis];
            let factor = factors[level];
            if factor != T::one() {
                let val = matrix.get(index_buf);
                matrix.set(index_buf, val * factor);
            }
        }
    }

    /// Compute convergence residual based on the configured criterion.
    fn compute_residual<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
        scratch: &mut ScratchBuffers<T>,
        shape: &[usize],
        strides: &[usize],
    ) -> T {
        match self.config.criterion {
            ConvergenceCriterion::MaxAbsDiff => {
                Self::residual_max_abs_diff(matrix, constraints, scratch, shape, strides)
            }
            ConvergenceCriterion::SumSquaredDiff => {
                Self::residual_sum_sq_diff(matrix, constraints, scratch, shape, strides)
            }
            ConvergenceCriterion::MaxRelativeChange => {
                Self::residual_max_rel_change(matrix, scratch, shape)
            }
        }
    }

    /// Compute the current margin for a constraint into `buf`, dispatching on kind.
    fn compute_constraint_margin<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        constraint: &MarginalConstraint<T>,
        shape: &[usize],
        strides: &[usize],
        margin_buf: &mut [T],
        index_buf: &mut [usize],
    ) {
        match constraint.kind {
            ConstraintKind::Complementary => {
                matrix.margin_into(constraint.axis, margin_buf);
            }
            ConstraintKind::OneDimensional => {
                if let Some(data) = matrix.flat_data() {
                    Self::compute_1d_marginal_flat(
                        data,
                        shape,
                        strides,
                        constraint.axis,
                        margin_buf,
                    );
                } else {
                    Self::compute_1d_marginal_generic(
                        matrix,
                        shape,
                        constraint.axis,
                        margin_buf,
                        index_buf,
                    );
                }
            }
        }
    }

    fn residual_max_abs_diff<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
        scratch: &mut ScratchBuffers<T>,
        shape: &[usize],
        strides: &[usize],
    ) -> T {
        let mut max_diff = T::zero();
        for c in constraints.constraints() {
            let len = c.targets.len();
            Self::compute_constraint_margin(
                matrix,
                c,
                shape,
                strides,
                &mut scratch.margin_buf[..len],
                &mut scratch.index_buf,
            );
            for (&target, &cur) in c.targets.iter().zip(&scratch.margin_buf[..len]) {
                let diff = (target - cur).abs();
                // NaN would fail the `>` comparison and be silently dropped,
                // letting a diverged fit report convergence.
                if diff.is_nan() {
                    return diff;
                }
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        max_diff
    }

    fn residual_sum_sq_diff<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
        scratch: &mut ScratchBuffers<T>,
        shape: &[usize],
        strides: &[usize],
    ) -> T {
        let mut sum_sq = T::zero();
        for c in constraints.constraints() {
            let len = c.targets.len();
            Self::compute_constraint_margin(
                matrix,
                c,
                shape,
                strides,
                &mut scratch.margin_buf[..len],
                &mut scratch.index_buf,
            );
            for (&target, &cur) in c.targets.iter().zip(&scratch.margin_buf[..len]) {
                let diff = target - cur;
                sum_sq = sum_sq + diff * diff;
            }
        }
        sum_sq
    }

    /// Max relative change in any cell between the previous and current iteration.
    fn residual_max_rel_change<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        scratch: &mut ScratchBuffers<T>,
        shape: &[usize],
    ) -> T {
        let prev = scratch
            .prev_cells
            .as_ref()
            .expect("prev_cells must be allocated for MaxRelativeChange");

        let total: usize = shape.iter().product();
        let mut max_change = T::zero();

        // Fast path: if we have direct access to flat data, zip directly.
        if let Some(data) = matrix.flat_data() {
            for (&cur, &old) in data[..total].iter().zip(&prev[..total]) {
                let denom = old.abs().max(T::epsilon());
                let rel = (cur - old).abs() / denom;
                // NaN would fail the `>` comparison and be silently dropped.
                if rel.is_nan() {
                    return rel;
                }
                if rel > max_change {
                    max_change = rel;
                }
            }
        } else {
            // Slow path: use index_buf from scratch instead of allocating.
            for (flat, &old) in prev[..total].iter().enumerate() {
                layout::unflatten(flat, shape, &mut scratch.index_buf);
                let cur = matrix.get(&scratch.index_buf);

                let denom = old.abs().max(T::epsilon());
                let rel = (cur - old).abs() / denom;
                if rel.is_nan() {
                    return rel;
                }
                if rel > max_change {
                    max_change = rel;
                }
            }
        }
        max_change
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    /// Validate every constraint against the matrix shape, then against each
    /// other.
    fn validate_constraints(
        constraints: &ValidatedConstraints<T>,
        shape: &[usize],
    ) -> Result<(), IpfError> {
        for c in constraints.constraints() {
            Self::validate_constraint_shape(c, shape)?;
        }
        constraints.check_contradictions(shape.len())
    }

    /// Validate that a constraint's axis is in bounds and its target length
    /// matches the matrix shape.
    fn validate_constraint_shape(
        constraint: &MarginalConstraint<T>,
        shape: &[usize],
    ) -> Result<(), IpfError> {
        let axis = constraint.axis;
        if axis >= shape.len() {
            return Err(IpfError::AxisOutOfBounds {
                axis,
                ndim: shape.len(),
            });
        }
        let expected_len: usize = match constraint.kind {
            ConstraintKind::Complementary => shape
                .iter()
                .enumerate()
                .filter(|&(d, _)| d != axis)
                .map(|(_, &s)| s)
                .product(),
            ConstraintKind::OneDimensional => shape[axis],
        };

        if constraint.targets.len() != expected_len {
            return Err(IpfError::ShapeMismatch {
                axis,
                expected: expected_len,
                got: constraint.targets.len(),
            });
        }
        Ok(())
    }

    /// Copy all matrix cells into a flat buffer (for `MaxRelativeChange`).
    fn snapshot_cells<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        buf: &mut [T],
        shape: &[usize],
        index_buf: &mut [usize],
    ) {
        // Fast path: direct copy from flat data.
        if let Some(data) = matrix.flat_data() {
            buf.copy_from_slice(data);
            return;
        }
        // Slow path: use caller-provided index_buf.
        let total: usize = shape.iter().product();
        for (flat, b) in buf[..total].iter_mut().enumerate() {
            layout::unflatten(flat, shape, index_buf);
            *b = matrix.get(index_buf);
        }
    }

    /// Coordinates of the first cell (in row-major order) matching `pred`.
    fn find_cell<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        shape: &[usize],
        index_buf: &mut [usize],
        pred: impl Fn(T) -> bool,
    ) -> Option<Vec<usize>> {
        // Fast path: scan flat data directly.
        if let Some(data) = matrix.flat_data() {
            let flat = data.iter().position(|&v| pred(v))?;
            layout::unflatten(flat, shape, index_buf);
            return Some(index_buf.to_vec());
        }
        // Slow path.
        let total: usize = shape.iter().product();
        for flat in 0..total {
            layout::unflatten(flat, shape, index_buf);
            if pred(matrix.get(index_buf)) {
                return Some(index_buf.to_vec());
            }
        }
        None
    }

    /// Scan for NaN/Inf and return an error if found.
    #[cfg(feature = "diagnostics")]
    fn check_finite<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        shape: &[usize],
        index_buf: &mut [usize],
    ) -> Result<(), IpfError> {
        Self::find_cell(matrix, shape, index_buf, |v| !v.is_finite())
            .map_or(Ok(()), |indices| Err(IpfError::Diverged { indices }))
    }
}

/// Fit a 2D matrix to row and column marginal targets.
///
/// Row targets correspond to axis 1 (row sums), column targets to axis 0
/// (column sums). The matrix is modified in-place.
///
/// # Errors
///
/// Returns a constraint-validation error ([`IpfError::NonFiniteTarget`],
/// [`IpfError::NegativeTarget`], [`IpfError::InconsistentMarginals`],
/// [`IpfError::ShapeMismatch`]) for bad targets, or a solver error such as
/// [`IpfError::StructuralZero`]; see [`IpfSolver::fit`].
pub fn ipf_2d<T: Float + Send + Sync>(
    matrix: &mut DenseMatrix<T>,
    row_targets: &[T],
    col_targets: &[T],
) -> Result<ConvergenceReport<T>, IpfError> {
    let constraints = ConstraintSet::new()
        .add_complementary(1, row_targets.to_vec())?
        .add_complementary(0, col_targets.to_vec())?
        .build()?;
    IpfSolver::new().fit(matrix, &constraints)
}

/// Same, but accepts a flat slice + dimensions and returns the fitted flat Vec.
///
/// # Errors
///
/// Returns [`IpfError::DataShapeMismatch`] if `data.len() != nrows * ncols`,
/// or any error [`ipf_2d`] can return.
pub fn ipf_2d_flat<T: Float + Send + Sync>(
    data: &[T],
    nrows: usize,
    ncols: usize,
    row_targets: &[T],
    col_targets: &[T],
) -> Result<(Vec<T>, ConvergenceReport<T>), IpfError> {
    let mut matrix = DenseMatrix::from_shape_vec(vec![nrows, ncols], data.to_vec())?;
    let report = ipf_2d(&mut matrix, row_targets, col_targets)?;
    Ok((matrix.into_raw_vec(), report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convergence::ConvergenceCriterion;

    #[test]
    fn test_default_config_values() {
        let default_config = ConvergenceConfig::<f64>::default();
        assert_eq!(default_config.max_iterations, 1000);
        assert!((default_config.tolerance - 1e-10).abs() < 1e-15);
        assert_eq!(default_config.criterion, ConvergenceCriterion::MaxAbsDiff);
    }

    #[test]
    fn test_fit_simple_2d() {
        use crate::marginals::ConstraintSet;
        use crate::types::DenseMatrix;

        // Create a simple 2x2 matrix with uniform values
        // [[1, 1],
        //  [1, 1]]
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0, 1.0, 1.0, 1.0])
            .expect("Failed to create matrix");

        // Set row targets: [10, 20] (total = 30)
        // Set col targets: [12, 18] (total = 30)
        // Note: axis 0 -> column sums, axis 1 -> row sums
        let constraints = ConstraintSet::new()
            .add_complementary(0, vec![10.0, 20.0])
            .expect("Failed to add constraint for axis 0 (column sums)")
            .add_complementary(1, vec![12.0, 18.0])
            .expect("Failed to add constraint for axis 1 (row sums)")
            .build()
            .expect("Failed to build constraints");

        let solver = IpfSolver::new();
        let report = solver
            .fit(&mut matrix, &constraints)
            .expect("Failed to fit");

        // Check that it converged
        assert!(report.converged);

        // Verify margins
        let axis0_margins = matrix.margin(0); // column sums
        assert!((axis0_margins[0] - 10.0).abs() < 1e-8);
        assert!((axis0_margins[1] - 20.0).abs() < 1e-8);

        let axis1_margins = matrix.margin(1); // row sums
        assert!((axis1_margins[0] - 12.0).abs() < 1e-8);
        assert!((axis1_margins[1] - 18.0).abs() < 1e-8);
    }

    #[test]
    fn test_fit_structural_zero() {
        use crate::marginals::ConstraintSet;
        use crate::types::DenseMatrix;

        // Create a matrix with a structural zero
        // [[0, 1],
        //  [1, 1]]
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![0.0, 1.0, 1.0, 1.0])
            .expect("Failed to create matrix");

        // Set row targets where the first row has nonzero target
        // but the first column sum is 0 + 1 = 1
        // This should work fine
        let constraints = ConstraintSet::new()
            .add_complementary(0, vec![5.0, 10.0])
            .expect("Failed to add row constraint")
            .add_complementary(1, vec![5.0, 10.0])
            .expect("Failed to add col constraint")
            .build()
            .expect("Failed to build constraints");

        let solver = IpfSolver::new();
        let report = solver.fit(&mut matrix, &constraints).unwrap();

        // This should succeed - structural zeros are OK if targets align
        assert!(report.converged);
        assert_eq!(matrix.get(&[0, 0]), 0.0);
    }

    #[test]
    fn test_fit_infeasible_structural_zero() {
        use crate::error::IpfError;
        use crate::marginals::ConstraintSet;
        use crate::types::DenseMatrix;

        // Create a matrix with an entire zero row
        // [[0, 0],
        //  [1, 1]]
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![0.0, 0.0, 1.0, 1.0])
            .expect("Failed to create matrix");

        // Set row targets where the zero row has nonzero target
        let constraints = ConstraintSet::new()
            .add_complementary(0, vec![5.0, 10.0])
            .expect("Failed to add row constraint")
            .add_complementary(1, vec![7.5, 7.5])
            .expect("Failed to add col constraint")
            .build()
            .expect("Failed to build constraints");

        let solver = IpfSolver::new();
        let result = solver.fit(&mut matrix, &constraints);

        // This should fail with StructuralZero error
        assert!(result.is_err());
        match result {
            Err(IpfError::StructuralZero { axis, index }) => {
                assert_eq!(axis, 1); // Column constraint
                assert_eq!(index, 0); // First row
            }
            _ => panic!("Expected StructuralZero error"),
        }
    }

    /// Fit a matrix with 1-D row and column targets using all defaults.
    fn fit_defaults<T: Float + Send + Sync>(
        seed: Vec<T>,
        rows: Vec<T>,
        cols: Vec<T>,
    ) -> Result<(DenseMatrix<T>, ConvergenceReport<T>), IpfError> {
        let mut matrix = DenseMatrix::from_shape_vec(vec![rows.len(), cols.len()], seed)?;
        let constraints = ConstraintSet::new()
            .add_1d(0, rows)?
            .add_1d(1, cols)?
            .build()?;
        let report = IpfSolver::new().fit(&mut matrix, &constraints)?;
        Ok((matrix, report))
    }

    #[test]
    fn test_f64_defaults_are_not_loosened() {
        // Only types too coarse for these values may use anything larger.
        assert_eq!(ConvergenceConfig::<f64>::default().tolerance, 1e-10);
        assert_eq!(IpfSolver::<f64>::new().min_margin, f64::EPSILON * 1e3);
    }

    #[test]
    fn test_seed_scale_does_not_matter() {
        // Same proportions at any magnitude give the same fit, however far
        // the seed is from the targets.
        for (scale, total) in [(1e-30, 1.0), (1e-6, 3.2e8), (1e30, 1.0)] {
            let seed = [1.0, 2.0, 3.0, 4.0].map(|v| v * scale).to_vec();
            let (matrix, report) = fit_defaults::<f64>(
                seed,
                vec![total * 0.5; 2],
                vec![total * 0.5; 2],
            )
            .unwrap();
            assert!(report.converged, "seed scale {scale:e}: {report:?}");
            assert!((matrix.margin(1)[0] / total - 0.5).abs() < 1e-9);
        }
    }

    #[test]
    fn test_f32_sample_counts_to_population_totals() {
        let (_, report) = fit_defaults(
            vec![100.0f32, 200.0, 300.0, 400.0],
            vec![1.6e8, 1.6e8],
            vec![1.6e8, 1.6e8],
        )
        .unwrap();
        assert!(report.converged, "{report:?}");
    }

    #[test]
    fn test_f32_small_category_is_not_a_structural_zero() {
        // One row holds 1 record while the rest average 10,000.
        let mut seed = vec![5000.0f32; 20];
        seed[0] = 0.5;
        seed[1] = 0.5;
        let (_, report) = fit_defaults(seed, vec![10_000.0; 10], vec![50_000.0; 2]).unwrap();
        assert!(report.converged, "{report:?}");
    }

    #[test]
    fn test_empty_row_is_a_structural_zero_at_any_scale() {
        // Exactly empty, or empty but for float dust.
        for scale in [1e-6, 1.0, 1e9] {
            for dust in [0.0, 1e-17] {
                let seed = [dust, 0.0, 1.0, 1.0].map(|v| v * scale).to_vec();
                let result = fit_defaults::<f64>(seed, vec![50.0; 2], vec![50.0; 2]);
                assert!(
                    matches!(result, Err(IpfError::StructuralZero { axis: 0, index: 0 })),
                    "scale {scale:e}, dust {dust:e}"
                );
            }
        }
    }

    #[test]
    fn test_negative_seed_rejected_untouched() {
        let seed = vec![1.0, 2.0, -0.5, 4.0];
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], seed.clone()).unwrap();
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![10.0, 10.0])
            .unwrap()
            .build()
            .unwrap();
        let result = IpfSolver::new().fit(&mut matrix, &constraints);
        assert_eq!(
            result.unwrap_err(),
            IpfError::NegativeSeed {
                indices: vec![1, 0]
            }
        );
        assert_eq!(matrix.into_raw_vec(), seed);
    }

    #[test]
    fn test_negative_zero_seed_accepted() {
        let (_, report) =
            fit_defaults(vec![-0.0, 1.0, 1.0, 1.0], vec![5.0, 10.0], vec![5.0, 10.0]).unwrap();
        assert!(report.converged);
    }

    /// Build a set naming the column margin twice, once per constraint kind.
    fn column_margin_twice(
        complementary: Vec<f64>,
        one_d: Vec<f64>,
        tolerance: f64,
    ) -> ValidatedConstraints<f64> {
        ConstraintSet::new()
            .add_complementary(0, complementary)
            .unwrap()
            .add_1d(1, one_d)
            .unwrap()
            .build_with_tolerance(tolerance)
            .unwrap()
    }

    #[test]
    fn test_contradictory_2d_constraints_rejected() {
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 3], vec![1.0; 6]).unwrap();
        let constraints =
            column_margin_twice(vec![10.0, 20.0, 30.0], vec![10.0, 30.0, 20.0], 1e-10);
        let expected = IpfError::ContradictoryConstraints {
            complementary_axis: 0,
            one_dimensional_axis: 1,
            index: 1,
        };
        let solver = IpfSolver::new();
        assert_eq!(
            solver.evaluate(&matrix, &constraints).unwrap_err(),
            expected
        );
        assert_eq!(solver.fit(&mut matrix, &constraints).unwrap_err(), expected);
        assert_eq!(matrix.into_raw_vec(), vec![1.0; 6]);
    }

    #[test]
    fn test_repeated_2d_constraint_within_tolerance_allowed() {
        // Saying the same thing twice is redundant, not contradictory, and
        // slack accepted by `build_with_tolerance` stays accepted here.
        for (one_d, tolerance) in [
            (vec![10.0, 20.0, 30.0], 1e-10),
            (vec![10.1, 20.0, 29.9], 0.01),
        ] {
            let mut matrix = DenseMatrix::from_shape_vec(vec![2, 3], vec![1.0; 6]).unwrap();
            let constraints = column_margin_twice(vec![10.0, 20.0, 30.0], one_d, tolerance);
            assert!(IpfSolver::new().fit(&mut matrix, &constraints).is_ok());
        }
    }

    #[test]
    fn test_both_kinds_on_different_margins_allowed() {
        // On a square matrix the lengths match, so only the axes tell a
        // contradiction from two independent margins.
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0; 4]).unwrap();
        let constraints = ConstraintSet::new()
            .add_complementary(0, vec![10.0, 20.0])
            .unwrap()
            .add_1d(0, vec![12.0, 18.0])
            .unwrap()
            .build()
            .unwrap();
        let report = IpfSolver::new().fit(&mut matrix, &constraints).unwrap();
        assert!(report.converged);
    }

    #[test]
    fn test_all_zero_seed_is_a_structural_zero() {
        let result = fit_defaults(vec![0.0f64; 4], vec![5.0, 5.0], vec![5.0, 5.0]);
        assert!(matches!(
            result,
            Err(IpfError::StructuralZero { axis: 0, index: 0 })
        ));
    }

    #[test]
    fn test_infinite_seed_is_not_reported_as_structural_zero() {
        let (_, report) = fit_defaults(
            vec![f64::INFINITY, 1.0, 1.0, 1.0],
            vec![5.0, 5.0],
            vec![5.0, 5.0],
        )
        .unwrap();
        assert!(!report.converged);
        assert!(report.final_residual.is_nan());
    }

    #[test]
    fn test_fit_1d_constraints_2d_matrix() {
        // 2x2 uniform seed, fit with 1-D marginals
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0, 1.0, 1.0, 1.0]).unwrap();

        // 1-D constraints: axis 0 targets [3, 3], axis 1 targets [3, 3]
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![3.0, 3.0])
            .unwrap()
            .add_1d(1, vec![3.0, 3.0])
            .unwrap()
            .build()
            .unwrap();

        let solver = IpfSolver::new();
        let report = solver.fit(&mut matrix, &constraints).unwrap();
        assert!(report.converged);

        // All cells should be 1.5 (6/4)
        for &v in matrix.flat_data().unwrap() {
            assert!((v - 1.5).abs() < 1e-6, "cell = {v}, expected 1.5");
        }
    }

    #[test]
    fn test_fit_1d_constraints_3d_matrix() {
        // 2x2x2 uniform seed
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2, 2], vec![1.0; 8]).unwrap();

        let constraints = ConstraintSet::new()
            .add_1d(0, vec![4.0, 4.0])
            .unwrap()
            .add_1d(1, vec![4.0, 4.0])
            .unwrap()
            .add_1d(2, vec![4.0, 4.0])
            .unwrap()
            .build()
            .unwrap();

        let solver = IpfSolver::new();
        let report = solver.fit(&mut matrix, &constraints).unwrap();
        assert!(report.converged);

        for &v in matrix.flat_data().unwrap() {
            assert!((v - 1.0).abs() < 1e-6, "cell = {v}, expected 1.0");
        }
    }

    #[test]
    fn test_fit_1d_constraints_asymmetric() {
        // 3x2 matrix: [[1,2],[3,4],[5,6]]
        let mut matrix =
            DenseMatrix::from_shape_vec(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        // 1-D targets: axis 0 (row variable) = [7, 7, 7], axis 1 (col variable) = [10.5, 10.5]
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![7.0, 7.0, 7.0])
            .unwrap()
            .add_1d(1, vec![10.5, 10.5])
            .unwrap()
            .build()
            .unwrap();

        let solver = IpfSolver::new();
        let report = solver.fit(&mut matrix, &constraints).unwrap();
        assert!(report.converged);

        // Check 1-D marginals: sum over axis 1 for each level of axis 0
        let data = matrix.flat_data().unwrap();
        let row_sums: Vec<f64> = data.chunks(2).map(|c| c.iter().sum()).collect();
        for (i, &s) in row_sums.iter().enumerate() {
            assert!((s - 7.0).abs() < 1e-6, "row {i} sum = {s}, expected 7.0");
        }

        // sum over axis 0 for each level of axis 1
        let col_sums: Vec<f64> = (0..2)
            .map(|c| data.iter().skip(c).step_by(2).sum())
            .collect();
        for (j, &s) in col_sums.iter().enumerate() {
            assert!((s - 10.5).abs() < 1e-6, "col {j} sum = {s}, expected 10.5");
        }
    }

    #[test]
    fn test_fit_1d_shape_validation() {
        let mut matrix = DenseMatrix::from_shape_vec(vec![3, 2], vec![1.0; 6]).unwrap();

        // Wrong length for 1-D: axis 0 has 3 levels but we give 2 targets
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![5.0, 5.0])
            .unwrap()
            .build()
            .unwrap();

        let solver = IpfSolver::new();
        let result = solver.fit(&mut matrix, &constraints);
        assert!(matches!(
            result,
            Err(IpfError::ShapeMismatch {
                axis: 0,
                expected: 3,
                got: 2
            })
        ));
    }

    #[test]
    fn test_fit_axis_out_of_bounds_1d() {
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0; 4]).unwrap();
        let constraints = ConstraintSet::new()
            .add_1d(5, vec![1.0, 1.0])
            .unwrap()
            .build()
            .unwrap();

        let result = IpfSolver::new().fit(&mut matrix, &constraints);
        assert!(matches!(
            result,
            Err(IpfError::AxisOutOfBounds { axis: 5, ndim: 2 })
        ));
    }

    #[test]
    fn test_fit_axis_out_of_bounds_complementary() {
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0; 4]).unwrap();
        let constraints = ConstraintSet::new()
            .add_complementary(7, vec![1.0; 4])
            .unwrap()
            .build()
            .unwrap();

        let result = IpfSolver::new().fit(&mut matrix, &constraints);
        assert!(matches!(
            result,
            Err(IpfError::AxisOutOfBounds { axis: 7, ndim: 2 })
        ));
    }

    #[test]
    fn test_fit_nan_seed_does_not_report_convergence() {
        // A NaN in the seed poisons the margins; the fit must not claim
        // convergence, and must stop early rather than spin to max_iterations.
        let mut matrix =
            DenseMatrix::from_shape_vec(vec![2, 2], vec![f64::NAN, 1.0, 1.0, 1.0]).unwrap();
        let constraints = ConstraintSet::new()
            .add_complementary(0, vec![10.0, 20.0])
            .unwrap()
            .add_complementary(1, vec![12.0, 18.0])
            .unwrap()
            .build()
            .unwrap();

        let report = IpfSolver::new().fit(&mut matrix, &constraints).unwrap();
        assert!(!report.converged);
        assert!(report.final_residual.is_nan());
        assert_eq!(report.iterations, 1);
    }

    #[test]
    fn test_fit_nan_seed_max_relative_change() {
        let config = ConvergenceConfig {
            max_iterations: 1000,
            tolerance: 1e-10,
            criterion: ConvergenceCriterion::MaxRelativeChange,
        };
        let mut matrix =
            DenseMatrix::from_shape_vec(vec![2, 2], vec![f64::NAN, 1.0, 1.0, 1.0]).unwrap();
        let constraints = ConstraintSet::new()
            .add_complementary(0, vec![10.0, 20.0])
            .unwrap()
            .add_complementary(1, vec![12.0, 18.0])
            .unwrap()
            .build()
            .unwrap();

        let report = IpfSolver::with_config(config)
            .fit(&mut matrix, &constraints)
            .unwrap();
        assert!(!report.converged);
        assert!(report.final_residual.is_nan());
    }

    fn fit_max_relative_change(
        matrix: &mut DenseMatrix<f64>,
        constraints: &ValidatedConstraints<f64>,
        tolerance: f64,
    ) -> ConvergenceReport<f64> {
        IpfSolver::with_config(ConvergenceConfig {
            max_iterations: 1000,
            tolerance,
            criterion: ConvergenceCriterion::MaxRelativeChange,
        })
        .fit(matrix, constraints)
        .unwrap()
    }

    #[test]
    fn test_max_relative_change_infeasible_not_converged() {
        // Rows 0 and 1 only have cells in column 0, so they need 20 from a
        // column whose target is 15. The cells settle, but on wrong margins.
        let mut matrix =
            DenseMatrix::from_shape_vec(vec![3, 2], vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0]).unwrap();
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![10.0, 10.0, 10.0])
            .unwrap()
            .add_1d(1, vec![15.0, 15.0])
            .unwrap()
            .build()
            .unwrap();

        let report = fit_max_relative_change(&mut matrix, &constraints, 1e-10);
        assert!(!report.converged);
        // The cells really did settle; only the margin check catches this.
        assert!(report.final_residual <= 1e-10);
    }

    #[test]
    fn test_max_relative_change_mismatched_totals_not_converged() {
        let mut matrix =
            DenseMatrix::from_shape_vec(vec![2, 2], vec![10.0, 20.0, 30.0, 40.0]).unwrap();
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![48.0, 52.0])
            .unwrap()
            .add_1d(1, vec![51.0, 48.9])
            .unwrap()
            .build_with_tolerance(0.01)
            .unwrap();

        let report = fit_max_relative_change(&mut matrix, &constraints, 1e-10);
        assert!(!report.converged);
    }

    #[test]
    fn test_max_relative_change_feasible_meets_targets() {
        // A strongly associated seed converges slowly, so small per-iteration
        // changes don't by themselves imply small margin errors.
        for tolerance in [1e-3, 1e-6, 1e-10] {
            let mut matrix =
                DenseMatrix::from_shape_vec(vec![2, 2], vec![1000.0, 1.0, 1.0, 1000.0]).unwrap();
            let constraints = ConstraintSet::new()
                .add_1d(0, vec![30.0, 70.0])
                .unwrap()
                .add_1d(1, vec![60.0, 40.0])
                .unwrap()
                .build()
                .unwrap();

            let report = fit_max_relative_change(&mut matrix, &constraints, tolerance);
            assert!(report.converged, "tolerance {tolerance}: {report:?}");
            for (sum, target) in matrix.margin(1).iter().zip([30.0, 70.0]) {
                assert!(
                    (sum - target).abs() <= tolerance * 100.0,
                    "tolerance {tolerance}: row sum {sum}, target {target}"
                );
            }
        }
    }

    #[test]
    fn test_max_relative_change_allows_margin_rounding_f32() {
        // The cells reach a fixed point, but their f32 sums stay about one
        // epsilon off target, just over the 1e-7 tolerance. No further
        // iteration can improve that, so it must count as converged.
        let mut matrix =
            DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0f32, 1.0, 4.0, 1.0]).unwrap();
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![0.1f32, 0.9])
            .unwrap()
            .add_1d(1, vec![0.4f32, 0.6])
            .unwrap()
            .build_with_tolerance(1e-6)
            .unwrap();

        let report = IpfSolver::with_config(ConvergenceConfig {
            max_iterations: 1000,
            tolerance: 1e-7f32,
            criterion: ConvergenceCriterion::MaxRelativeChange,
        })
        .fit(&mut matrix, &constraints)
        .unwrap();
        assert!(report.converged, "{report:?}");
    }

    #[test]
    fn test_fit_population_scale_converges() {
        // Targets summing to 2e8: an absolute tolerance of 1e-10 is below f64
        // resolution at this magnitude, so convergence must be judged relative
        // to the grand total.
        let n = 50usize;
        let seed: Vec<f64> = (0..n * n).map(|i| 1.0 + (i % 17) as f64).collect();
        let mut matrix = DenseMatrix::from_shape_vec(vec![n, n], seed).unwrap();

        let total = 2.0e8;
        let row_targets = vec![total / n as f64; n];
        let mut col_targets = vec![total / n as f64 * 0.9; n - 1];
        let partial: f64 = col_targets.iter().sum();
        col_targets.push(total - partial);

        let constraints = ConstraintSet::new()
            .add_complementary(1, row_targets)
            .unwrap()
            .add_complementary(0, col_targets)
            .unwrap()
            .build()
            .unwrap();

        let report = IpfSolver::new().fit(&mut matrix, &constraints).unwrap();
        assert!(
            report.converged,
            "population-scale fit did not converge: residual {:e} after {} iterations",
            report.final_residual, report.iterations
        );
        // The relative threshold must still demand real accuracy: 1e-10 * 2e8
        // allows at most 0.02 absolute margin error.
        assert!(report.final_residual <= 1e-10 * total);
    }

    #[test]
    fn test_fit_population_scale_sum_squared() {
        let config = ConvergenceConfig {
            max_iterations: 1000,
            tolerance: 1e-20,
            criterion: ConvergenceCriterion::SumSquaredDiff,
        };
        let n = 20usize;
        let seed: Vec<f64> = (0..n * n).map(|i| 1.0 + (i % 7) as f64).collect();
        let mut matrix = DenseMatrix::from_shape_vec(vec![n, n], seed).unwrap();

        let total = 1.0e8;
        let row_targets = vec![total / n as f64; n];
        let col_targets = vec![total / n as f64; n];

        let constraints = ConstraintSet::new()
            .add_complementary(1, row_targets)
            .unwrap()
            .add_complementary(0, col_targets)
            .unwrap()
            .build()
            .unwrap();

        let report = IpfSolver::with_config(config)
            .fit(&mut matrix, &constraints)
            .unwrap();
        assert!(report.converged);
    }

    #[test]
    fn test_evaluate_reports_without_fitting() {
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0; 4]).unwrap();
        let constraints = ConstraintSet::new()
            .add_complementary(0, vec![10.0, 20.0])
            .unwrap()
            .add_complementary(1, vec![12.0, 18.0])
            .unwrap()
            .build()
            .unwrap();

        let solver = IpfSolver::new();
        let before = solver.evaluate(&matrix, &constraints).unwrap();
        assert!(!before.converged);
        assert_eq!(before.iterations, 0);
        // Seed margins are [2, 2] vs targets [10, 20] → residual 18.
        assert!((before.final_residual - 18.0).abs() < 1e-12);

        assert!(solver.fit(&mut matrix, &constraints).unwrap().converged);
        let after = solver.evaluate(&matrix, &constraints).unwrap();
        assert!(after.converged);
        assert!(after.final_residual < before.final_residual);
    }

    #[test]
    fn test_evaluate_validates_constraints() {
        let matrix = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0; 4]).unwrap();
        let constraints = ConstraintSet::new()
            .add_1d(9, vec![1.0, 1.0])
            .unwrap()
            .build()
            .unwrap();
        let result = IpfSolver::new().evaluate(&matrix, &constraints);
        assert!(matches!(
            result,
            Err(IpfError::AxisOutOfBounds { axis: 9, ndim: 2 })
        ));
    }

    #[test]
    fn test_fit_3d_complementary_all_axes() {
        // Exercises both branches of the flat factor application: inner > 1
        // (axes 0 and 1) and inner == 1 (axis 2). Targets come from a real
        // reference table so the three margin tables are mutually consistent.
        let reference =
            DenseMatrix::from_shape_vec(vec![2, 3, 2], (1..=12).map(f64::from).collect()).unwrap();
        let t0 = reference.margin(0); // len 3*2
        let t1 = reference.margin(1); // len 2*2
        let t2 = reference.margin(2); // len 2*3

        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 3, 2], vec![1.0; 12]).unwrap();
        let constraints = ConstraintSet::new()
            .add_complementary(0, t0.clone())
            .unwrap()
            .add_complementary(1, t1.clone())
            .unwrap()
            .add_complementary(2, t2.clone())
            .unwrap()
            .build()
            .unwrap();

        let report = IpfSolver::new().fit(&mut matrix, &constraints).unwrap();
        assert!(report.converged);

        for (axis, targets) in [(0, &t0), (1, &t1), (2, &t2)] {
            let margins = matrix.margin(axis);
            for (i, (&m, &t)) in margins.iter().zip(targets.iter()).enumerate() {
                assert!(
                    (m - t).abs() < 1e-6,
                    "axis {axis} margin {i}: got {m}, expected {t}"
                );
            }
        }
    }

    #[test]
    fn test_fit_zero_sized_dimension_1d() {
        // Shape [2, 0]: no cells. Zero targets are trivially satisfied.
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 0], vec![]).unwrap();
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![0.0, 0.0])
            .unwrap()
            .build()
            .unwrap();

        let report = IpfSolver::new().fit(&mut matrix, &constraints).unwrap();
        assert!(report.converged);
    }

    #[test]
    fn test_fit_zero_sized_dimension_nonzero_target() {
        // No cells but a nonzero target: structurally infeasible, not a panic.
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 0], vec![]).unwrap();
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![5.0, 5.0])
            .unwrap()
            .build()
            .unwrap();

        let result = IpfSolver::new().fit(&mut matrix, &constraints);
        assert!(matches!(
            result,
            Err(IpfError::StructuralZero { axis: 0, index: 0 })
        ));
    }

    #[test]
    fn test_fit_zero_sized_dimension_complementary() {
        // Complementary margin over axis 1 has 2 entries (product of the
        // other dims), all zero since there are no cells.
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 0], vec![]).unwrap();
        let constraints = ConstraintSet::new()
            .add_complementary(1, vec![0.0, 0.0])
            .unwrap()
            .build()
            .unwrap();

        let report = IpfSolver::new().fit(&mut matrix, &constraints).unwrap();
        assert!(report.converged);
    }

    #[test]
    fn test_fit_1d_single_variable() {
        // 1-D: single variable with 3 levels
        let mut matrix = DenseMatrix::from_shape_vec(vec![3], vec![2.0, 2.0, 1.0]).unwrap();

        let constraints = ConstraintSet::new()
            .add_1d(0, vec![4.0, 2.0, 4.0])
            .unwrap()
            .build()
            .unwrap();

        let solver = IpfSolver::new();
        let report = solver.fit(&mut matrix, &constraints).unwrap();
        assert!(report.converged);

        let data = matrix.flat_data().unwrap();
        assert!((data[0] - 4.0).abs() < 1e-6);
        assert!((data[1] - 2.0).abs() < 1e-6);
        assert!((data[2] - 4.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use crate::marginals::ConstraintSet;
    use crate::types::DenseMatrix;
    use proptest::prelude::*;

    // Generate a positive f64 in a reasonable range for IPF
    fn positive_value() -> impl Strategy<Value = f64> {
        0.1f64..100.0f64
    }

    // Generate consistent row and column targets for a given matrix size
    fn consistent_targets(
        nrows: usize,
        ncols: usize,
    ) -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
        // Generate row targets
        proptest::collection::vec(positive_value(), nrows).prop_flat_map(move |row_targets| {
            let grand_total: f64 = row_targets.iter().sum();
            // Generate column targets that sum to the same grand total
            // by generating n-1 values and computing the last one
            proptest::collection::vec(positive_value(), ncols - 1).prop_map(
                move |mut col_targets| {
                    let partial_sum: f64 = col_targets.iter().sum();
                    let last_col = grand_total - partial_sum;
                    // Ensure the last value is positive
                    if last_col > 0.0 {
                        col_targets.push(last_col);
                        (row_targets.clone(), col_targets)
                    } else {
                        // Fallback: scale to make it work
                        let scale = grand_total / (partial_sum + 1.0);
                        col_targets.iter_mut().for_each(|x| *x *= scale);
                        col_targets.push(grand_total - col_targets.iter().sum::<f64>());
                        (row_targets.clone(), col_targets)
                    }
                },
            )
        })
    }

    proptest! {
        #[test]
        fn prop_ipf_converges_and_matches_targets(
            (row_targets, col_targets) in (2usize..10, 2usize..10)
                .prop_flat_map(|(nr, nc)| consistent_targets(nr, nc))
        ) {
            // Generate a random seed matrix with positive values
            let nrows = row_targets.len();
            let ncols = col_targets.len();
            let size = nrows * ncols;
            let seed_data: Vec<f64> = (0..size).map(|i| 1.0 + (i as f64) * 0.5).collect();
            let mut matrix = DenseMatrix::from_shape_vec(
                vec![nrows, ncols],
                seed_data,
            ).expect("Failed to create matrix");

            // Build constraints
            let constraints = ConstraintSet::new()
                .add_complementary(1, row_targets.clone()).expect("Failed to add row constraint")
                .add_complementary(0, col_targets.clone()).expect("Failed to add col constraint")
                .build().expect("Failed to build constraints");

            // Run IPF
            let solver = IpfSolver::new();
            let report = solver.fit(&mut matrix, &constraints).expect("IPF failed to converge");

            // Verify convergence
            prop_assert!(report.converged, "IPF did not converge");

            // Verify row margins match targets
            let actual_row_margins = matrix.margin(1);
            for (i, (&actual, &target)) in actual_row_margins.iter().zip(&row_targets).enumerate() {
                prop_assert!(
                    (actual - target).abs() < 1e-6,
                    "Row {} margin mismatch: got {}, expected {}",
                    i, actual, target
                );
            }

            // Verify column margins match targets
            let actual_col_margins = matrix.margin(0);
            for (j, (&actual, &target)) in actual_col_margins.iter().zip(&col_targets).enumerate() {
                prop_assert!(
                    (actual - target).abs() < 1e-6,
                    "Column {} margin mismatch: got {}, expected {}",
                    j, actual, target
                );
            }

            // Verify all values remain non-negative
            for i in 0..nrows {
                for j in 0..ncols {
                    let val = matrix.get(&[i, j]);
                    prop_assert!(val >= 0.0, "Negative value at [{}, {}]: {}", i, j, val);
                }
            }
        }

        #[test]
        fn prop_f32_converges_with_defaults(
            (row_targets, col_targets) in (2usize..10, 2usize..10)
                .prop_flat_map(|(nr, nc)| consistent_targets(nr, nc)),
            total in prop::sample::select(vec![1.0f64, 100.0, 1e6, 3.3e8]),
        ) {
            let grand_total: f64 = row_targets.iter().sum();
            let to_f32 = |v: &[f64]| -> Vec<f32> {
                v.iter().map(|x| (x / grand_total * total) as f32).collect()
            };
            let shape = vec![row_targets.len(), col_targets.len()];
            let mut matrix = DenseMatrix::<f32>::from_fn(shape, |i| {
                1.0 + ((i[0] * 7 + i[1] * 3) % 11) as f32
            });
            let report = ipf_2d(&mut matrix, &to_f32(&row_targets), &to_f32(&col_targets))
                .expect("feasible f32 fit was rejected");
            prop_assert!(report.converged, "{report:?}");
        }

        #[test]
        fn prop_ipf_preserves_grand_total(
            (row_targets, col_targets) in (2usize..8, 2usize..8)
                .prop_flat_map(|(nr, nc)| consistent_targets(nr, nc))
        ) {
            let nrows = row_targets.len();
            let ncols = col_targets.len();
            let size = nrows * ncols;
            let seed_data: Vec<f64> = (0..size).map(|i| 1.0 + (i as f64) * 0.3).collect();

            let mut matrix = DenseMatrix::from_shape_vec(
                vec![nrows, ncols],
                seed_data.clone(),
            ).expect("Failed to create matrix");

            let expected_grand_total: f64 = row_targets.iter().sum();

            let constraints = ConstraintSet::new()
                .add_complementary(1, row_targets.clone()).expect("Failed to add row constraint")
                .add_complementary(0, col_targets.clone()).expect("Failed to add col constraint")
                .build().expect("Failed to build constraints");

            let solver = IpfSolver::new();
            let report = solver.fit(&mut matrix, &constraints).expect("IPF failed");
            prop_assert!(report.converged);

            // Compute grand total from the fitted matrix
            let mut grand_total = 0.0;
            for i in 0..nrows {
                for j in 0..ncols {
                    grand_total += matrix.get(&[i, j]);
                }
            }

            prop_assert!(
                (grand_total - expected_grand_total).abs() < 1e-5,
                "Grand total mismatch: got {}, expected {}",
                grand_total, expected_grand_total
            );
        }

        #[test]
        fn prop_ipf_handles_uniform_seed(
            uniform_value in 0.1f64..10.0f64,
            (row_targets, col_targets) in (2usize..10, 2usize..10)
                .prop_flat_map(|(nr, nc)| consistent_targets(nr, nc))
        ) {
            let nrows = row_targets.len();
            let ncols = col_targets.len();
            // Create uniform seed matrix
            let size = nrows * ncols;
            let seed_data = vec![uniform_value; size];
            let mut matrix = DenseMatrix::from_shape_vec(
                vec![nrows, ncols],
                seed_data,
            ).expect("Failed to create matrix");

            let constraints = ConstraintSet::new()
                .add_complementary(1, row_targets.clone()).expect("Failed to add row constraint")
                .add_complementary(0, col_targets.clone()).expect("Failed to add col constraint")
                .build().expect("Failed to build constraints");

            let solver = IpfSolver::new();
            let report = solver.fit(&mut matrix, &constraints).expect("IPF failed");

            prop_assert!(report.converged, "IPF did not converge on uniform seed");

            // Verify margins
            let actual_row_margins = matrix.margin(1);
            for (&actual, &target) in actual_row_margins.iter().zip(&row_targets) {
                prop_assert!((actual - target).abs() < 1e-6);
            }

            let actual_col_margins = matrix.margin(0);
            for (&actual, &target) in actual_col_margins.iter().zip(&col_targets) {
                prop_assert!((actual - target).abs() < 1e-6);
            }
        }
    }
}
