use num_traits::Float;

use crate::convergence::{ConvergenceConfig, ConvergenceCriterion, ConvergenceReport};
use crate::error::IpfError;
use crate::marginals::{MarginalConstraint, ValidatedConstraints};
use crate::types::IpfMatrix;

// ---------------------------------------------------------------------------
// Scratch buffers: one allocation before the loop, zero inside it.
// ---------------------------------------------------------------------------

/// All mutable working memory for the solver, allocated once in `fit()`.
struct ScratchBuffers<T: Float> {
    /// Reusable buffer for margin computation (avoids Vec alloc per call).
    /// Sized to the largest margin across all constraints.
    margin_buf: Vec<T>,

    /// Scaling factors buffer, same size as margin_buf.
    factor_buf: Vec<T>,

    /// N-dimensional index scratch space (len == ndim).
    index_buf: Vec<usize>,

    /// Flat copy of previous iteration's matrix, only allocated when the
    /// convergence criterion is `MaxRelativeChange`.
    prev_cells: Option<Vec<T>>,

    /// Per-iteration residuals, only allocated when diagnostics are on.
    residual_history: Option<Vec<T>>,
}

impl<T: Float> ScratchBuffers<T> {
    fn new(
        shape: &[usize],
        constraints: &ValidatedConstraints<T>,
        criterion: &ConvergenceCriterion,
        diagnostics: bool,
    ) -> Self {
        let max_margin_len = constraints
            .constraints()
            .iter()
            .map(|c| shape.iter().enumerate().filter(|&(d, _)| d != c.axis).map(|(_, &s)| s).product::<usize>())
            // For the simple case: margin along axis `a` has length = product of all dims except `a`.
            // But the *targets* vector length is shape[other_dims...], which for 2D is just shape[1-axis].
            // More precisely, margin(axis) returns one value per "fiber" perpendicular to `axis`,
            // which has length = product of shape elements excluding shape[axis].
            // However, the targets vec length (and thus the loop count in apply_constraint) is
            // simpler: it equals the number of slices along the *other* axes.
            // We just need enough room for the largest targets vec.
            .max()
            .unwrap_or(0);

        // A simpler sizing: the margin for axis `a` has the same length as `constraint.targets`.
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

        Self {
            margin_buf: vec![T::zero(); margin_len],
            factor_buf: vec![T::zero(); margin_len],
            index_buf: vec![0usize; shape.len()],
            prev_cells,
            residual_history: if diagnostics { Some(Vec::new()) } else { None },
        }
    }
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

pub struct IpfSolver<T: Float> {
    config: ConvergenceConfig<T>,
    diagnostics: bool,
}

impl<T: Float> IpfSolver<T> {
    pub fn new() -> Self {
        Self {
            config: ConvergenceConfig::default(),
            diagnostics: false,
        }
    }

    pub fn with_config(config: ConvergenceConfig<T>) -> Self {
        Self {
            config,
            diagnostics: false,
        }
    }

    pub fn diagnostics(mut self, enabled: bool) -> Self {
        self.diagnostics = enabled;
        self
    }

    // -----------------------------------------------------------------------
    // Primary entry point
    // -----------------------------------------------------------------------

    pub fn fit<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        constraints: &ValidatedConstraints<T>,
    ) -> Result<ConvergenceReport<T>, IpfError> {
        let shape = matrix.shape().to_vec();
        let ndim = shape.len();

        // Validate constraint shapes against matrix up front.
        for c in constraints.constraints() {
            Self::validate_constraint_shape(c, &shape)?;
        }

        let mut scratch = ScratchBuffers::new(
            &shape,
            constraints,
            &self.config.criterion,
            self.diagnostics,
        );

        let mut iterations = 0usize;
        let mut converged = false;
        let mut final_residual = T::infinity();

        for iter in 0..self.config.max_iterations {
            iterations = iter + 1;

            // Snapshot cells *before* this iteration if we need relative change.
            if let Some(ref mut prev) = scratch.prev_cells {
                Self::snapshot_cells(matrix, prev, &shape);
            }

            // Apply each marginal constraint in order.
            for constraint in constraints.constraints() {
                self.apply_constraint(matrix, constraint, &shape, &mut scratch)?;
            }

            // Early divergence detection: scan for NaN/Inf after each full pass.
            // Gated behind diagnostics to avoid the scan cost in production.
            if self.diagnostics {
                Self::check_finite(matrix, &shape, &mut scratch.index_buf)?;
            }

            // Compute residual and test convergence.
            let residual = self.compute_residual(matrix, constraints, &scratch, &shape);
            final_residual = residual;

            if let Some(ref mut history) = scratch.residual_history {
                history.push(residual);
            }

            if residual <= self.config.tolerance {
                converged = true;
                break;
            }
        }

        if !converged {
            let report = ConvergenceReport {
                converged: false,
                iterations,
                final_residual,
                residual_history: scratch.residual_history,
            };
            return Err(IpfError::NotConverged(report));
        }

        Ok(ConvergenceReport {
            converged,
            iterations,
            final_residual,
            residual_history: scratch.residual_history,
        })
    }

    // -----------------------------------------------------------------------
    // Constraint application
    // -----------------------------------------------------------------------

    fn apply_constraint<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        constraint: &MarginalConstraint<T>,
        shape: &[usize],
        scratch: &mut ScratchBuffers<T>,
    ) -> Result<(), IpfError> {
        let axis = constraint.axis;
        let margin_len = constraint.targets.len();

        // Compute current margins into pre-allocated buffer (zero-alloc).
        matrix.margin_into(axis, &mut scratch.margin_buf[..margin_len]);

        // Compute scaling factors in bulk, checking for structural zeros.
        for i in 0..margin_len {
            let target = constraint.targets[i];
            let current = scratch.margin_buf[i];

            if current == T::zero() {
                if target != T::zero() {
                    return Err(IpfError::StructuralZero { axis, index: i });
                }
                // Both zero — factor is irrelevant, set to 1 to avoid 0/0.
                scratch.factor_buf[i] = T::one();
            } else {
                scratch.factor_buf[i] = target / current;
            }
        }

        // Apply factors. Try the fast path first: if the matrix supports
        // contiguous slice scaling along this axis, use that (autovectorizes).
        // Otherwise fall back to the generic N-D element-wise path.
        if matrix.supports_fast_axis_scale(axis) {
            for i in 0..margin_len {
                let factor = scratch.factor_buf[i];
                if factor == T::one() {
                    continue; // skip no-ops (structural zeros, already-matched slices)
                }
                matrix.scale_axis_slice(axis, i, factor);
            }
        } else {
            self.apply_factors_generic(matrix, axis, &scratch.factor_buf[..margin_len], shape, &mut scratch.index_buf);
        }

        Ok(())
    }

    /// Generic N-dimensional factor application. Works for any `IpfMatrix`
    /// regardless of memory layout, but goes through `get`/`set` per element.
    fn apply_factors_generic<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        axis: usize,
        factors: &[T],
        shape: &[usize],
        index_buf: &mut [usize],
    ) {
        let ndim = shape.len();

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
        let margin_shape: Vec<usize> = shape.iter().enumerate()
            .filter(|&(d, _)| d != axis)
            .map(|(_, &s)| s)
            .collect();
        let margin_strides = Self::compute_strides(&margin_shape);

        for flat in 0..total {
            // Decompose flat index into N-D coordinates.
            Self::unflatten(flat, shape, index_buf);

            // Compute the margin index from coordinates on all axes except `axis`.
            let mut margin_idx = 0usize;
            let mut stride_pos = 0;
            for d in 0..ndim {
                if d == axis {
                    continue;
                }
                margin_idx += index_buf[d] * margin_strides[stride_pos];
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
    // Convergence residual
    // -----------------------------------------------------------------------

    fn compute_residual<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
        scratch: &ScratchBuffers<T>,
        shape: &[usize],
    ) -> T {
        match self.config.criterion {
            ConvergenceCriterion::MaxAbsDiff => {
                self.residual_max_abs_diff(matrix, constraints)
            }
            ConvergenceCriterion::SumSquaredDiff => {
                self.residual_sum_sq_diff(matrix, constraints)
            }
            ConvergenceCriterion::MaxRelativeChange => {
                self.residual_max_rel_change(matrix, scratch, shape)
            }
        }
    }

    fn residual_max_abs_diff<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
    ) -> T {
        let mut max_diff = T::zero();
        for c in constraints.constraints() {
            // NOTE: This still allocates via `margin()`. If this is a bottleneck,
            // the caller can provide a scratch-aware path. For convergence checks
            // (once per iteration, not once per constraint-per-iteration), the cost
            // is typically acceptable.
            let current = matrix.margin(c.axis);
            for (&target, &cur) in c.targets.iter().zip(&current) {
                let diff = (target - cur).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        max_diff
    }

    fn residual_sum_sq_diff<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
    ) -> T {
        let mut sum_sq = T::zero();
        for c in constraints.constraints() {
            let current = matrix.margin(c.axis);
            for (&target, &cur) in c.targets.iter().zip(&current) {
                let diff = target - cur;
                sum_sq = sum_sq + diff * diff;
            }
        }
        sum_sq
    }

    /// Max relative change in any cell between the previous and current iteration.
    fn residual_max_rel_change<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &M,
        scratch: &ScratchBuffers<T>,
        shape: &[usize],
    ) -> T {
        let prev = scratch.prev_cells.as_ref()
            .expect("prev_cells must be allocated for MaxRelativeChange");

        let total: usize = shape.iter().product();
        let mut index_buf = vec![0usize; shape.len()];
        let mut max_change = T::zero();

        for flat in 0..total {
            Self::unflatten(flat, shape, &mut index_buf);
            let cur = matrix.get(&index_buf);
            let old = prev[flat];

            // Relative change: |new - old| / max(|old|, epsilon)
            // Using epsilon avoids division by zero for cells that were zero.
            let denom = old.abs().max(T::epsilon());
            let rel = (cur - old).abs() / denom;
            if rel > max_change {
                max_change = rel;
            }
        }
        max_change
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    /// Validate that a constraint's target length matches the matrix shape.
    fn validate_constraint_shape(
        constraint: &MarginalConstraint<T>,
        shape: &[usize],
    ) -> Result<(), IpfError> {
        let axis = constraint.axis;
        // The margin along `axis` has one entry per combination of all *other* dims.
        let expected_len: usize = shape.iter().enumerate()
            .filter(|&(d, _)| d != axis)
            .map(|(_, &s)| s)
            .product();

        if constraint.targets.len() != expected_len {
            return Err(IpfError::ShapeMismatch {
                axis,
                expected: expected_len,
                got: constraint.targets.len(),
            });
        }
        Ok(())
    }

    /// Copy all matrix cells into a flat buffer (for MaxRelativeChange).
    fn snapshot_cells<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        buf: &mut [T],
        shape: &[usize],
    ) {
        let mut index = vec![0usize; shape.len()];
        let total: usize = shape.iter().product();
        for flat in 0..total {
            Self::unflatten(flat, shape, &mut index);
            buf[flat] = matrix.get(&index);
        }
    }

    /// Scan for NaN/Inf and return an error if found.
    fn check_finite<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        shape: &[usize],
        index_buf: &mut [usize],
    ) -> Result<(), IpfError> {
        let total: usize = shape.iter().product();
        for flat in 0..total {
            Self::unflatten(flat, shape, index_buf);
            let val = matrix.get(index_buf);
            if !val.is_finite() {
                return Err(IpfError::Diverged {
                    indices: index_buf.to_vec(),
                });
            }
        }
        Ok(())
    }

    /// Row-major strides from a shape.
    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let n = shape.len();
        if n == 0 {
            return vec![];
        }
        let mut strides = vec![1usize; n];
        for i in (0..n.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }

    /// Convert a flat (row-major) index into N-D coordinates.
    fn unflatten(mut flat: usize, shape: &[usize], out: &mut [usize]) {
        for d in (0..shape.len()).rev() {
            out[d] = flat % shape[d];
            flat /= shape[d];
        }
    }
}
