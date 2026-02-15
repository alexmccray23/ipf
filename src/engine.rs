use num_traits::Float;

use crate::convergence::{ConvergenceConfig, ConvergenceCriterion, ConvergenceReport};
use crate::error::IpfError;
use crate::marginals::{ConstraintSet, MarginalConstraint, ValidatedConstraints};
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
        criterion: &ConvergenceCriterion,
        diagnostics: bool,
    ) -> Self {
        let max_margin_len = constraints
            .constraints()
            .iter()
            .map(|c| {
                shape
                    .iter()
                    .enumerate()
                    .filter(|&(d, _)| d != c.axis)
                    .map(|(_, &s)| s)
                    .product::<usize>()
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

pub struct IpfSolver<T: Float + Send + Sync> {
    config: ConvergenceConfig<T>,
    #[cfg(feature = "diagnostics")]
    diagnostics: bool,
    /// Margins below this threshold are treated as zero in the structural-zero
    /// check. This prevents denormals from producing extreme scaling factors.
    min_margin: T,
}

impl<T: Float + Send + Sync> IpfSolver<T> {
    pub fn new() -> Self {
        Self {
            config: ConvergenceConfig::default(),
            #[cfg(feature = "diagnostics")]
            diagnostics: false,
            min_margin: T::epsilon() * T::from(1e3).unwrap(),
        }
    }
    pub fn with_config(config: ConvergenceConfig<T>) -> Self {
        Self {
            config,
            #[cfg(feature = "diagnostics")]
            diagnostics: false,
            min_margin: T::epsilon() * T::from(1e3).unwrap(),
        }
    }
    #[cfg(feature = "diagnostics")]
    pub const fn diagnostics(mut self, enabled: bool) -> Self {
        self.diagnostics = enabled;
        self
    }
    #[cfg(not(feature = "diagnostics"))]
    pub const fn diagnostics(self, _enabled: bool) -> Self {
        self
    }
    /// Set the minimum margin threshold. Margins with absolute value below
    /// this are treated as zero in the structural-zero check, preventing
    /// denormals from producing extreme scaling factors.
    pub const fn min_margin(mut self, threshold: T) -> Self {
        self.min_margin = threshold;
        self
    }

    /// Run IPF in-place on the given matrix.
    /// This is the primary entry point.
    pub fn fit<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        constraints: &ValidatedConstraints<T>,
    ) -> Result<ConvergenceReport<T>, IpfError<T>> {
        let shape = matrix.shape().to_vec();
        let _ndim = shape.len();

        // Validate constraint shapes against matrix up front.
        for c in constraints.constraints() {
            Self::validate_constraint_shape(c, &shape)?;
        }

        let diagnostics_enabled = {
            #[cfg(feature = "diagnostics")]
            { self.diagnostics }
            #[cfg(not(feature = "diagnostics"))]
            { false }
        };
        let mut scratch = ScratchBuffers::new(
            &shape,
            constraints,
            &self.config.criterion,
            diagnostics_enabled,
        );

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
                self.apply_constraint(matrix, constraint, &shape, &mut scratch)?;
            }

            // Early divergence detection: scan for NaN/Inf after each full pass.
            // Gated behind diagnostics to avoid the scan cost in production.
            #[cfg(feature = "diagnostics")]
            if self.diagnostics {
                Self::check_finite(matrix, &shape, &mut scratch.index_buf)?;
            }

            // Compute residual and test convergence.
            let residual = self.compute_residual(matrix, constraints, &mut scratch, &shape);
            final_residual = residual;

            #[cfg(feature = "diagnostics")]
            if let Some(ref mut history) = scratch.residual_history {
                history.push(residual);
            }

            if residual <= self.config.tolerance {
                converged = true;
                break;
            }
        }

        let residual_history = {
            #[cfg(feature = "diagnostics")]
            { scratch.residual_history }
            #[cfg(not(feature = "diagnostics"))]
            { None }
        };

        if !converged {
            let report = ConvergenceReport {
                converged: false,
                iterations,
                final_residual,
                residual_history,
            };
            return Err(IpfError::NotConverged(report));
        }

        Ok(ConvergenceReport {
            converged,
            iterations,
            final_residual,
            residual_history,
        })
    }

    /// Apply a single marginal constraint to the matrix.
    fn apply_constraint<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        constraint: &MarginalConstraint<T>,
        shape: &[usize],
        scratch: &mut ScratchBuffers<T>,
    ) -> Result<(), IpfError<T>> {
        let axis = constraint.axis;
        let margin_len = constraint.targets.len();

        // Compute current margins into pre-allocated buffer (zero-alloc).
        matrix.margin_into(axis, &mut scratch.margin_buf[..margin_len]);

        // Compute scaling factors in bulk, checking for structural zeros.
        let min_margin = self.min_margin;
        for i in 0..margin_len {
            let target = constraint.targets[i];
            let current = scratch.margin_buf[i];

            if current.abs() < min_margin {
                if target.abs() >= min_margin {
                    return Err(IpfError::StructuralZero { axis, index: i });
                }
                // Both effectively zero — factor is irrelevant, set to 1 to avoid 0/0.
                scratch.factor_buf[i] = T::one();
            } else {
                scratch.factor_buf[i] = target / current;
            }
        }

        // Apply factors. Try parallel path first (rayon), then fast slice path,
        // then generic N-D element-wise path.
        #[cfg(feature = "rayon")]
        {
            if let Some(data) = matrix.flat_data_mut() {
                Self::apply_factors_parallel(
                    data,
                    axis,
                    &scratch.factor_buf[..margin_len],
                    shape,
                );
                return Ok(());
            }
            // fall through to sequential paths
        }

        if matrix.supports_fast_axis_scale(axis) {
            for i in 0..margin_len {
                let factor = scratch.factor_buf[i];
                if factor == T::one() {
                    continue; // skip no-ops (structural zeros, already-matched slices)
                }
                matrix.scale_axis_slice(axis, i, factor);
            }
        } else {
            self.apply_factors_generic(
                matrix,
                axis,
                &scratch.factor_buf[..margin_len],
                shape,
                &mut scratch.index_buf,
            );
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
        let margin_shape: Vec<usize> = shape
            .iter()
            .enumerate()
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

    /// Parallel factor application on flat data using rayon.
    /// For each element, computes the margin index from the flat index
    /// (O(ndim) per element) and applies the corresponding factor.
    #[cfg(feature = "rayon")]
    fn apply_factors_parallel(data: &mut [T], axis: usize, factors: &[T], shape: &[usize]) {
        use rayon::prelude::*;

        let ndim = shape.len();
        let margin_shape: Vec<usize> = shape
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != axis)
            .map(|(_, &s)| s)
            .collect();
        let margin_strides = Self::compute_strides(&margin_shape);

        data.par_iter_mut().enumerate().for_each(|(flat, val)| {
            // Decompose flat index into N-D coordinates, then compute margin index.
            let mut remaining = flat;
            let mut margin_idx = 0usize;
            let mut stride_pos = margin_strides.len();
            for d in (0..ndim).rev() {
                let coord = remaining % shape[d];
                remaining /= shape[d];
                if d != axis {
                    stride_pos -= 1;
                    margin_idx += coord * margin_strides[stride_pos];
                }
            }

            let factor = factors[margin_idx];
            if factor != T::one() {
                *val = *val * factor;
            }
        });
    }

    /// Compute row-major strides from shape.
    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }

    /// Compute convergence residual based on the configured criterion.
    fn compute_residual<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
        scratch: &mut ScratchBuffers<T>,
        shape: &[usize],
    ) -> T {
        match self.config.criterion {
            ConvergenceCriterion::MaxAbsDiff => {
                Self::residual_max_abs_diff(matrix, constraints, scratch)
            }
            ConvergenceCriterion::SumSquaredDiff => {
                Self::residual_sum_sq_diff(matrix, constraints, scratch)
            }
            ConvergenceCriterion::MaxRelativeChange => {
                Self::residual_max_rel_change(matrix, scratch, shape)
            }
        }
    }

    fn residual_max_abs_diff<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        constraints: &ValidatedConstraints<T>,
        scratch: &mut ScratchBuffers<T>,
    ) -> T {
        let mut max_diff = T::zero();
        for c in constraints.constraints() {
            let len = c.targets.len();
            matrix.margin_into(c.axis, &mut scratch.margin_buf[..len]);
            for (&target, &cur) in c.targets.iter().zip(&scratch.margin_buf[..len]) {
                let diff = (target - cur).abs();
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
    ) -> T {
        let mut sum_sq = T::zero();
        for c in constraints.constraints() {
            let len = c.targets.len();
            matrix.margin_into(c.axis, &mut scratch.margin_buf[..len]);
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
                if rel > max_change {
                    max_change = rel;
                }
            }
        } else {
            // Slow path: use index_buf from scratch instead of allocating.
            for (flat, &old) in prev[..total].iter().enumerate() {
                Self::unflatten(flat, shape, &mut scratch.index_buf);
                let cur = matrix.get(&scratch.index_buf);

                let denom = old.abs().max(T::epsilon());
                let rel = (cur - old).abs() / denom;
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

    /// Validate that a constraint's target length matches the matrix shape.
    fn validate_constraint_shape(
        constraint: &MarginalConstraint<T>,
        shape: &[usize],
    ) -> Result<(), IpfError<T>> {
        let axis = constraint.axis;
        // The margin along `axis` has one entry per combination of all *other* dims.
        let expected_len: usize = shape
            .iter()
            .enumerate()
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
            Self::unflatten(flat, shape, index_buf);
            *b = matrix.get(index_buf);
        }
    }

    /// Scan for NaN/Inf and return an error if found.
    #[cfg(feature = "diagnostics")]
    fn check_finite<M: IpfMatrix<Scalar = T>>(
        matrix: &M,
        shape: &[usize],
        index_buf: &mut [usize],
    ) -> Result<(), IpfError<T>> {
        // Fast path: scan flat data directly.
        if let Some(data) = matrix.flat_data() {
            for (flat, &val) in data.iter().enumerate() {
                if !val.is_finite() {
                    Self::unflatten(flat, shape, index_buf);
                    return Err(IpfError::Diverged {
                        indices: index_buf.to_vec(),
                    });
                }
            }
            return Ok(());
        }
        // Slow path.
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

    /// Convert a flat (row-major) index into N-D coordinates.
    fn unflatten(mut flat: usize, shape: &[usize], out: &mut [usize]) {
        for d in (0..shape.len()).rev() {
            out[d] = flat % shape[d];
            flat /= shape[d];
        }
    }
}

/// Fit a 2D matrix to row and column marginal targets.
///
/// Row targets correspond to axis 1 (row sums), column targets to axis 0
/// (column sums). The matrix is modified in-place.
pub fn ipf_2d<T: Float + Send + Sync>(
    matrix: &mut DenseMatrix<T>,
    row_targets: &[T],
    col_targets: &[T],
) -> Result<ConvergenceReport<T>, IpfError<T>> {
    let constraints = ConstraintSet::new()
        .add(1, row_targets.to_vec())?
        .add(0, col_targets.to_vec())?
        .build()?;
    IpfSolver::new().fit(matrix, &constraints)
}

/// Same, but accepts a flat slice + dimensions and returns the fitted flat Vec.
pub fn ipf_2d_flat<T: Float + Send + Sync>(
    data: &[T],
    nrows: usize,
    ncols: usize,
    row_targets: &[T],
    col_targets: &[T],
) -> Result<(Vec<T>, ConvergenceReport<T>), IpfError<T>> {
    let mut matrix = DenseMatrix::from_shape_vec(vec![nrows, ncols], data.to_vec())
        .map_err(|_| IpfError::ShapeMismatch {
            axis: 0,
            expected: nrows * ncols,
            got: data.len(),
        })?;
    let report = ipf_2d(&mut matrix, row_targets, col_targets)?;
    let fitted = matrix.flat_data().unwrap().to_vec();
    Ok((fitted, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convergence::ConvergenceCriterion;

    #[test]
    fn test_new_creates_default_solver() {
        let solver = IpfSolver::<f64>::new();
        // Should create a solver with default config
        // We'll verify via the fit method behavior later, but for now
        // just ensure it constructs without panic
        drop(solver);
    }

    #[test]
    fn test_with_config_uses_custom_config() {
        let config = ConvergenceConfig {
            max_iterations: 500,
            tolerance: 1e-8,
            criterion: ConvergenceCriterion::SumSquaredDiff,
        };
        let solver = IpfSolver::<f64>::with_config(config);
        // Should create a solver with the custom config
        drop(solver);
    }

    #[test]
    fn test_diagnostics_builder() {
        let solver = IpfSolver::<f64>::new().diagnostics(true);
        // Should enable diagnostics
        drop(solver);

        let solver = IpfSolver::<f64>::new().diagnostics(false);
        // Should disable diagnostics
        drop(solver);
    }

    #[test]
    fn test_builder_chain() {
        let config = ConvergenceConfig {
            max_iterations: 100,
            tolerance: 1e-6,
            criterion: ConvergenceCriterion::MaxRelativeChange,
        };
        let solver = IpfSolver::<f64>::with_config(config).diagnostics(true);
        // Should be able to chain builder methods
        drop(solver);
    }

    #[test]
    fn test_default_config_values() {
        let default_config = ConvergenceConfig::<f64>::default();
        assert_eq!(default_config.max_iterations, 1000);
        assert!((default_config.tolerance - 1e-10).abs() < 1e-15);
        matches!(default_config.criterion, ConvergenceCriterion::MaxAbsDiff);
    }

    #[test]
    fn test_config_with_different_types() {
        // Test that it works with f32
        let solver_f32 = IpfSolver::<f32>::new();
        drop(solver_f32);

        // Test that it works with f64
        let solver_f64 = IpfSolver::<f64>::new();
        drop(solver_f64);
    }

    #[test]
    fn test_fit_simple_2d() {
        use crate::marginals::ConstraintSet;
        use crate::types::DenseMatrix;

        // Create a simple 2x2 matrix with uniform values
        // [[1, 1],
        //  [1, 1]]
        let mut matrix = DenseMatrix::from_shape_vec(
            vec![2, 2],
            vec![1.0, 1.0, 1.0, 1.0],
        ).expect("Failed to create matrix");

        // Let me verify what margin(0) and margin(1) return
        println!("Initial matrix margins:");
        println!("margin(0): {:?}", matrix.margin(0)); // Should be column sums
        println!("margin(1): {:?}", matrix.margin(1)); // Should be row sums

        // Set row targets: [10, 20] (total = 30)
        // Set col targets: [12, 18] (total = 30)
        // Note: axis 0 -> column sums, axis 1 -> row sums
        let constraints = ConstraintSet::new()
            .add(0, vec![10.0, 20.0]).expect("Failed to add constraint for axis 0 (column sums)")
            .add(1, vec![12.0, 18.0]).expect("Failed to add constraint for axis 1 (row sums)")
            .build().expect("Failed to build constraints");

        let solver = IpfSolver::new();
        let report = solver.fit(&mut matrix, &constraints).expect("Failed to fit");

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
        let mut matrix = DenseMatrix::from_shape_vec(
            vec![2, 2],
            vec![0.0, 1.0, 1.0, 1.0],
        ).expect("Failed to create matrix");

        // Set row targets where the first row has nonzero target
        // but the first column sum is 0 + 1 = 1
        // This should work fine
        let constraints = ConstraintSet::new()
            .add(0, vec![5.0, 10.0]).expect("Failed to add row constraint")
            .add(1, vec![5.0, 10.0]).expect("Failed to add col constraint")
            .build().expect("Failed to build constraints");

        let solver = IpfSolver::new();
        let result = solver.fit(&mut matrix, &constraints);

        // This should succeed - structural zeros are OK if targets align
        assert!(result.is_ok());
    }

    #[test]
    fn test_fit_infeasible_structural_zero() {
        use crate::marginals::ConstraintSet;
        use crate::types::DenseMatrix;
        use crate::error::IpfError;

        // Create a matrix with an entire zero row
        // [[0, 0],
        //  [1, 1]]
        let mut matrix = DenseMatrix::from_shape_vec(
            vec![2, 2],
            vec![0.0, 0.0, 1.0, 1.0],
        ).expect("Failed to create matrix");

        // Set row targets where the zero row has nonzero target
        let constraints = ConstraintSet::new()
            .add(0, vec![5.0, 10.0]).expect("Failed to add row constraint")
            .add(1, vec![7.5, 7.5]).expect("Failed to add col constraint")
            .build().expect("Failed to build constraints");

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
}

#[cfg(test)]
mod proptests {
    use super::*;
    use crate::marginals::ConstraintSet;
    use crate::types::DenseMatrix;
    use proptest::prelude::*;

    // Generate a positive f64 in a reasonable range for IPF
    fn positive_value() -> impl Strategy<Value = f64> {
        (0.1f64..100.0f64)
    }

    // Generate consistent row and column targets for a given matrix size
    fn consistent_targets(nrows: usize, ncols: usize) -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
        // Generate row targets
        proptest::collection::vec(positive_value(), nrows)
            .prop_flat_map(move |row_targets| {
                let grand_total: f64 = row_targets.iter().sum();
                // Generate column targets that sum to the same grand total
                // by generating n-1 values and computing the last one
                proptest::collection::vec(positive_value(), ncols - 1)
                    .prop_map(move |mut col_targets| {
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
                    })
            })
    }

    proptest! {
        #[test]
        fn prop_ipf_converges_and_matches_targets(
            nrows in 2usize..10,
            ncols in 2usize..10,
            (row_targets, col_targets) in (2usize..10, 2usize..10)
                .prop_flat_map(|(nr, nc)| consistent_targets(nr, nc).prop_map(move |t| (nr, nc, t)))
                .prop_filter("size matches", |(nr, nc, (rt, ct))| rt.len() == *nr && ct.len() == *nc)
                .prop_map(|(nr, nc, t)| t)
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
                .add(1, row_targets.clone()).expect("Failed to add row constraint")
                .add(0, col_targets.clone()).expect("Failed to add col constraint")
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
                .add(1, row_targets.clone()).expect("Failed to add row constraint")
                .add(0, col_targets.clone()).expect("Failed to add col constraint")
                .build().expect("Failed to build constraints");

            let solver = IpfSolver::new();
            solver.fit(&mut matrix, &constraints).expect("IPF failed");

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
                .add(1, row_targets.clone()).expect("Failed to add row constraint")
                .add(0, col_targets.clone()).expect("Failed to add col constraint")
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
