use num_traits::Float;

use crate::convergence::{ConvergenceConfig, ConvergenceReport};
use crate::error::IpfError;
use crate::marginals::ValidatedConstraints;
use crate::types::{DenseMatrix, IpfMatrix};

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

    /// Run IPF in-place on the given matrix.
    /// This is the primary entry point.
    pub fn fit<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        constraints: &ValidatedConstraints<T>,
    ) -> Result<ConvergenceReport<T>, IpfError> {
        // Pre-allocate scratch buffers (invariant across iterations)
        let shape = matrix.shape().to_vec();
        let strides = Self::compute_strides(&shape);

        // Pre-allocate residual history if diagnostics enabled
        let mut residual_history = if self.diagnostics {
            Some(Vec::new())
        } else {
            None
        };

        let mut iterations = 0;
        let mut converged = false;
        let mut final_residual = T::infinity();

        // Main iteration loop
        for iter in 0..self.config.max_iterations {
            iterations = iter + 1;

            // Apply each constraint
            for constraint in constraints.constraints() {
                self.apply_constraint(matrix, constraint, &shape)?;
            }

            // Check convergence
            let residual = self.compute_residual(matrix, constraints);
            final_residual = residual;

            if let Some(ref mut history) = residual_history {
                history.push(residual);
            }

            if residual <= self.config.tolerance {
                converged = true;
                break;
            }
        }

        // Return error if not converged
        if !converged {
            return Err(IpfError::NotConverged(ConvergenceReport {
                converged: false,
                iterations,
                final_residual: final_residual.to_f64().unwrap(),
                residual_history: residual_history.map(|v| {
                    v.into_iter().map(|x| x.to_f64().unwrap()).collect()
                }),
            }));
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
        constraint: &crate::marginals::MarginalConstraint<T>,
        shape: &[usize],
    ) -> Result<(), IpfError> {
        // PERF: margin() allocates a new Vec on each call. For a 1000-iteration
        // solve with 2 constraints, that's 2000 allocations. Future optimization:
        // add margin_into(&self, axis, buf: &mut [T]) to the trait, or specialize
        // 2D to compute margins inline without the trait call.
        let current_margins = matrix.margin(constraint.axis);

        // For each position in the margin, scale the corresponding slice
        for (i, (&target, &current)) in constraint.targets.iter().zip(&current_margins).enumerate() {
            // Handle structural zeros
            if current == T::zero() {
                if target != T::zero() {
                    return Err(IpfError::StructuralZero {
                        axis: constraint.axis,
                        index: i,
                    });
                }
                // Both zero - skip scaling
                continue;
            }

            // Compute scaling factor
            let factor = target / current;

            // Scale the slice for this margin position
            self.scale_slice_perpendicular(matrix, constraint.axis, i, factor, shape);
        }

        Ok(())
    }

    /// Scale all cells in a slice for the given margin axis.
    ///
    /// margin(axis) sums along that axis, producing one value per position
    /// in the other dimensions. To adjust those values, we fix the non-summed
    /// dimensions and sweep through the summed axis.
    ///
    /// For 2D: margin(0) sums over rows → fix column, sweep rows
    ///         margin(1) sums over columns → fix row, sweep columns
    fn scale_slice_perpendicular<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        axis: usize,
        slice_index: usize,
        factor: T,
        shape: &[usize],
    ) {
        let ndim = shape.len();
        assert_eq!(ndim, 2, "Currently only 2D matrices are supported");

        // Pre-allocate indices vector (one allocation, reused)
        let mut indices = vec![0; ndim];

        // Fix the non-summed axis, iterate over the summed axis
        // For 2D: margin(0) sums over dim 0 → fix dim 1 = slice_index, sweep dim 0
        //         margin(1) sums over dim 1 → fix dim 0 = slice_index, sweep dim 1
        let fixed_axis = 1 - axis;  // the dimension we pin
        indices[fixed_axis] = slice_index;

        // Sweep through the summed axis
        for j in 0..shape[axis] {
            indices[axis] = j;
            let val = matrix.get(&indices);
            matrix.set(&indices, val * factor);
        }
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
    ) -> T {
        use crate::convergence::ConvergenceCriterion;

        match self.config.criterion {
            ConvergenceCriterion::MaxAbsDiff => {
                let mut max_diff = T::zero();
                for constraint in constraints.constraints() {
                    let current_margins = matrix.margin(constraint.axis);
                    for (&target, &current) in constraint.targets.iter().zip(&current_margins) {
                        let diff = (target - current).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                }
                max_diff
            }
            ConvergenceCriterion::SumSquaredDiff => {
                let mut sum_sq = T::zero();
                for constraint in constraints.constraints() {
                    let current_margins = matrix.margin(constraint.axis);
                    for (&target, &current) in constraint.targets.iter().zip(&current_margins) {
                        let diff = target - current;
                        sum_sq = sum_sq + (diff * diff);
                    }
                }
                sum_sq
            }
            ConvergenceCriterion::MaxRelativeChange => {
                // TODO: Proper implementation requires storing previous iteration's
                // cell values to compute per-cell relative change
                todo!("MaxRelativeChange criterion not yet implemented")
            }
        }
    }


    /*
    ```

    **Algorithm (inner loop):**
    ```
    for each iteration:
        for each constraint (axis, targets):
            current_margins = matrix.margin(axis)
            for each slice along axis:
                if current_margin[i] == 0 and target[i] == 0:
                    skip  // structural zero, fine
                else if current_margin[i] == 0 and target[i] != 0:
                    return Err(StructuralZero)
                else:
                    factor = target[i] / current_margin[i]
                    scale all cells in slice `i` along `axis` by `factor`
        check convergence criterion
    */
}

/// Fit a 2D matrix to row and column marginal targets.
pub fn ipf_2d<T: Float>(
    matrix: &mut DenseMatrix<T>,
    row_targets: &[T],
    col_targets: &[T],
) -> Result<ConvergenceReport<T>, IpfError> {
    todo!()
}

/// Same, but accepts a flat slice + dimensions and returns the fitted flat Vec.
pub fn ipf_2d_flat<T: Float>(
    data: &[T],
    nrows: usize,
    ncols: usize,
    row_targets: &[T],
    col_targets: &[T],
) -> Result<ConvergenceReport<T>, IpfError> {
    todo!()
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
    fn test_margin_and_slice_relationship() {
        use crate::types::DenseMatrix;

        // Create matrix [[1, 2], [3, 4]]
        let mut matrix = DenseMatrix::from_shape_vec(
            vec![2, 2],
            vec![1.0, 2.0, 3.0, 4.0],
        ).expect("Failed to create matrix");

        println!("Initial matrix: [[1, 2], [3, 4]]");
        println!("margin(0) (column sums): {:?}", matrix.margin(0)); // [1+3, 2+4] = [4, 6]
        println!("margin(1) (row sums): {:?}", matrix.margin(1)); // [1+2, 3+4] = [3, 7]

        // To adjust margin(1) (row sums), we scale rows
        // To adjust margin(0) (column sums), we scale columns
        let shape = vec![2, 2];
        let solver = IpfSolver::<f64>::new();

        // Scale for margin_axis=1 (row sums), slice 0 (first row) by 2.0
        solver.scale_slice_perpendicular(&mut matrix, 1, 0, 2.0, &shape);

        println!("After scaling perpendicular to axis=1, slice 0 by 2.0:");
        println!("  Element [0,0]: {}", matrix.get(&[0, 0]));  // Should be 1*2 = 2
        println!("  Element [0,1]: {}", matrix.get(&[0, 1]));  // Should be 2*2 = 4
        println!("  Element [1,0]: {}", matrix.get(&[1, 0]));  // Should be 3 (unchanged)
        println!("  Element [1,1]: {}", matrix.get(&[1, 1]));  // Should be 4 (unchanged)
        println!("  margin(0): {:?}", matrix.margin(0)); // [2+3, 4+4] = [5, 8]
        println!("  margin(1): {:?}", matrix.margin(1)); // [2+4, 3+4] = [6, 7]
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
