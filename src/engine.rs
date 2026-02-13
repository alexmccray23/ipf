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
        todo!()
    }
    pub fn with_config(config: ConvergenceConfig<T>) -> Self {
        todo!()
    }
    pub fn diagnostics(self, enabled: bool) -> Self {
        todo!()
    }

    /// Run IPF in-place on the given matrix.
    /// This is the priary entry point.
    pub fn fit<M: IpfMatrix<Scalar = T>>(
        &self,
        matrix: &mut M,
        constraints: &ValidatedConstraints<T>,
    ) -> Result<ConvergenceReport<T>, IpfError> {
        todo!()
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
