use num_traits::Float;

use crate::convergence::ConvergenceReport;

pub enum IpfError {
    /// Marginal grand totals are inconsistent across axes.
    InconsistentMarginals { axis_a: usize, axis_b: usize, diff: f64 },
    /// A target marginal contains a negative value.
    NegativeTarget { axis: usize, index: usize },
    /// Shape mismach between matrix and constraint.
    ShapeMismatch { axis: usize, expected: usize, got: usize },
    /// Solver did not converge within max_iterations.
    NotConverged(ConvergenceReport<f64>),
    /// A zero row/column in the seed has a nonzero target (structurally infeasible)
    StructuralZero { axis: usize, index: usize },
}
