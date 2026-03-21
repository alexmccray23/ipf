use num_traits::Float;

use crate::convergence::ConvergenceReport;

#[derive(Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")
)]
/// Errors that can occur during constraint validation or IPF solving.
pub enum IpfError<T: Float = f64> {
    /// Marginal grand totals are inconsistent across axes.
    InconsistentMarginals { axis_a: usize, axis_b: usize, diff: f64 },
    /// A target marginal contains a negative value.
    NegativeTarget { axis: usize, index: usize },
    /// Shape mismatch between matrix and constraint.
    ShapeMismatch { axis: usize, expected: usize, got: usize },
    /// Solver did not converge within `max_iterations`.
    NotConverged(ConvergenceReport<T>),
    /// A zero row/column in the seed has a nonzero target (structurally infeasible)
    StructuralZero { axis: usize, index: usize },
    /// Numerical divergence detected (NaN or Inf in cells)
    Diverged { indices: Vec<usize> },
    /// Matrices have different shapes (e.g. in `cell_weights`).
    MatrixShapeMismatch { expected: Vec<usize>, got: Vec<usize> },
}
