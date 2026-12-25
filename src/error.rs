use std::fmt;

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
/// Errors that can occur during constraint validation or IPF solving.
pub enum IpfError {
    /// Marginal grand totals are inconsistent across axes.
    InconsistentMarginals { axis_a: usize, axis_b: usize, diff: f64 },
    /// A target marginal contains a negative value.
    NegativeTarget { axis: usize, index: usize },
    /// A target marginal contains a non-finite value (NaN or infinity).
    NonFiniteTarget { axis: usize, index: usize },
    /// The seed matrix contains a negative cell. IPF is only defined for
    /// non-negative tables.
    NegativeSeed { indices: Vec<usize> },
    /// A complementary and a 1-D constraint describe the same margin of a 2-D
    /// matrix but give it different targets. `index` is the first position
    /// where they disagree.
    ContradictoryConstraints {
        complementary_axis: usize,
        one_dimensional_axis: usize,
        index: usize,
    },
    /// A constraint's axis is out of bounds for the matrix dimensionality.
    AxisOutOfBounds { axis: usize, ndim: usize },
    /// Two constraints of the same kind target the same axis.
    DuplicateAxis { axis: usize },
    /// Shape mismatch between matrix and constraint.
    ShapeMismatch { axis: usize, expected: usize, got: usize },
    /// A zero row/column in the seed has a nonzero target (structurally infeasible)
    StructuralZero { axis: usize, index: usize },
    /// Numerical divergence detected (NaN or Inf in cells)
    Diverged { indices: Vec<usize> },
    /// Matrices have different shapes (e.g. in `cell_weights`).
    MatrixShapeMismatch { expected: Vec<usize>, got: Vec<usize> },
    /// Data length doesn't match the product of the shape dimensions
    /// (or the shape is too large to index with `usize`).
    DataShapeMismatch { shape: Vec<usize>, data_len: usize },
    /// In `cell_weights`: a cell that is zero in the original matrix is
    /// nonzero in the fitted matrix (violates the IPF invariant that
    /// structural zeros stay zero). `index` is the flat cell index.
    ZeroCellNonzeroFit { index: usize },
}

impl fmt::Display for IpfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InconsistentMarginals {
                axis_a,
                axis_b,
                diff,
            } => write!(
                f,
                "inconsistent marginal grand totals: axes {axis_a} and {axis_b} differ by {diff}"
            ),
            Self::NegativeTarget { axis, index } => {
                write!(f, "negative target at axis {axis}, index {index}")
            }
            Self::NonFiniteTarget { axis, index } => {
                write!(f, "non-finite target at axis {axis}, index {index}")
            }
            Self::NegativeSeed { indices } => {
                write!(f, "negative seed value at cell {indices:?}")
            }
            Self::ContradictoryConstraints {
                complementary_axis,
                one_dimensional_axis,
                index,
            } => write!(
                f,
                "complementary constraint on axis {complementary_axis} and 1-D constraint on axis \
                 {one_dimensional_axis} describe the same margin but disagree at index {index}"
            ),
            Self::AxisOutOfBounds { axis, ndim } => {
                write!(f, "constraint axis {axis} out of bounds for {ndim}-dimensional matrix")
            }
            Self::DuplicateAxis { axis } => {
                write!(f, "multiple constraints of the same kind target axis {axis}")
            }
            Self::ShapeMismatch {
                axis,
                expected,
                got,
            } => write!(
                f,
                "constraint on axis {axis} has {got} targets, expected {expected}"
            ),
            Self::StructuralZero { axis, index } => write!(
                f,
                "structural zero: margin at axis {axis}, index {index} is zero but its target is nonzero"
            ),
            Self::Diverged { indices } => {
                write!(f, "numerical divergence (NaN or Inf) at cell {indices:?}")
            }
            Self::MatrixShapeMismatch { expected, got } => {
                write!(f, "matrix shape mismatch: expected {expected:?}, got {got:?}")
            }
            Self::DataShapeMismatch { shape, data_len } => {
                write!(f, "data length {data_len} does not match shape {shape:?}")
            }
            Self::ZeroCellNonzeroFit { index } => write!(
                f,
                "cell {index} is zero in the original matrix but nonzero in the fitted matrix"
            ),
        }
    }
}

impl std::error::Error for IpfError {}
