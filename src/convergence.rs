use num_traits::Float;

#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")
)]
pub struct ConvergenceConfig<T: Float> {
    pub max_iterations: usize, // default: 1000
    pub tolerance: T,
    pub criterion: ConvergenceCriterion,
}

impl<T: Float> Default for ConvergenceConfig<T> {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: T::from(1e-10).unwrap(),
            criterion: ConvergenceCriterion::MaxAbsDiff,
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConvergenceCriterion {
    /// max |`observed_margin` - `target_margin`|
    MaxAbsDiff,
    /// sum of squared differences
    SumSquaredDiff,
    /// max relative change in any cell between iterations
    MaxRelativeChange,
}

#[derive(Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")
)]
pub struct ConvergenceReport<T: Float> {
    pub converged: bool,
    pub iterations: usize,
    pub final_residual: T,
    pub residual_history: Option<Vec<T>>, // if diagnostics enabled
}
