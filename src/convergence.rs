use num_traits::Float;

#[derive(Debug)]
pub struct ConvergenceConfig<T: Float> {
    pub max_iterations: usize, // default: 1000
    pub tolerance: T,
    pub criterion: ConvergenceCriterion,
}

#[derive(Debug)]
pub enum ConvergenceCriterion {
    /// max |observed_margin - target_margin|
    MaxAbsDiff,
    /// sum of squared differences
    SumSquaredDiff,
    /// max relative change in any cell between iterations
    MaxRelativeChange,
}

#[derive(Debug)]
pub struct ConvergenceReport<T: Float> {
    pub converged: bool,
    pub iterations: usize,
    pub final_residual: T,
    pub residual_history: Option<Vec<T>>, // if diagnostics enabled
}
