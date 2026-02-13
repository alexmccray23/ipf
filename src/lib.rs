mod convergence;
mod engine;
mod error;
mod marginals;
mod types;

/*

// Top-level convenience
pub fn ipf_2d(...) -> Result<ConvergenceReport, IpfError>;
pub fn ipf_2d_flat(...) -> Result<(Vec, ConvergenceReport), IpfError>;

// Full API
pub struct IpfSolver<T>;
pub struct ConvergenceConfig<T>;
pub struct ConvergenceReport<T>;
pub struct ConstraintSet<T>;
pub struct ValidatedConstraints<T>;
pub struct DenseMatrix<T>;
pub trait IpfMatrix;
pub enum IpfError;
pub enum ConvergenceCriterion;

*/
