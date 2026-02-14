mod convergence;
pub mod engine;
pub mod error;
mod marginals;
mod types;
mod utils;

pub use convergence::{ConvergenceConfig, ConvergenceCriterion, ConvergenceReport};
pub use engine::{ipf_2d, ipf_2d_flat, IpfSolver};
pub use error::IpfError;
pub use marginals::{ConstraintSet, MarginalConstraint, ValidatedConstraints};
pub use types::{DenseMatrix, IpfMatrix};
pub use utils::cell_weights;

#[cfg(test)]
mod root_import_tests {
    use super::*;

    /// Compile-test: all public types are importable from the crate root.
    #[test]
    fn test_root_imports_compile() {
        let _config = ConvergenceConfig::<f64>::default();
        let _matrix = DenseMatrix::<f64>::zeros(vec![2, 2]);
        let _constraints = ConstraintSet::<f64>::new();

        // Just verify these types exist at the root; no need to construct all of them.
        fn _assert_types_exist() {
            fn _ipf_solver(_: IpfSolver<f64>) {}
            fn _ipf_matrix<M: IpfMatrix<Scalar = f64>>(_: &M) {}
            fn _ipf_error(_: IpfError<f64>) {}
            fn _convergence_report(_: ConvergenceReport<f64>) {}
            fn _convergence_criterion(_: ConvergenceCriterion) {}
            fn _marginal_constraint(_: MarginalConstraint<f64>) {}
            fn _validated_constraints(_: ValidatedConstraints<f64>) {}
        }
    }
}
