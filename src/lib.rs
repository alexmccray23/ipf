#![doc = include_str!("../README.md")]

mod convergence;
mod engine;
mod error;
mod layout;
mod marginals;
mod types;
mod utils;
#[cfg(feature = "ndarray")]
mod ndarray_impl;

pub use convergence::{ConvergenceConfig, ConvergenceCriterion, ConvergenceReport};
pub use engine::{ipf_2d, ipf_2d_flat, IpfSolver};
pub use error::IpfError;
pub use marginals::{ConstraintKind, ConstraintSet, MarginalConstraint, ValidatedConstraints};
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
            fn _ipf_error(_: IpfError) {}
            fn _convergence_report(_: ConvergenceReport<f64>) {}
            fn _convergence_criterion(_: ConvergenceCriterion) {}
            fn _marginal_constraint(_: MarginalConstraint<f64>) {}
            fn _validated_constraints(_: ValidatedConstraints<f64>) {}
        }
    }

    /// `unwrap_err` needs `Debug` on the success types.
    #[test]
    fn test_builders_support_unwrap_err() {
        let err = ConstraintSet::new().add_1d(0, vec![-1.0]).unwrap_err();
        assert_eq!(err, IpfError::NegativeTarget { axis: 0, index: 0 });
        let err = ConstraintSet::new()
            .add_1d(0, vec![1.0])
            .unwrap()
            .add_1d(1, vec![2.0])
            .unwrap()
            .build()
            .unwrap_err();
        assert!(matches!(err, IpfError::InconsistentMarginals { .. }));
    }

    /// `IpfError` works with `?` into boxed errors and formats readably.
    #[test]
    fn test_ipf_error_is_std_error() {
        fn fails() -> Result<(), Box<dyn std::error::Error>> {
            Err(IpfError::AxisOutOfBounds { axis: 5, ndim: 2 })?
        }
        let err = fails().unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("axis 5"), "unexpected message: {msg}");
        assert!(msg.contains("2-dimensional"), "unexpected message: {msg}");
    }
}

#[cfg(all(test, feature = "serde"))]
mod serde_tests {
    use super::*;

    #[test]
    fn test_dense_matrix_round_trip() {
        let m = DenseMatrix::from_shape_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let json = serde_json::to_string(&m).unwrap();
        let m2: DenseMatrix<f64> = serde_json::from_str(&json).unwrap();
        assert_eq!(m.flat_data().unwrap(), m2.flat_data().unwrap());
        assert_eq!(m.shape(), m2.shape());
    }

    #[test]
    fn test_dense_matrix_rejects_shape_data_mismatch() {
        // 4 data cells but shape says 2x3: must be rejected, not produce a
        // matrix that panics on access.
        let json = r#"{"shape":[2,3],"data":[1.0,2.0,3.0,4.0]}"#;
        let result: Result<DenseMatrix<f64>, _> = serde_json::from_str(json);
        assert!(result.is_err());
    }

    #[test]
    fn test_dense_matrix_ignores_legacy_strides_field() {
        // Payloads from versions that serialized strides still deserialize;
        // corrupt stride values are irrelevant because strides are recomputed.
        let json = r#"{"data":[1.0,2.0,3.0,4.0],"shape":[2,2],"strides":[100,1]}"#;
        let m: DenseMatrix<f64> = serde_json::from_str(json).unwrap();
        assert_eq!(m.get(&[1, 1]), 4.0);
    }

    #[test]
    fn test_convergence_config_round_trip() {
        let config = ConvergenceConfig::<f64> {
            max_iterations: 500,
            tolerance: 1e-8,
            criterion: ConvergenceCriterion::SumSquaredDiff,
        };
        let json = serde_json::to_string(&config).unwrap();
        let config2: ConvergenceConfig<f64> = serde_json::from_str(&json).unwrap();
        assert_eq!(config2.max_iterations, 500);
        assert!((config2.tolerance - 1e-8).abs() < 1e-15);
    }

    #[test]
    fn test_convergence_report_round_trip() {
        let report = ConvergenceReport::<f64> {
            converged: true,
            iterations: 42,
            final_residual: 1e-12,
            residual_history: Some(vec![1.0, 0.5, 0.1]),
        };
        let json = serde_json::to_string(&report).unwrap();
        let report2: ConvergenceReport<f64> = serde_json::from_str(&json).unwrap();
        assert!(report2.converged);
        assert_eq!(report2.iterations, 42);
        assert_eq!(report2.residual_history.unwrap().len(), 3);
    }

    #[test]
    fn test_nan_residual_round_trip() {
        let report = ConvergenceReport::<f64> {
            converged: false,
            iterations: 2,
            final_residual: f64::NAN,
            residual_history: Some(vec![0.5, f64::NAN]),
        };
        let json = serde_json::to_string(&report).unwrap();
        let back: ConvergenceReport<f64> = serde_json::from_str(&json).unwrap();
        assert!(!back.converged);
        assert!(back.final_residual.is_nan());
        let history = back.residual_history.unwrap();
        assert_eq!(history[0], 0.5);
        assert!(history[1].is_nan());
    }

    #[test]
    fn test_report_json_stays_compatible() {
        // Written by 0.2, and with the optional history left out.
        for json in [
            r#"{"converged":true,"iterations":3,"final_residual":0.25,"residual_history":null}"#,
            r#"{"converged":true,"iterations":3,"final_residual":0.25}"#,
        ] {
            let report: ConvergenceReport<f64> = serde_json::from_str(json).unwrap();
            assert_eq!(report.final_residual, 0.25);
            assert!(report.residual_history.is_none());
        }
        // A missing residual is still an error, not a NaN.
        let json = r#"{"converged":true,"iterations":3}"#;
        assert!(serde_json::from_str::<ConvergenceReport<f64>>(json).is_err());
    }

    #[test]
    fn test_ipf_error_round_trip() {
        let err: IpfError = IpfError::StructuralZero { axis: 0, index: 3 };
        let json = serde_json::to_string(&err).unwrap();
        let err2: IpfError = serde_json::from_str(&json).unwrap();
        assert!(matches!(err2, IpfError::StructuralZero { axis: 0, index: 3 }));
    }

    #[test]
    fn test_validated_constraints_serialize_only() {
        let vc = ConstraintSet::new()
            .add_complementary(0, vec![10.0, 20.0]).unwrap()
            .add_complementary(1, vec![15.0, 15.0]).unwrap()
            .build().unwrap();
        let json = serde_json::to_string(&vc).unwrap();
        // Should serialize successfully
        assert!(json.contains("grand_total"));
        assert!(!json.contains("tolerance"));
        // ValidatedConstraints intentionally does not implement Deserialize
    }
}
