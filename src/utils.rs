use num_traits::Float;

use crate::error::IpfError;
use crate::types::{DenseMatrix, IpfMatrix};

/// Compute element-wise weights: `fitted[i] / original[i]`.
///
/// Returns a `DenseMatrix` of the same shape where each cell contains
/// the scaling factor that transforms the original value into the fitted value.
///
/// # Zero handling
///
/// - Both zero → weight 0.0 (structural zero, no records to weight)
/// - Original > 0, fitted 0 → weight 0.0 (scale to nothing)
/// - Original 0, fitted > 0 → [`IpfError::ZeroCellNonzeroFit`] (IPF invariant violation)
///
/// # Errors
///
/// Returns [`IpfError::MatrixShapeMismatch`] if the two matrices have
/// different shapes, or [`IpfError::ZeroCellNonzeroFit`] as described above.
///
/// # Panics
///
/// Never in practice: `DenseMatrix` always exposes its flat backing data.
pub fn cell_weights<T: Float + Send + Sync>(
    original: &DenseMatrix<T>,
    fitted: &DenseMatrix<T>,
) -> Result<DenseMatrix<T>, IpfError> {
    if original.shape() != fitted.shape() {
        return Err(IpfError::MatrixShapeMismatch {
            expected: original.shape().to_vec(),
            got: fitted.shape().to_vec(),
        });
    }

    let orig_data = original.flat_data().unwrap();
    let fit_data = fitted.flat_data().unwrap();
    let zero = T::zero();

    let mut weights = Vec::with_capacity(orig_data.len());
    for (i, (&o, &f)) in orig_data.iter().zip(fit_data.iter()).enumerate() {
        if o == zero {
            if f != zero {
                return Err(IpfError::ZeroCellNonzeroFit { index: i });
            }
            weights.push(zero);
        } else {
            weights.push(f / o);
        }
    }

    // Cannot fail: the weights vector was built to the validated shape.
    DenseMatrix::from_shape_vec(original.shape().to_vec(), weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::ipf_2d;

    #[test]
    fn test_basic_ratios() {
        let original = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let fitted = DenseMatrix::from_shape_vec(vec![2, 2], vec![2.0, 4.0, 6.0, 8.0]).unwrap();
        let w = cell_weights(&original, &fitted).unwrap();
        assert_eq!(w.flat_data().unwrap(), &[2.0, 2.0, 2.0, 2.0]);
    }

    #[test]
    fn test_structural_zeros() {
        // Both zero → weight 0
        let original = DenseMatrix::from_shape_vec(vec![2, 2], vec![0.0, 2.0, 3.0, 4.0]).unwrap();
        let fitted = DenseMatrix::from_shape_vec(vec![2, 2], vec![0.0, 6.0, 9.0, 12.0]).unwrap();
        let w = cell_weights(&original, &fitted).unwrap();
        assert_eq!(w.get(&[0, 0]), 0.0);
    }

    #[test]
    fn test_original_positive_fitted_zero() {
        let original = DenseMatrix::from_shape_vec(vec![1, 2], vec![5.0, 3.0]).unwrap();
        let fitted = DenseMatrix::from_shape_vec(vec![1, 2], vec![0.0, 3.0]).unwrap();
        let w = cell_weights(&original, &fitted).unwrap();
        assert_eq!(w.get(&[0, 0]), 0.0);
        assert_eq!(w.get(&[0, 1]), 1.0);
    }

    #[test]
    fn test_zero_original_nonzero_fitted_error() {
        let original = DenseMatrix::from_shape_vec(vec![1, 2], vec![0.0, 3.0]).unwrap();
        let fitted = DenseMatrix::from_shape_vec(vec![1, 2], vec![1.0, 3.0]).unwrap();
        let result = cell_weights(&original, &fitted);
        assert!(matches!(result, Err(IpfError::ZeroCellNonzeroFit { index: 0 })));
    }

    #[test]
    fn test_shape_mismatch() {
        let a = DenseMatrix::from_shape_vec(vec![2, 2], vec![1.0; 4]).unwrap();
        let b = DenseMatrix::from_shape_vec(vec![2, 3], vec![1.0; 6]).unwrap();
        let result = cell_weights(&a, &b);
        assert!(matches!(result, Err(IpfError::MatrixShapeMismatch { .. })));
    }

    #[test]
    fn test_identity_weights() {
        let m = DenseMatrix::from_shape_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let w = cell_weights(&m, &m).unwrap();
        for &v in w.flat_data().unwrap() {
            assert!((v - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_end_to_end_with_ipf_2d() {
        let original = DenseMatrix::from_shape_vec(
            vec![2, 3],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ).unwrap();
        let mut fitted = original.clone();

        let row_targets = vec![12.0, 30.0]; // axis 1
        let col_targets = vec![10.0, 14.0, 18.0]; // axis 0

        assert!(ipf_2d(&mut fitted, &row_targets, &col_targets).unwrap().converged);

        let w = cell_weights(&original, &fitted).unwrap();

        // Verify: original * weight ≈ fitted
        let orig_data = original.flat_data().unwrap();
        let fit_data = fitted.flat_data().unwrap();
        let w_data = w.flat_data().unwrap();
        for i in 0..orig_data.len() {
            assert!((orig_data[i] * w_data[i] - fit_data[i]).abs() < 1e-10);
        }
    }
}
