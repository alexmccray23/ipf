use ndarray::{ArrayD, Axis, IxDyn};
use num_traits::Float;

use crate::types::IpfMatrix;

impl<T: Float + Send + Sync> IpfMatrix for ArrayD<T> {
    type Scalar = T;

    fn shape(&self) -> &[usize] {
        self.shape()
    }

    fn ndim(&self) -> usize {
        self.ndim()
    }

    fn get(&self, indices: &[usize]) -> T {
        self[IxDyn(indices)]
    }

    fn set(&mut self, indices: &[usize], value: T) {
        self[IxDyn(indices)] = value;
    }

    fn margin_into(&self, axis: usize, buf: &mut [T]) {
        let summed = self.sum_axis(Axis(axis));
        // sum_axis returns an ArrayD with one fewer dimension.
        // Its elements correspond 1:1 with the margin buffer in row-major order.
        for (b, &v) in buf.iter_mut().zip(summed.iter()) {
            *b = v;
        }
    }

    fn flat_data(&self) -> Option<&[T]> {
        self.as_slice()
    }

    fn flat_data_mut(&mut self) -> Option<&mut [T]> {
        self.as_slice_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::IpfSolver;
    use crate::marginals::ConstraintSet;

    #[test]
    fn test_get_set() {
        let mut arr = ArrayD::from_shape_vec(
            IxDyn(&[2, 3]),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();
        assert_eq!(IpfMatrix::get(&arr, &[0, 0]), 1.0);
        assert_eq!(IpfMatrix::get(&arr, &[1, 2]), 6.0);

        IpfMatrix::set(&mut arr, &[0, 0], 10.0);
        assert_eq!(IpfMatrix::get(&arr, &[0, 0]), 10.0);
    }

    #[test]
    fn test_shape_and_ndim() {
        let arr = ArrayD::<f64>::zeros(IxDyn(&[3, 4, 5]));
        assert_eq!(IpfMatrix::shape(&arr), &[3, 4, 5]);
        assert_eq!(IpfMatrix::ndim(&arr), 3);
    }

    #[test]
    fn test_flat_data() {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let arr = ArrayD::from_shape_vec(IxDyn(&[2, 2]), data.clone()).unwrap();
        assert_eq!(IpfMatrix::flat_data(&arr), Some(data.as_slice()));
    }

    #[test]
    fn test_margin_2d() {
        // [[1, 2, 3],
        //  [4, 5, 6]]
        let arr = ArrayD::from_shape_vec(
            IxDyn(&[2, 3]),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();

        // axis 0 → column sums: [5, 7, 9]
        let mut buf = vec![0.0; 3];
        arr.margin_into(0, &mut buf);
        assert_eq!(buf, vec![5.0, 7.0, 9.0]);

        // axis 1 → row sums: [6, 15]
        let mut buf = vec![0.0; 2];
        arr.margin_into(1, &mut buf);
        assert_eq!(buf, vec![6.0, 15.0]);
    }

    #[test]
    fn test_margin_3d() {
        // 2x2x2 array: [1,2,3,4,5,6,7,8]
        let arr = ArrayD::from_shape_vec(
            IxDyn(&[2, 2, 2]),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();

        // axis 0: collapse first dim → shape [2,2]
        // [1+5, 2+6, 3+7, 4+8] = [6, 8, 10, 12]
        let mut buf = vec![0.0; 4];
        arr.margin_into(0, &mut buf);
        assert_eq!(buf, vec![6.0, 8.0, 10.0, 12.0]);
    }

    #[test]
    fn test_negative_seed_found_without_flat_data() {
        // A transposed array has no row-major slice, so this takes the
        // element-by-element path; indices must be in the transposed frame.
        let mut arr = ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1.0, 2.0, -3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .reversed_axes();
        assert!(IpfMatrix::flat_data(&arr).is_none());
        let constraints = ConstraintSet::new()
            .add_1d(0, vec![1.0; 3])
            .unwrap()
            .build()
            .unwrap();
        let err = IpfSolver::new().fit(&mut arr, &constraints).unwrap_err();
        assert_eq!(
            err,
            crate::IpfError::NegativeSeed {
                indices: vec![2, 0]
            }
        );
    }

    #[test]
    fn test_ipf_2d_convergence() {
        let mut arr = ArrayD::from_shape_vec(
            IxDyn(&[2, 2]),
            vec![1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();

        // axis 0 → column sums, axis 1 → row sums
        let constraints = ConstraintSet::new()
            .add_complementary(0, vec![10.0, 20.0])
            .unwrap()
            .add_complementary(1, vec![12.0, 18.0])
            .unwrap()
            .build()
            .unwrap();

        let solver = IpfSolver::new();
        let report = solver.fit(&mut arr, &constraints).unwrap();
        assert!(report.converged);

        // Verify column sums
        let mut col_sums = vec![0.0; 2];
        arr.margin_into(0, &mut col_sums);
        assert!((col_sums[0] - 10.0).abs() < 1e-8);
        assert!((col_sums[1] - 20.0).abs() < 1e-8);

        // Verify row sums
        let mut row_sums = vec![0.0; 2];
        arr.margin_into(1, &mut row_sums);
        assert!((row_sums[0] - 12.0).abs() < 1e-8);
        assert!((row_sums[1] - 18.0).abs() < 1e-8);
    }
}
