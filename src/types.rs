/// Trait for any rectangular data that IPF can operate on.
/// Alows users to bring ndarray, nalgebra, or flat Vec-backed storage.
use num_traits::{Float, Zero};

pub trait IpfMatrix: Clone {
    type Scalar: Float;

    fn shape(&self) -> &[usize];
    fn get(&self, indices: &[usize]) -> Self::Scalar;
    fn set(&mut self, indices: &[usize], value: Self::Scalar);
    fn ndim(&self) -> usize {
        self.shape().len()
    }

    /// Compute the sum along `axis`, writing results into `buf`.
    ///
    /// `buf.len()` must equal the product of all dimensions except `axis`.
    /// This is the zero-allocation version of `margin()`.
    fn margin_into(&self, axis: usize, buf: &mut [Self::Scalar]);

    /// Allocating convenience wrapper (used in convergence checks where
    /// the allocation cost is negligible relative to the iteration cost).
    fn margin(&self, axis: usize) -> Vec<Self::Scalar> {
        let len: usize = self.shape().iter().enumerate()
            .filter(|&(d, _)| d != axis)
            .map(|(_, &s)| s)
            .product();
        let mut buf = vec![Self::Scalar::zero(); len];
        self.margin_into(axis, &mut buf);
        buf
    }

    /// Returns true if `scale_axis_slice` provides a fast contiguous-memory
    /// implementation for this axis. Default: false (use generic path).
    fn supports_fast_axis_scale(&self, _axis: usize) -> bool {
        false
    }

    /// Scale every element in the slice identified by fixing the margin
    /// position `slice_index` along all axes *except* `axis`, then sweeping
    /// through `axis`.
    ///
    /// For a `DenseMatrix` in row-major layout:
    ///   - axis=1 (scale a row): the row is contiguous → memcpy-friendly
    ///   - axis=0 (scale a column): stride access, still fast but not contiguous
    ///
    /// Implementors should override this + `supports_fast_axis_scale` when
    /// they can provide a faster path than element-wise get/set.
    fn scale_axis_slice(&mut self, axis: usize, slice_index: usize, factor: Self::Scalar) {
        // Default implementation: fall back to get/set.
        // This is intentionally left as a no-op panic; implementations that
        // return `true` from `supports_fast_axis_scale` MUST override this.
        let _ = (axis, slice_index, factor);
        unimplemented!(
            "scale_axis_slice must be implemented when supports_fast_axis_scale returns true"
        );
    }
}

pub struct DenseMatrix<T: Float> {
    data: Vec<T>,
    shape: Vec<usize>,
    strides: Vec<usize>, // precomputed for fast indexing
}

impl<T: Float> DenseMatrix<T> {
    /// Create a new DenseMatrix from data and shape.
    /// Data should be in row-major order.
    pub fn from_shape_vec(shape: Vec<usize>, data: Vec<T>) -> Result<Self, String> {
        // Validate that data length matches shape
        let expected_len: usize = shape.iter().product();
        if data.len() != expected_len {
            return Err(format!(
                "Data length {} does not match shape {:?} (expected {})",
                data.len(),
                shape,
                expected_len
            ));
        }

        // Compute strides (row-major)
        let strides = Self::compute_strides(&shape);

        Ok(Self {
            data,
            shape,
            strides,
        })
    }

    /// Create a new DenseMatrix filled with zeros.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        let data = vec![T::zero(); len];
        let strides = Self::compute_strides(&shape);

        Self {
            data,
            shape,
            strides,
        }
    }

    /// Compute row-major strides from shape.
    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }

    /// Compute flat index from multi-dimensional indices.
    fn compute_index(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.len(),
            "Index dimension mismatch"
        );
        indices
            .iter()
            .zip(&self.strides)
            .map(|(&idx, &stride)| idx * stride)
            .sum()
    }
}

impl<T: Float> Clone for DenseMatrix<T> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
        }
    }
}

impl<T: Float> IpfMatrix for DenseMatrix<T> {
    type Scalar = T;

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn get(&self, indices: &[usize]) -> Self::Scalar {
        let idx = self.compute_index(indices);
        self.data[idx]
    }

    fn set(&mut self, indices: &[usize], value: Self::Scalar) {
        let idx = self.compute_index(indices);
        self.data[idx] = value;
    }

    fn margin_into(&self, axis: usize, buf: &mut [Self::Scalar]) {
        assert!(axis < self.ndim(), "Axis out of bounds");

        // Compute the shape of the result (all dimensions except axis)
        let mut result_shape: Vec<usize> = self.shape
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != axis)
            .map(|(_, &dim)| dim)
            .collect();

        // Special case: if result_shape is empty (1D array), result has length 1
        if result_shape.is_empty() {
            result_shape.push(1);
        }

        let result_len: usize = result_shape.iter().product();
        assert_eq!(buf.len(), result_len, "Buffer length mismatch");

        // Initialize buffer to zero
        for val in buf.iter_mut() {
            *val = T::zero();
        }

        // Compute strides for the result shape
        let result_strides = Self::compute_strides(&result_shape);

        // Iterate through all elements in the original matrix
        let total_elements: usize = self.shape.iter().product();
        for flat_idx in 0..total_elements {
            // Convert flat index to multi-dimensional indices
            let mut indices = vec![0; self.ndim()];
            let mut remainder = flat_idx;
            for (i, &stride) in self.strides.iter().enumerate() {
                indices[i] = remainder / stride;
                remainder %= stride;
            }

            // Compute the corresponding index in the result array
            // (skip the axis dimension)
            let result_idx: usize = indices
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != axis)
                .zip(&result_strides)
                .map(|((_, &idx), &stride)| idx * stride)
                .sum();

            // Add this element to the result
            buf[result_idx] = buf[result_idx] + self.data[flat_idx];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_shape_vec_2d() {
        // Create a 2x3 matrix:
        // [[1, 2, 3],
        //  [4, 5, 6]]
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix = DenseMatrix::from_shape_vec(vec![2, 3], data).expect("Failed to create matrix");

        assert_eq!(matrix.shape(), &[2, 3]);
        assert_eq!(matrix.ndim(), 2);
    }

    #[test]
    fn test_from_shape_vec_wrong_size() {
        let data = vec![1.0, 2.0, 3.0];
        let result = DenseMatrix::from_shape_vec(vec![2, 3], data);
        assert!(result.is_err());
    }

    #[test]
    fn test_zeros() {
        let matrix = DenseMatrix::<f64>::zeros(vec![2, 3]);
        assert_eq!(matrix.shape(), &[2, 3]);
        assert_eq!(matrix.ndim(), 2);
    }

    #[test]
    fn test_get_set_2d() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 3], data).expect("Failed to create matrix");

        // Test get
        assert_eq!(matrix.get(&[0, 0]), 1.0);
        assert_eq!(matrix.get(&[0, 1]), 2.0);
        assert_eq!(matrix.get(&[0, 2]), 3.0);
        assert_eq!(matrix.get(&[1, 0]), 4.0);
        assert_eq!(matrix.get(&[1, 1]), 5.0);
        assert_eq!(matrix.get(&[1, 2]), 6.0);

        // Test set
        matrix.set(&[0, 0], 10.0);
        assert_eq!(matrix.get(&[0, 0]), 10.0);

        matrix.set(&[1, 2], 20.0);
        assert_eq!(matrix.get(&[1, 2]), 20.0);
    }

    #[test]
    fn test_get_set_3d() {
        // Create a 2x2x2 matrix
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut matrix = DenseMatrix::from_shape_vec(vec![2, 2, 2], data).expect("Failed to create matrix");

        assert_eq!(matrix.ndim(), 3);

        // Test get
        assert_eq!(matrix.get(&[0, 0, 0]), 1.0);
        assert_eq!(matrix.get(&[0, 0, 1]), 2.0);
        assert_eq!(matrix.get(&[0, 1, 0]), 3.0);
        assert_eq!(matrix.get(&[1, 1, 1]), 8.0);

        // Test set
        matrix.set(&[0, 0, 0], 100.0);
        assert_eq!(matrix.get(&[0, 0, 0]), 100.0);
    }

    #[test]
    fn test_margin_2d_axis0() {
        // Matrix: [[1, 2, 3],
        //          [4, 5, 6]]
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix = DenseMatrix::from_shape_vec(vec![2, 3], data).expect("Failed to create matrix");

        // Sum along axis 0 (collapse rows): [1+4, 2+5, 3+6] = [5, 7, 9]
        let margin = matrix.margin(0);
        assert_eq!(margin, vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_margin_2d_axis1() {
        // Matrix: [[1, 2, 3],
        //          [4, 5, 6]]
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix = DenseMatrix::from_shape_vec(vec![2, 3], data).expect("Failed to create matrix");

        // Sum along axis 1 (collapse columns): [1+2+3, 4+5+6] = [6, 15]
        let margin = matrix.margin(1);
        assert_eq!(margin, vec![6.0, 15.0]);
    }

    #[test]
    fn test_margin_3d_axis0() {
        // 2x2x2 matrix
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let matrix = DenseMatrix::from_shape_vec(vec![2, 2, 2], data).expect("Failed to create matrix");

        // Sum along axis 0 (collapse first dimension)
        // Result shape: [2, 2]
        let margin = matrix.margin(0);
        // [0,0,0]=1 + [1,0,0]=5 = 6
        // [0,0,1]=2 + [1,0,1]=6 = 8
        // [0,1,0]=3 + [1,1,0]=7 = 10
        // [0,1,1]=4 + [1,1,1]=8 = 12
        assert_eq!(margin.len(), 4);
        assert_eq!(margin, vec![6.0, 8.0, 10.0, 12.0]);
    }

    #[test]
    fn test_margin_3d_axis1() {
        // 2x2x2 matrix
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let matrix = DenseMatrix::from_shape_vec(vec![2, 2, 2], data).expect("Failed to create matrix");

        // Sum along axis 1 (collapse middle dimension)
        // Result shape: [2, 2]
        let margin = matrix.margin(1);
        // [0,0,0]=1 + [0,1,0]=3 = 4
        // [0,0,1]=2 + [0,1,1]=4 = 6
        // [1,0,0]=5 + [1,1,0]=7 = 12
        // [1,0,1]=6 + [1,1,1]=8 = 14
        assert_eq!(margin.len(), 4);
        assert_eq!(margin, vec![4.0, 6.0, 12.0, 14.0]);
    }

    #[test]
    fn test_margin_1d() {
        // 1D array: [1, 2, 3, 4, 5]
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let matrix = DenseMatrix::from_shape_vec(vec![5], data).expect("Failed to create matrix");

        // Sum along axis 0 (only axis)
        let margin = matrix.margin(0);
        assert_eq!(margin, vec![15.0]); // Sum of all elements
    }
}
