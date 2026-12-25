use num_traits::{Float, Zero};

use crate::error::IpfError;
use crate::layout;

/// Trait for any rectangular data that IPF can operate on.
///
/// Implement this for custom matrix types (e.g. `ndarray`, `nalgebra`) to use
/// them with [`IpfSolver::fit`](crate::IpfSolver::fit). A built-in
/// [`DenseMatrix`] implementation is provided for row-major flat `Vec` storage.
///
/// The `Send + Sync` supertrait lets generic callers run independent fits on
/// separate threads; practically every matrix storage type satisfies it.
pub trait IpfMatrix: Send + Sync {
    type Scalar: Float + Send + Sync;

    fn shape(&self) -> &[usize];
    /// Read one cell. Implementations should panic if any index is out of
    /// bounds for its dimension, as the built-in ones do.
    fn get(&self, indices: &[usize]) -> Self::Scalar;
    /// Write one cell, with the same bounds behavior as [`get`](Self::get).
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

    /// Optional: return a reference to the flat (row-major) backing data.
    /// Enables fast paths in the engine for snapshot, finite-check, and
    /// relative-change residual. Default: `None`.
    fn flat_data(&self) -> Option<&[Self::Scalar]> {
        None
    }

    /// Optional: return a mutable reference to the flat backing data.
    fn flat_data_mut(&mut self) -> Option<&mut [Self::Scalar]> {
        None
    }
}

/// Row-major dense matrix backed by a flat `Vec<T>` with precomputed strides.
///
/// Supports arbitrary dimensionality (1-D, 2-D, N-D) and provides optimized
/// fast paths for 2-D margin computation and axis scaling.
// A derived `Eq` bound could never be satisfied by float scalars.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix<T: Float> {
    data: Vec<T>,
    shape: Vec<usize>,
    strides: Vec<usize>, // precomputed for fast indexing
}

/// Serde support that preserves the `DenseMatrix` invariants: only `shape` and
/// `data` cross the wire (strides are derived), and deserialization goes
/// through [`DenseMatrix::from_shape_vec`] so a corrupt or hand-edited payload
/// with a mismatched shape is rejected instead of producing a matrix that
/// panics on access. A derived impl would accept arbitrary field values.
#[cfg(feature = "serde")]
mod dense_matrix_serde {
    use super::DenseMatrix;
    use num_traits::Float;

    #[derive(serde::Serialize)]
    struct Borrowed<'a, T> {
        shape: &'a [usize],
        data: &'a [T],
    }

    #[derive(serde::Deserialize)]
    struct Owned<T> {
        shape: Vec<usize>,
        data: Vec<T>,
    }

    impl<T: Float + serde::Serialize> serde::Serialize for DenseMatrix<T> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            Borrowed {
                shape: &self.shape,
                data: &self.data,
            }
            .serialize(serializer)
        }
    }

    impl<'de, T: Float + serde::Deserialize<'de>> serde::Deserialize<'de> for DenseMatrix<T> {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let Owned { shape, data } = Owned::deserialize(deserializer)?;
            Self::from_shape_vec(shape, data).map_err(serde::de::Error::custom)
        }
    }
}

impl<T: Float> DenseMatrix<T> {
    /// Create a new `DenseMatrix` from data and shape.
    /// Data should be in row-major order.
    ///
    /// # Errors
    ///
    /// Returns [`IpfError::DataShapeMismatch`] if the data length doesn't
    /// match the product of the shape dimensions, or if the product of the
    /// nonzero dimensions overflows `usize`.
    pub fn from_shape_vec(shape: Vec<usize>, data: Vec<T>) -> Result<Self, IpfError> {
        // Validate that data length matches shape (with overflow check).
        if layout::checked_len(&shape) != Some(data.len()) {
            return Err(IpfError::DataShapeMismatch {
                shape,
                data_len: data.len(),
            });
        }

        // Compute strides (row-major)
        let strides = layout::compute_strides(&shape);

        Ok(Self {
            data,
            shape,
            strides,
        })
    }

    /// Create a new `DenseMatrix` filled with zeros.
    ///
    /// # Panics
    ///
    /// Panics if the total number of elements overflows `usize`.
    #[must_use] 
    pub fn zeros(shape: Vec<usize>) -> Self {
        let len = layout::checked_len(&shape).expect("Shape overflows usize");
        let data = vec![T::zero(); len];
        let strides = layout::compute_strides(&shape);

        Self {
            data,
            shape,
            strides,
        }
    }

    /// Create a `DenseMatrix` by calling `f` with N-D coordinates for each cell.
    ///
    /// # Panics
    ///
    /// Panics if the total number of elements overflows `usize`.
    pub fn from_fn(shape: Vec<usize>, mut f: impl FnMut(&[usize]) -> T) -> Self {
        let len = layout::checked_len(&shape).expect("Shape overflows usize");
        let mut coords = vec![0usize; shape.len()];
        let mut data = Vec::with_capacity(len);
        for flat in 0..len {
            layout::unflatten(flat, &shape, &mut coords);
            data.push(f(&coords));
        }
        let strides = layout::compute_strides(&shape);
        Self {
            data,
            shape,
            strides,
        }
    }

    /// Consume the matrix, returning its flat row-major data.
    #[must_use]
    pub fn into_raw_vec(self) -> Vec<T> {
        self.data
    }

    /// Compute flat index from multi-dimensional indices.
    ///
    /// Every index is checked against its own dimension: an oversized column
    /// would otherwise land silently on a cell in a later row.
    fn compute_index(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.len(),
            "Index dimension mismatch"
        );
        assert!(
            indices.iter().zip(&self.shape).all(|(&i, &len)| i < len),
            "Index {indices:?} out of bounds for shape {:?}",
            self.shape
        );
        indices
            .iter()
            .zip(&self.strides)
            .map(|(&idx, &stride)| idx * stride)
            .sum()
    }

    /// Given `axis` and `margin_idx` (flat index into the margin buffer,
    /// i.e. shape-with-axis-removed), return the base flat index in `self.data`
    /// with coordinate 0 along `axis`.
    fn margin_idx_to_base_offset(&self, axis: usize, margin_idx: usize) -> usize {
        let ndim = self.shape.len();

        // 2D fast path: no div/mod decomposition needed.
        if ndim == 2 {
            return if axis == 0 {
                // margin over axis 0 → margin shape is [ncols], margin_idx = column
                margin_idx
            } else {
                // margin over axis 1 → margin shape is [nrows], margin_idx = row
                margin_idx * self.strides[0]
            };
        }

        // 1D: margin is a single scalar, base offset is always 0.
        if ndim == 1 {
            return 0;
        }

        // N-D general: decompose margin_idx from the rightmost dimension
        // inward (row-major order), skipping `axis`. This is equivalent to
        // unflattening with margin strides, but avoids allocating them.
        let mut remaining = margin_idx;
        let mut offset = 0usize;
        for d in (0..ndim).rev() {
            if d == axis {
                continue;
            }
            let coord = remaining % self.shape[d];
            remaining /= self.shape[d];
            offset += coord * self.strides[d];
        }
        offset
    }
}

impl<T: Float + Send + Sync> IpfMatrix for DenseMatrix<T> {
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

    fn supports_fast_axis_scale(&self, _axis: usize) -> bool {
        true
    }

    fn scale_axis_slice(&mut self, axis: usize, slice_index: usize, factor: Self::Scalar) {
        let base = self.margin_idx_to_base_offset(axis, slice_index);
        let stride = self.strides[axis];
        let count = self.shape[axis];
        for k in 0..count {
            self.data[base + k * stride] = self.data[base + k * stride] * factor;
        }
    }

    fn flat_data(&self) -> Option<&[Self::Scalar]> {
        Some(&self.data)
    }

    fn flat_data_mut(&mut self) -> Option<&mut [Self::Scalar]> {
        Some(&mut self.data)
    }

    fn margin_into(&self, axis: usize, buf: &mut [Self::Scalar]) {
        let ndim = self.shape.len();
        assert!(axis < ndim, "Axis out of bounds");

        // Initialize buffer to zero.
        for val in buf.iter_mut() {
            *val = T::zero();
        }

        // Empty data (some dimension is zero-sized) means every margin sum is
        // zero, and the 2D fast path below would call chunks(0).
        if self.data.is_empty() {
            return;
        }

        // 1D special case: sum all elements into buf[0].
        if ndim == 1 {
            assert_eq!(buf.len(), 1, "Buffer length mismatch");
            let mut sum = T::zero();
            for &v in &self.data {
                sum = sum + v;
            }
            buf[0] = sum;
            return;
        }

        // 2D fast path: no div/mod, no allocations.
        if ndim == 2 {
            let nrows = self.shape[0];
            let ncols = self.shape[1];
            if axis == 0 {
                // Column sums: result length = ncols
                assert_eq!(buf.len(), ncols, "Buffer length mismatch");
                for r in 0..nrows {
                    let row_start = r * ncols;
                    for (c, b) in buf[..ncols].iter_mut().enumerate() {
                        *b = *b + self.data[row_start + c];
                    }
                }
            } else {
                // Row sums: result length = nrows
                assert_eq!(buf.len(), nrows, "Buffer length mismatch");
                for (row_buf, chunk) in buf.iter_mut().zip(self.data.chunks(ncols)) {
                    let mut sum = T::zero();
                    for &v in chunk {
                        sum = sum + v;
                    }
                    *row_buf = sum;
                }
            }
            return;
        }

        // N-D general: iterate over margin indices, compute base offset via
        // margin_idx_to_base_offset, sum along axis stride. No per-element
        // allocations.
        let margin_len = buf.len();
        let axis_len = self.shape[axis];
        let axis_stride = self.strides[axis];

        for (mi, b) in buf[..margin_len].iter_mut().enumerate() {
            let base = self.margin_idx_to_base_offset(axis, mi);
            let mut sum = T::zero();
            for k in 0..axis_len {
                sum = sum + self.data[base + k * axis_stride];
            }
            *b = sum;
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
    #[should_panic(expected = "out of bounds for shape [2, 3]")]
    fn test_get_out_of_bounds_column() {
        // Flat index 5 exists, but column 5 doesn't.
        let _ = DenseMatrix::<f64>::zeros(vec![2, 3]).get(&[0, 5]);
    }

    #[test]
    #[should_panic(expected = "out of bounds for shape [2, 3]")]
    fn test_set_out_of_bounds_column() {
        DenseMatrix::<f64>::zeros(vec![2, 3]).set(&[0, 3], 1.0);
    }

    #[test]
    fn test_oversized_shape_with_zero_dimension_rejected() {
        // No cells, but the strides or margin lengths would overflow.
        for shape in [vec![0, usize::MAX, 2], vec![usize::MAX, 0, 2]] {
            assert!(matches!(
                DenseMatrix::<f64>::from_shape_vec(shape, vec![]),
                Err(IpfError::DataShapeMismatch { data_len: 0, .. })
            ));
        }
        assert!(DenseMatrix::<f64>::from_shape_vec(vec![usize::MAX, 0], vec![]).is_ok());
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

    #[test]
    fn test_from_fn_2d() {
        // f(i,j) = 10*i + j → [[0,1,2],[10,11,12]]
        let m = DenseMatrix::<f64>::from_fn(vec![2, 3], |idx| {
            (10 * idx[0] + idx[1]) as f64
        });
        assert_eq!(m.shape(), &[2, 3]);
        assert_eq!(m.get(&[0, 0]), 0.0);
        assert_eq!(m.get(&[0, 2]), 2.0);
        assert_eq!(m.get(&[1, 0]), 10.0);
        assert_eq!(m.get(&[1, 2]), 12.0);
    }

    #[test]
    fn test_from_fn_3d() {
        let m = DenseMatrix::<f64>::from_fn(vec![2, 3, 4], |idx| {
            (100 * idx[0] + 10 * idx[1] + idx[2]) as f64
        });
        assert_eq!(m.shape(), &[2, 3, 4]);
        assert_eq!(m.get(&[0, 0, 0]), 0.0);
        assert_eq!(m.get(&[1, 2, 3]), 123.0);
    }

    #[test]
    fn test_from_fn_1d() {
        let m = DenseMatrix::<f64>::from_fn(vec![5], |idx| idx[0] as f64);
        assert_eq!(m.shape(), &[5]);
        assert_eq!(m.get(&[3]), 3.0);
    }

    #[test]
    fn test_from_fn_matches_from_shape_vec() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let a = DenseMatrix::from_shape_vec(vec![2, 3], data.clone()).unwrap();
        let b = DenseMatrix::<f64>::from_fn(vec![2, 3], |idx| {
            data[idx[0] * 3 + idx[1]]
        });
        assert_eq!(a.flat_data().unwrap(), b.flat_data().unwrap());
    }
}
