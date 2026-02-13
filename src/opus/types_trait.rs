// types.rs — Updated trait with the new methods the engine depends on.
//
// Only the trait and new method signatures are shown here; DenseMatrix impls
// would follow the same pattern as before.

use num_traits::Float;

/// Trait for any rectangular data that IPF can operate on.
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
    fn margin_into(&self, axis: usize, buf: &mut [T])
    where
        T = Self::Scalar;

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
