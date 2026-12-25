//! Shared row-major layout helpers used by both the engine and matrix types.

/// Number of cells in `shape`, or `None` if the shape is too large to index.
///
/// Zero-length dimensions are left out of the overflow check, so every stride
/// and margin length of an accepted shape is also known to fit in `usize`.
pub fn checked_len(shape: &[usize]) -> Option<usize> {
    let nonzero = shape
        .iter()
        .filter(|&&s| s != 0)
        .try_fold(1usize, |acc, &s| acc.checked_mul(s))?;
    Some(if shape.contains(&0) { 0 } else { nonzero })
}

/// Compute row-major strides from shape.
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Convert a flat (row-major) index into N-D coordinates.
pub fn unflatten(mut flat: usize, shape: &[usize], out: &mut [usize]) {
    for d in (0..shape.len()).rev() {
        out[d] = flat % shape[d];
        flat /= shape[d];
    }
}
