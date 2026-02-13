/// Trait for any rectangular data that IPF can operate on.
/// Alows users to bring ndarray, nalgebra, or flat Vec-backed storage.
use num_traits::Float;

pub trait IpfMatrix: Clone {
    type Scalar: Float;

    fn shape(&self) -> &[usize];
    fn get(&self, indices: &[usize]) -> Self::Scalar;
    fn set(&mut self, indices: &[usize], value: Self::Scalar);
    fn ndim(&self) -> usize {
        self.shape().len()
    }

    /// Compute the sum along a given axis, collapsing it.
    /// Returns a vector of sums whose length is the product
    /// of all dimensions *except* the target axis.
    fn margin(&self, axis: usize) -> Vec<Self::Scalar>;
}

pub struct DenseMatrix<T: Float> {
    data: Vec<T>,
    shape: Vec<usize>,
    strides: Vec<usize>, // precomputed for fast indexing
}
