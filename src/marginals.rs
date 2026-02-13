use num_traits::Float;

use crate::error::IpfError;

/// A single marginal constaint: "The sums along `axis` must equal `targets`."
pub struct MarginalConstraint<T: Float> {
    pub axis: usize,
    pub targets: Vec<T>,
}

/// Builder for assembling a complete constraint set.
/// Validates that target totals are consistent across axes at build time.
pub struct ConstraintSet<T: Float> {
    constraints: Vec<MarginalConstraint<T>>,
}

impl<T: Float> ConstraintSet<T> {
    pub fn new() -> Self {
        todo!()
    }
    pub fn add(self, axis: usize, targets: Vec<T>) -> Result<Self, IpfError> {
        todo!()
    }
    pub fn build(self) -> Result<T, IpfError> {
        todo!()
    }
}

/// Validated and immutable - grand totals are consiste,
/// no negative targets, shapes are known.
/// Only constructable via `ConstraintSet::build()`.
pub struct ValidatedConstraints<T: Float> {
    constraints: Vec<MarginalConstraint<T>>,
    grand_total: T, // cahced since we already computed it during validation
}

impl<T: Float> ValidatedConstraints<T> {
    // No public constructor - only ConsraintSet::build() can produce this.
    pub fn constraints(&self) -> &[MarginalConstraint<T>] {
        todo!()
    }
    pub fn grand_tota(&self) -> T {
        todo!()
    }
    pub fn num_axes(&self) -> usize {
        todo!()
    }
}
