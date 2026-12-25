use num_traits::Float;

use crate::convergence::default_tolerance;
use crate::error::IpfError;

/// How a constraint's targets relate to the matrix dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConstraintKind {
    /// Complementary marginal: one target per cell in the sub-array formed by
    /// removing `axis` from the shape.
    /// `targets.len()` == product of all dimensions except `axis`.
    Complementary,
    /// 1-D marginal: one target per level of `axis`, summing over all other
    /// dimensions. This is the classical survey-raking (Deming–Stephan) form.
    /// `targets.len()` == `shape[axis]`.
    OneDimensional,
}

/// A single marginal constraint: "The sums along `axis` must equal `targets`."
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(
        serialize = "T: serde::Serialize",
        deserialize = "T: serde::de::DeserializeOwned"
    ))
)]
pub struct MarginalConstraint<T: Float> {
    pub axis: usize,
    pub targets: Vec<T>,
    pub kind: ConstraintKind,
}

/// Builder for assembling a complete constraint set.
/// Validates that target totals are consistent across axes at build time.
#[derive(Debug, Clone)]
pub struct ConstraintSet<T: Float> {
    constraints: Vec<MarginalConstraint<T>>,
}

impl<T: Float> Default for ConstraintSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Validate that every target is finite and non-negative.
fn validate_targets<T: Float>(axis: usize, targets: &[T]) -> Result<(), IpfError> {
    for (index, &target) in targets.iter().enumerate() {
        if !target.is_finite() {
            return Err(IpfError::NonFiniteTarget { axis, index });
        }
        if target < T::zero() {
            return Err(IpfError::NegativeTarget { axis, index });
        }
    }
    Ok(())
}

impl<T: Float> ConstraintSet<T> {
    /// Create an empty constraint set with no marginal constraints.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            constraints: Vec::new(),
        }
    }
    /// Add a complementary marginal constraint along `axis`.
    ///
    /// `targets` has one entry per cell in the sub-array formed by *removing*
    /// `axis` from the shape (e.g. for a 3x4 matrix, `add_complementary(0, ...)`
    /// expects 4 column-sum targets, `add_complementary(1, ...)` expects 3
    /// row-sum targets).
    ///
    /// Note the deliberate contrast with [`add_1d`](Self::add_1d): there,
    /// `axis` names the dimension the targets belong to; here, it names the
    /// dimension being summed away. In 2-D, `add_complementary(0, t)` and
    /// `add_1d(1, t)` describe the same constraint.
    ///
    /// # Errors
    ///
    /// Returns [`IpfError::NonFiniteTarget`] if a target is NaN or infinite,
    /// or [`IpfError::NegativeTarget`] if a target is negative.
    pub fn add_complementary(mut self, axis: usize, targets: Vec<T>) -> Result<Self, IpfError> {
        validate_targets(axis, &targets)?;
        self.constraints.push(MarginalConstraint {
            axis,
            targets,
            kind: ConstraintKind::Complementary,
        });
        Ok(self)
    }

    /// Deprecated alias for [`add_complementary`](Self::add_complementary).
    ///
    /// # Errors
    ///
    /// See [`add_complementary`](Self::add_complementary).
    #[deprecated(
        since = "0.2.0",
        note = "renamed to `add_complementary`; for one-target-per-level raking constraints use `add_1d`"
    )]
    pub fn add(self, axis: usize, targets: Vec<T>) -> Result<Self, IpfError> {
        self.add_complementary(axis, targets)
    }

    /// Add a 1-D marginal constraint: "The sum over all other dimensions for
    /// each level of `axis` must equal `targets`."
    ///
    /// Unlike [`add_complementary`](Self::add_complementary), the target
    /// vector has one entry per level of `axis` (i.e.
    /// `targets.len() == shape[axis]`), not one entry per cell in the
    /// complementary sub-array. This is the classical survey-raking form.
    ///
    /// # Errors
    ///
    /// Returns [`IpfError::NonFiniteTarget`] if a target is NaN or infinite,
    /// or [`IpfError::NegativeTarget`] if a target is negative.
    pub fn add_1d(mut self, axis: usize, targets: Vec<T>) -> Result<Self, IpfError> {
        validate_targets(axis, &targets)?;
        self.constraints.push(MarginalConstraint {
            axis,
            targets,
            kind: ConstraintKind::OneDimensional,
        });
        Ok(self)
    }
    /// Build `ValidatedConstraints` with the default tolerance: 1e-10
    /// relative to the grand total, or 32 epsilons for types too coarse for
    /// that (about 4e-6 for `f32`).
    ///
    /// # Errors
    ///
    /// See [`build_with_tolerance`](Self::build_with_tolerance).
    ///
    /// # Panics
    ///
    /// Panics if `T` cannot represent the default tolerance `1e-10`
    /// (never the case for `f32`/`f64`).
    pub fn build(self) -> Result<ValidatedConstraints<T>, IpfError> {
        self.build_with_tolerance(default_tolerance())
    }

    /// Build `ValidatedConstraints` with a custom tolerance for grand total validation.
    ///
    /// `tolerance` is interpreted **relative** to the first constraint's grand
    /// total `G` (clamped to at least 1), matching
    /// [`ConvergenceConfig::tolerance`](crate::ConvergenceConfig::tolerance):
    /// totals are consistent when `|G - total_i| <= tolerance * max(G, 1)`.
    ///
    /// Accepting a mismatch does not reconcile it: the solver cannot drive the
    /// margin residual to zero when totals disagree, so a tolerance looser than
    /// the convergence tolerance may yield fits that never converge. Rescale
    /// the targets to a common total first if they are known to be rounded.
    ///
    /// # Errors
    ///
    /// Returns [`IpfError::DuplicateAxis`] if two constraints of the same
    /// kind target the same axis, or [`IpfError::InconsistentMarginals`] if
    /// the constraints' grand totals differ by more than the scaled tolerance.
    ///
    /// # Panics
    ///
    /// Panics if a grand-total difference in `T` cannot be converted to
    /// `f64` for error reporting (never the case for `f32`/`f64`).
    pub fn build_with_tolerance(self, tolerance: T) -> Result<ValidatedConstraints<T>, IpfError> {
        // Handle empty constraint set
        if self.constraints.is_empty() {
            return Ok(ValidatedConstraints {
                constraints: Vec::new(),
                grand_total: T::zero(),
                tolerance,
            });
        }

        // Reject two constraints of the same kind on the same axis: the second
        // would silently undo the first each iteration and the fit could never
        // converge. (A Complementary and a OneDimensional constraint on the
        // same axis constrain different sums and may coexist.)
        for (i, c) in self.constraints.iter().enumerate() {
            if self.constraints[..i]
                .iter()
                .any(|prev| prev.axis == c.axis && prev.kind == c.kind)
            {
                return Err(IpfError::DuplicateAxis { axis: c.axis });
            }
        }

        // Compute grand total from first constraint
        let first_total: T = self.constraints[0]
            .targets
            .iter()
            .fold(T::zero(), |acc, &x| acc + x);

        // Relative to the grand total: summing population-scale targets leaves
        // rounding error far above any fixed absolute tolerance.
        let threshold = tolerance * first_total.max(T::one());

        // Validate that all constraints have the same grand total
        for constraint in self.constraints.iter().skip(1) {
            let total: T = constraint.targets.iter().fold(T::zero(), |acc, &x| acc + x);
            let diff = (total - first_total).abs();

            // Check if difference is significant
            if diff > threshold {
                return Err(IpfError::InconsistentMarginals {
                    axis_a: self.constraints[0].axis,
                    axis_b: constraint.axis,
                    diff: diff.to_f64().unwrap(),
                });
            }
        }

        // All constraints are consistent
        Ok(ValidatedConstraints {
            constraints: self.constraints,
            grand_total: first_total,
            tolerance,
        })
    }
}

/// Validated and immutable - grand totals are consistent,
/// no negative targets, shapes are known.
/// Only constructable via `ConstraintSet::build()`.
#[derive(Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize),
    serde(bound = "T: serde::Serialize")
)]
pub struct ValidatedConstraints<T: Float> {
    constraints: Vec<MarginalConstraint<T>>,
    grand_total: T, // cached since we already computed it during validation
    /// Relative tolerance the grand totals were checked with.
    #[cfg_attr(feature = "serde", serde(skip))]
    tolerance: T,
}

impl<T: Float> ValidatedConstraints<T> {
    /// Returns the validated marginal constraints.
    pub fn constraints(&self) -> &[MarginalConstraint<T>] {
        &self.constraints
    }
    /// Returns the grand total (sum of all targets), consistent across axes.
    pub const fn grand_total(&self) -> T {
        self.grand_total
    }
    /// Reject a complementary and a 1-D constraint that describe the same
    /// margin of a 2-D matrix with different targets: neither could undo the
    /// other's work, so the fit would never converge.
    ///
    /// Runs at fit time because the constraints alone don't reveal how many
    /// dimensions the matrix has. Uses the tolerance the set was built with,
    /// so accepted rounding slack is accepted here too. Shapes must already be
    /// validated.
    pub(crate) fn check_contradictions(&self, ndim: usize) -> Result<(), IpfError> {
        if ndim != 2 {
            return Ok(());
        }
        let of_kind = |kind| self.constraints.iter().filter(move |c| c.kind == kind);
        let threshold = self.tolerance * self.grand_total.max(T::one());
        for comp in of_kind(ConstraintKind::Complementary) {
            for one_d in of_kind(ConstraintKind::OneDimensional) {
                if one_d.axis == comp.axis {
                    continue; // different margins
                }
                let disagreement = comp
                    .targets
                    .iter()
                    .zip(&one_d.targets)
                    .position(|(&a, &b)| (a - b).abs() > threshold);
                if let Some(index) = disagreement {
                    return Err(IpfError::ContradictoryConstraints {
                        complementary_axis: comp.axis,
                        one_dimensional_axis: one_d.axis,
                        index,
                    });
                }
            }
        }
        Ok(())
    }
    /// Returns the number of constrained axes.
    pub const fn num_axes(&self) -> usize {
        self.constraints.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constraint_set_new() {
        let cs = ConstraintSet::<f64>::new();
        // Should create an empty constraint set
        // We can't directly inspect it, but we should be able to build it
        let result = cs.build();
        assert!(result.is_ok());
    }

    #[test]
    fn test_add_single_constraint() {
        let cs = ConstraintSet::<f64>::new();
        let result = cs.add_complementary(0, vec![10.0, 20.0, 30.0]);
        assert!(result.is_ok());
    }

    #[test]
    fn test_add_constraint_with_negative_target() {
        let cs = ConstraintSet::<f64>::new();
        let result = cs.add_complementary(0, vec![10.0, -5.0, 30.0]);
        assert!(result.is_err());
        match result {
            Err(IpfError::NegativeTarget { axis, index }) => {
                assert_eq!(axis, 0);
                assert_eq!(index, 1);
            }
            _ => panic!("Expected NegativeTarget error"),
        }
    }

    #[test]
    fn test_add_constraint_with_nan_target() {
        let result = ConstraintSet::<f64>::new().add_complementary(0, vec![10.0, f64::NAN, 30.0]);
        assert!(matches!(
            result,
            Err(IpfError::NonFiniteTarget { axis: 0, index: 1 })
        ));
    }

    #[test]
    fn test_add_constraint_with_infinite_target() {
        let result = ConstraintSet::<f64>::new().add_complementary(1, vec![10.0, f64::INFINITY]);
        assert!(matches!(
            result,
            Err(IpfError::NonFiniteTarget { axis: 1, index: 1 })
        ));
    }

    #[test]
    fn test_add_1d_constraint_with_nan_target() {
        let result = ConstraintSet::<f64>::new().add_1d(0, vec![f64::NAN]);
        assert!(matches!(
            result,
            Err(IpfError::NonFiniteTarget { axis: 0, index: 0 })
        ));
    }

    #[test]
    fn test_duplicate_axis_same_kind_rejected() {
        let result = ConstraintSet::<f64>::new()
            .add_complementary(0, vec![10.0, 20.0])
            .unwrap()
            .add_complementary(0, vec![20.0, 10.0])
            .unwrap()
            .build();
        assert!(matches!(result, Err(IpfError::DuplicateAxis { axis: 0 })));
    }

    #[test]
    fn test_duplicate_axis_1d_rejected() {
        let result = ConstraintSet::<f64>::new()
            .add_1d(1, vec![10.0, 20.0])
            .unwrap()
            .add_1d(1, vec![10.0, 20.0])
            .unwrap()
            .build();
        assert!(matches!(result, Err(IpfError::DuplicateAxis { axis: 1 })));
    }

    #[test]
    fn test_same_axis_different_kinds_allowed() {
        // Complementary and 1-D constraints on the same axis constrain
        // different sums; both may be present.
        let result = ConstraintSet::<f64>::new()
            .add_complementary(0, vec![15.0, 15.0])
            .unwrap()
            .add_1d(0, vec![10.0, 20.0])
            .unwrap()
            .build();
        assert!(result.is_ok());
    }

    #[test]
    fn test_add_multiple_constraints() {
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![10.0, 20.0]).expect("Failed to add axis 0");
        let cs = cs.add_complementary(1, vec![15.0, 15.0]).expect("Failed to add axis 1");
        let result = cs.build();
        assert!(result.is_ok());
    }

    #[test]
    fn test_inconsistent_marginals() {
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![10.0, 20.0]).expect("Failed to add axis 0");
        let cs = cs.add_complementary(1, vec![10.0, 15.0]).expect("Failed to add axis 1");
        let result = cs.build();
        assert!(result.is_err());
        match result {
            Err(IpfError::InconsistentMarginals {
                axis_a,
                axis_b,
                diff,
            }) => {
                assert_eq!(axis_a, 0);
                assert_eq!(axis_b, 1);
                assert!((diff - 5.0).abs() < 1e-10);
            }
            _ => panic!("Expected InconsistentMarginals error"),
        }
    }

    #[test]
    fn test_validated_constraints_getters() {
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![10.0, 20.0]).expect("Failed to add axis 0");
        let cs = cs.add_complementary(1, vec![15.0, 15.0]).expect("Failed to add axis 1");
        let validated = cs.build().expect("Failed to build");

        // Test grand_total
        assert!((validated.grand_total() - 30.0).abs() < 1e-10);

        // Test num_axes
        assert_eq!(validated.num_axes(), 2);

        // Test constraints
        let constraints = validated.constraints();
        assert_eq!(constraints.len(), 2);
        assert_eq!(constraints[0].axis, 0);
        assert_eq!(constraints[0].targets, vec![10.0, 20.0]);
        assert_eq!(constraints[1].axis, 1);
        assert_eq!(constraints[1].targets, vec![15.0, 15.0]);
    }

    #[test]
    fn test_zero_targets() {
        // Zero targets should be valid
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![0.0, 0.0]).expect("Failed to add axis 0");
        let result = cs.build();
        assert!(result.is_ok());
        let validated = result.unwrap();
        assert!((validated.grand_total() - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_single_constraint() {
        // Single constraint should build successfully
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![5.0, 10.0, 15.0]).expect("Failed to add axis 0");
        let result = cs.build();
        assert!(result.is_ok());
        let validated = result.unwrap();
        assert_eq!(validated.num_axes(), 1);
        assert!((validated.grand_total() - 30.0).abs() < 1e-10);
    }

    #[test]
    fn test_very_small_tolerance() {
        // Differences within tolerance should pass
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![10.0, 20.0]).expect("Failed to add axis 0");
        // Add a constraint with a tiny difference (within 1e-10 tolerance)
        let cs = cs
            .add_complementary(1, vec![15.0, 15.0 + 1e-11])
            .expect("Failed to add axis 1");
        let result = cs.build();
        assert!(result.is_ok());
    }

    #[test]
    fn test_empty_targets() {
        // Empty targets vector should be valid
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![]).expect("Failed to add axis 0");
        let result = cs.build();
        assert!(result.is_ok());
        let validated = result.unwrap();
        assert!((validated.grand_total() - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_build_with_custom_tolerance() {
        // Test with a looser tolerance
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![10.0, 20.0]).expect("Failed to add axis 0");
        let cs = cs.add_complementary(1, vec![15.0, 15.01]).expect("Failed to add axis 1");

        // Should fail with default tight tolerance
        let result_default = cs.clone().build();
        assert!(result_default.is_err());

        // Should pass with looser tolerance
        let result_loose = cs.build_with_tolerance(0.1);
        assert!(result_loose.is_ok());
    }

    #[test]
    fn test_build_with_tight_tolerance() {
        // Test with a tighter tolerance than default
        let cs = ConstraintSet::<f64>::new();
        let cs = cs.add_complementary(0, vec![10.0, 20.0]).expect("Failed to add axis 0");
        let cs = cs.add_complementary(1, vec![15.0, 15.0 + 1e-11]).expect("Failed to add axis 1");

        // Should pass with default tolerance (1e-10 * 30)
        let result_default = cs.clone().build();
        assert!(result_default.is_ok());

        // Should fail with tighter tolerance (1e-13 * 30 < 1e-11)
        let result_tight = cs.build_with_tolerance(1e-13);
        assert!(result_tight.is_err());
    }

    #[test]
    fn test_population_scale_float_dust_accepted() {
        // The same total split two ways: the sums differ only by float
        // rounding, which at 3.3e8 is far above an absolute 1e-10.
        let total = 3.3e8;
        let dust = 1e-6;
        let result = ConstraintSet::<f64>::new()
            .add_1d(0, vec![total * 0.25, total * 0.75])
            .unwrap()
            .add_1d(1, vec![total * 0.5, total * 0.5 + dust])
            .unwrap()
            .build();
        assert!(result.is_ok());
    }

    #[test]
    fn test_population_scale_real_mismatch_rejected() {
        // One person out of 330 million is a genuine mismatch, not dust.
        let result = ConstraintSet::<f64>::new()
            .add_1d(0, vec![1.0e8, 2.3e8])
            .unwrap()
            .add_1d(1, vec![1.65e8, 1.65e8 + 1.0])
            .unwrap()
            .build();
        assert!(matches!(
            result,
            Err(IpfError::InconsistentMarginals { axis_a: 0, axis_b: 1, .. })
        ));
    }

    #[test]
    fn test_f32_default_allows_rounding_only() {
        let build = |b: Vec<f32>| {
            ConstraintSet::new()
                .add_1d(0, vec![0.1f32, 0.2, 0.7])
                .unwrap()
                .add_1d(1, b)
                .unwrap()
                .build()
        };
        // Sums to 1 + epsilon: rounding, not a mismatch.
        assert!(build(vec![0.5, 0.5 + f32::EPSILON]).is_ok());
        // A hundredth of a percentage point is a real mismatch.
        assert!(build(vec![0.5, 0.5001]).is_err());
    }

    #[test]
    fn test_small_totals_use_absolute_scale() {
        // Totals below 1 clamp the scale to 1 rather than shrinking it.
        let build = |b: f64| {
            ConstraintSet::<f64>::new()
                .add_1d(0, vec![0.05, 0.05])
                .unwrap()
                .add_1d(1, vec![0.05, b])
                .unwrap()
                .build()
        };
        assert!(build(0.05 + 5e-11).is_ok());
        assert!(build(0.05 + 5e-10).is_err());
    }
}
