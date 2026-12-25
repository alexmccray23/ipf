use num_traits::Float;

/// Smallest relative error worth testing for in `T`: 32 epsilons.
///
/// Margins are plain sums, so they carry a few epsilons of rounding error that
/// no amount of iterating removes. Measured on `f32` fits, the residual bottoms
/// out around 1 epsilon of the grand total for small tables and 15 for a
/// million cells.
pub fn rounding_floor<T: Float>() -> T {
    T::epsilon() * T::from(32).unwrap()
}

/// Default relative tolerance: 1e-10, or [`rounding_floor`] for types too
/// coarse to reach that (about 4e-6 for `f32`).
pub fn default_tolerance<T: Float>() -> T {
    T::from(1e-10).unwrap().max(rounding_floor())
}

#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")
)]
/// Configuration for the IPF solver's stopping criteria.
pub struct ConvergenceConfig<T: Float> {
    pub max_iterations: usize, // default: 1000
    /// Convergence tolerance, interpreted relative to the constraint grand
    /// total `G` (clamped to at least 1) for the margin-based criteria:
    ///
    /// - [`MaxAbsDiff`](ConvergenceCriterion::MaxAbsDiff): converges when
    ///   `max |target - observed| <= tolerance * G`
    /// - [`SumSquaredDiff`](ConvergenceCriterion::SumSquaredDiff): converges
    ///   when `sum((target - observed)^2) <= tolerance * G^2`
    /// - [`MaxRelativeChange`](ConvergenceCriterion::MaxRelativeChange): used
    ///   directly for the cell change (already scale-free), and the margins
    ///   must also meet the `MaxAbsDiff` rule
    ///
    /// The default is 1e-10 for `f64`. Coarser types get 32 epsilons (about
    /// 4e-6 for `f32`), since 1e-10 is below their resolution. An explicit
    /// tolerance is used exactly as given.
    ///
    /// This keeps the default meaningful whether targets sum to 30 or
    /// to hundreds of millions; a purely absolute tolerance of 1e-10 is below
    /// f64 resolution for population-scale margins and could never be met.
    pub tolerance: T,
    pub criterion: ConvergenceCriterion,
}

impl<T: Float> Default for ConvergenceConfig<T> {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: default_tolerance(),
            criterion: ConvergenceCriterion::MaxAbsDiff,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
/// Metric used to measure how close the current margins are to the targets.
pub enum ConvergenceCriterion {
    /// max |`observed_margin` - `target_margin`|
    MaxAbsDiff,
    /// sum of squared differences
    SumSquaredDiff,
    /// max relative change in any cell between iterations
    ///
    /// Settled cells don't prove the targets were met, so convergence also
    /// requires the margins to pass the `MaxAbsDiff` rule (allowing for
    /// rounding error). The reported residual is still the cell change: if it
    /// is within tolerance but `converged` is false, the fit stalled short of
    /// its targets. Use [`IpfSolver::evaluate`](crate::IpfSolver::evaluate)
    /// to measure by how much.
    MaxRelativeChange,
}

#[derive(Debug)]
#[must_use = "the fit may not have converged; check `converged`"]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")
)]
/// Summary of the solver's outcome after [`IpfSolver::fit`](crate::IpfSolver::fit) returns.
///
/// With the `serde` feature, NaN residuals are written as null and read back
/// as NaN. Formats without infinities, such as JSON, turn those into NaN too.
pub struct ConvergenceReport<T: Float> {
    /// Whether the fit met the configured tolerance. `false` means the
    /// targets were not reached, even though the solver returned `Ok`.
    pub converged: bool,
    pub iterations: usize,
    #[cfg_attr(feature = "serde", serde(with = "nan_as_null"))]
    pub final_residual: T,
    // `default` keeps the field optional on input, which `with` would undo.
    #[cfg_attr(feature = "serde", serde(default, with = "nan_as_null::history"))]
    pub residual_history: Option<Vec<T>>, // if diagnostics enabled
}

/// Residuals of failed fits are NaN, which JSON can only write as null. Going
/// through `Option` in both directions makes that readable again, and keeps
/// binary formats symmetric.
#[cfg(feature = "serde")]
mod nan_as_null {
    use num_traits::Float;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    fn to_option<T: Float>(value: T) -> Option<T> {
        (!value.is_nan()).then_some(value)
    }

    fn from_option<T: Float>(value: Option<T>) -> T {
        value.unwrap_or_else(T::nan)
    }

    pub fn serialize<T, S>(value: &T, serializer: S) -> Result<S::Ok, S::Error>
    where
        T: Float + Serialize,
        S: Serializer,
    {
        to_option(*value).serialize(serializer)
    }

    pub fn deserialize<'de, T, D>(deserializer: D) -> Result<T, D::Error>
    where
        T: Float + Deserialize<'de>,
        D: Deserializer<'de>,
    {
        Option::deserialize(deserializer).map(from_option)
    }

    pub mod history {
        use super::{
            Deserialize, Deserializer, Float, Serialize, Serializer, from_option, to_option,
        };

        // serde's `with` passes a reference to the field as declared.
        #[allow(clippy::ref_option)]
        pub fn serialize<T, S>(value: &Option<Vec<T>>, serializer: S) -> Result<S::Ok, S::Error>
        where
            T: Float + Serialize,
            S: Serializer,
        {
            value
                .as_ref()
                .map(|h| h.iter().map(|&v| to_option(v)).collect::<Vec<_>>())
                .serialize(serializer)
        }

        pub fn deserialize<'de, T, D>(deserializer: D) -> Result<Option<Vec<T>>, D::Error>
        where
            T: Float + Deserialize<'de>,
            D: Deserializer<'de>,
        {
            let history: Option<Vec<Option<T>>> = Option::deserialize(deserializer)?;
            Ok(history.map(|h| h.into_iter().map(from_option).collect()))
        }
    }
}
