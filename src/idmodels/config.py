import datetime
import itertools
import math
import warnings
from abc import ABC
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar

from iddata.enums import (
    Disease,  # used internally for RunConfig.disease; import from iddata.enums directly in callers
    SourceType,  # re-exported for callers: from idmodels.config import SourceType
)

from idmodels.calendar_effects import holiday_week_ends

# lightgbm.LGBMRegressor arguments GBQR sets itself, which GBQRModelConfig.lgb_params may not set. LightGBM's
# aliases for them are included: an alias passed alongside GBQR's argument takes precedence (e.g. `seed` replaces
# GBQR's per-fit random_state, giving every bag and quantile level the same seed). So are the specific seeds LightGBM
# derives from random_state, which would otherwise be the same in every fit
GBQR_RESERVED_LGB_PARAMS = frozenset({
    "objective", "objective_type", "app", "application", "loss",
    "alpha",
    "random_state", "seed", "random_seed",
    "data_random_seed", "data_seed", "bagging_seed", "bagging_fraction_seed", "feature_fraction_seed", "extra_seed",
    "drop_seed", "objective_seed",
    "n_jobs", "num_threads", "num_thread", "nthread", "nthreads",
    "verbosity", "verbose",
    "importance_type",
})


def _lightgbm_param_names() -> set[str]:
    """Every keyword lightgbm.LGBMRegressor accepts: its constructor's arguments, and LightGBM's parameters with
    their aliases."""
    import inspect

    import lightgbm as lgb
    from lightgbm.basic import _ConfigAliases  # private: LightGBM has no public list of its parameters

    _ConfigAliases.get("seed")  # LightGBM loads the alias table on first use
    names = set(inspect.signature(lgb.LGBMRegressor.__init__).parameters) - {"self", "kwargs"}
    return names | _ConfigAliases.get(*_ConfigAliases.aliases)

SMH_UNUSED_WHEN_FITTING_SEPARATELY = (
    "SMH is a source but fit_locations_separately=True: SMH data will not be used for fitting, since "
    "per-location fits only train on each real location's own rows and never include SMH's synthetic "
    "'syn-' locations."
)


class PowerTransform(str, Enum):
    FOURTH_ROOT = "4rt"
    NONE = "none"


class PoolingStrategy(str, Enum):
    UNSHARED = "unshared"
    SHARED = "shared"
    # separate values per location, shrunk toward a learned mean; only valid for the SARIXModelConfig fields in
    # SARIXModelConfig.PARTIAL_POOLING_FIELDS
    PARTIAL = "partial"


class InnovationDistribution(str, Enum):
    NORMAL = "normal"
    # Student's t, standardized so that sigma is the innovation sd, with degrees of freedom above 2
    T = "t"


def _positive_finite(value: float) -> bool:
    return math.isfinite(value) and value > 0


@dataclass
class ModelConfig(ABC):
    """Abstract base for model configuration."""

    model_name: str
    main_source: SourceType
    fit_locations_separately: bool
    power_transform: PowerTransform

    def __post_init__(self):
        if type(self) is ModelConfig:
            raise TypeError("ModelConfig is abstract - use SARIXModelConfig or GBQRModelConfig")


@dataclass
class RunConfig:
    """
    Run configuration: disease, locations, output paths, quantile levels, sample output. q_levels/q_labels may be
    empty for a samples-only run (models that support samples only).
    """

    disease: Disease
    ref_date: datetime.date
    output_root: Path
    artifact_store_root: Path | None
    max_horizon: int
    states: list[str]
    hsas: list[str]
    q_levels: list[float]
    q_labels: list[str]
    # number of sample trajectories to output per location, in addition to quantiles; 0 disables sample output.
    # Samples are labeled "{unique_id}-{n}" (unique_id = agg_level + location, e.g. "state25-1"), with n running from
    # 1 to num_sample_forecasts. Each label is scoped to one location, so samples are marginal: a model with joint
    # (cross-location) samples would need labels shared across locations
    num_sample_forecasts: int = 0
    # drop (with a warning) locations missing a main-source value for the latest week; their unique_ids are recorded
    # in the model's dropped_unique_ids. The output will then be missing those locations, which matters for hubs
    # that require a full location set. Mainly needed for SARIX, which can't fit a trailing NaN (GBQR can predict
    # from a NaN feature row). Dropping removes the location's whole history, which also affects other locations'
    # fits: it leaves SARIX's pooled fit, and with GBQR's directional wave features, it disappears as a neighbor
    # for all weeks, not just the latest
    drop_incomplete_locations: bool = False
    # raise an error if the latest main-source week with a non-NaN value is older than ref_date minus this many weeks,
    # i.e. the source hasn't published the expected week yet (forecasting from stale data would silently shift every
    # horizon by a week). 1 matches NSSP and NHSN under the current reference-date convention; None turns the check off
    # (e.g. for backtests where the lag differed). When set, drop_incomplete_locations compares each location against
    # this expected week rather than the newest week in the data
    max_data_lag_weeks: int | None = 1


    def __post_init__(self):
        self.validate()


    def validate(self):
        """
        Raise if the quantile or sample output settings are invalid. Runs when the config is created and again when a
        model runs, since fields (e.g. num_sample_forecasts) can be changed after construction.
        """
        if len(self.q_levels) != len(self.q_labels):
            raise ValueError(f"q_levels and q_labels must have the same length, got {len(self.q_levels)} and "
                             f"{len(self.q_labels)}.")
        # q_levels may be empty for a samples-only run, but a run must output something
        if not self.q_levels and self.num_sample_forecasts == 0:
            raise ValueError("RunConfig requests no output: set q_levels/q_labels, num_sample_forecasts, or both.")
        if self.num_sample_forecasts < 0:
            raise ValueError(f"num_sample_forecasts must be at least 0, got {self.num_sample_forecasts}.")
        # a float (e.g. 1.5) would give a non-Saturday expected week; bool is excluded since it subclasses int
        lag = self.max_data_lag_weeks
        if lag is not None and (not isinstance(lag, int) or isinstance(lag, bool) or lag < 0):
            raise ValueError(f"max_data_lag_weeks must be an int of at least 0 (or None), got {lag!r}.")


@dataclass
class SARIXModelConfig(ModelConfig):
    # p=0 and P=0 gives a model with no autoregressive terms, e.g. a Fourier-only SARIXFourierModelConfig
    p: int = 0
    P: int = 0
    d: int = 0
    D: int = 0
    season_period: int = 1
    theta_pooling: PoolingStrategy = PoolingStrategy.UNSHARED
    sigma_pooling: PoolingStrategy = PoolingStrategy.UNSHARED
    x: list = field(default_factory=list)
    num_warmup: int = 2000
    num_samples: int = 2000
    num_chains: int = 1
    # intercept on the modeled scale (after power transform, centering/scaling, and differencing): a level with d=0
    # and a drift with d=1. Without AR terms and with d=0, the Fourier terms average to zero over a year, so an
    # intercept is needed to fit the series' level. intercept_pooling is required when include_intercept is True
    # (UNSHARED, SHARED, or PARTIAL) and must be None otherwise
    include_intercept: bool = False
    intercept_pooling: PoolingStrategy | None = None
    # calendar (holiday) effects: holiday specs such as ["thanksgiving", "christmas", "new_year", "new_year+1"]
    # (see idmodels.calendar_effects), each getting its own multiplicative effect on the target. Empty means no
    # calendar effects. calendar_pooling is required when calendar_holidays is non-empty (UNSHARED, SHARED, or
    # PARTIAL). Only the target gets calendar effects: a holiday dip in a covariate in x (e.g. NSSP as a covariate
    # for NHSN) enters the autoregressive terms unadjusted. calendar_effect_sd_prior_scale and
    # calendar_effect_mu_prior_scale: None (the default) leaves the argument out of the SARIX call, so SARIX's own
    # default applies
    calendar_holidays: list[str] = field(default_factory=list)
    calendar_pooling: PoolingStrategy | None = None
    calendar_effect_sd_prior_scale: float | None = None
    calendar_effect_mu_prior_scale: float | None = None
    # innovation distribution: NORMAL or T (see InnovationDistribution and sarix's SARIX docs). innovation_df_pooling
    # is required with T and pools the degrees of freedom across locations (UNSHARED, SHARED, or PARTIAL).
    # innovation_df_prior_scale: None (the default) leaves the argument out of the SARIX call, so SARIX's own default
    # applies
    innovation_dist: InnovationDistribution = InnovationDistribution.NORMAL
    innovation_df_pooling: PoolingStrategy | None = None
    innovation_df_prior_scale: float | None = None
    # level-dependent innovation sd (formulas and priors in sarix's SARIX docs). With sigma_level, the innovation sd of
    # each modeled variable (inc_trans_cs and any x covariates) at week t is sigma * softplus(a + b * z) / softplus(a).
    # z is the variable's value at week t - 1 (with calendar effects divided out, if any) minus its mean over the fit
    # window for that location, b is a fitted coefficient and a is a fitted offset, one per variable and shared
    # across locations. sigma_level_pooling is required with sigma_level and pools only b across locations
    # (UNSHARED, SHARED, or PARTIAL). Needs d = D = 0 and p > 0 or P > 0.
    # sigma_level_prior_scale and sigma_level_offset_prior_scale: None (the default) leaves the argument out of the
    # SARIX call, so SARIX's own default applies
    sigma_level: bool = False
    sigma_level_pooling: PoolingStrategy | None = None
    sigma_level_prior_scale: float | None = None
    sigma_level_offset_prior_scale: float | None = None
    # checks on SARIX's posterior predictive draws, for every SARIX model. Unless draw_cap_multiple (at least 1) is
    # None, forecasts above draw_cap_multiple times the location's largest value in the fit window, compared before
    # the power transform (incidence plus any floors and offsets), are capped at that value, with a warning. The run
    # fails if, for any location and horizon, more than max_capped_draw_share of the draws are capped: at 25%, the
    # 0.75 quantile and above are the cap, a sign of a broken fit. Draws with NaN or inf forecasts (with a cap, +inf
    # is capped instead) are dropped for all locations, with a warning. The run fails if more than
    # max_dropped_draw_share of the draws are dropped or, when quantiles are requested, if fewer than
    # min_kept_draws_for_quantiles are left
    max_dropped_draw_share: float = 0.01
    min_kept_draws_for_quantiles: int = 100
    draw_cap_multiple: float | None = 5.0
    max_capped_draw_share: float = 0.25

    # pooling fields that accept PoolingStrategy.PARTIAL
    PARTIAL_POOLING_FIELDS: ClassVar[tuple[str, ...]] = ("intercept_pooling", "calendar_pooling",
                                                            "innovation_df_pooling", "sigma_level_pooling")

    def __post_init__(self):
        super().__post_init__()
        for name in self._pooling_fields():
            value = getattr(self, name)
            if value is None:
                continue
            value = PoolingStrategy(value)
            if value is PoolingStrategy.PARTIAL and name not in self.PARTIAL_POOLING_FIELDS:
                raise ValueError(f"{name} must be PoolingStrategy.UNSHARED or PoolingStrategy.SHARED, got PARTIAL; "
                                 f"PARTIAL is only supported for {', '.join(self.PARTIAL_POOLING_FIELDS)}.")
            setattr(self, name, value)

        if self.include_intercept and self.intercept_pooling is None:
            raise ValueError("intercept_pooling must be set when include_intercept is True.")
        if not self.include_intercept and self.intercept_pooling is not None:
            raise ValueError("intercept_pooling must be None when include_intercept is False.")
        try:
            self.innovation_dist = InnovationDistribution(self.innovation_dist)
        except ValueError:
            raise ValueError(f"innovation_dist must be one of {[d.value for d in InnovationDistribution]}, got "
                             f"{self.innovation_dist!r}") from None
        if self.innovation_dist is InnovationDistribution.T and self.innovation_df_pooling is None:
            raise ValueError("innovation_df_pooling must be specified when innovation_dist is T")
        if self.innovation_dist is InnovationDistribution.NORMAL and self.innovation_df_pooling is not None:
            raise ValueError("innovation_df_pooling should not be specified when innovation_dist is NORMAL")
        # a string such as "false" from a YAML or JSON config would otherwise count as True
        if not isinstance(self.sigma_level, bool):
            raise ValueError(f"sigma_level must be True or False, got {self.sigma_level!r}")
        if self.sigma_level and self.sigma_level_pooling is None:
            raise ValueError("sigma_level_pooling must be specified when sigma_level is True")
        if not self.sigma_level and self.sigma_level_pooling is not None:
            raise ValueError("sigma_level_pooling should not be specified when sigma_level is False")
        if self.sigma_level:
            if self.d != 0 or self.D != 0:
                raise ValueError(f"sigma_level requires d = 0 and D = 0, got d = {self.d} and D = {self.D}")
            if self.p == 0 and self.P == 0:
                raise ValueError("sigma_level requires at least one autoregressive lag (p > 0 or P > 0)")
            for name in ("sigma_level_prior_scale", "sigma_level_offset_prior_scale"):
                value = getattr(self, name)
                if value is not None and not _positive_finite(value):
                    raise ValueError(f"{name} must be positive and finite or None, got {value}")
        if self.calendar_holidays:
            if len(set(self.calendar_holidays)) != len(self.calendar_holidays):
                raise ValueError(f"calendar_holidays must be distinct, got {self.calendar_holidays}")
            # calendar_labels rejects specs that share a week, but only after the data load. Some pairs always do
            # (new_year and christmas+1), others only in some years (thanksgiving and christmas-4), so check a
            # wide range of years here
            years = range(2000, 2101)
            weeks = {spec: set(holiday_week_ends(spec, years)) for spec in self.calendar_holidays}
            for a, b in itertools.combinations(self.calendar_holidays, 2):
                if weeks[a] & weeks[b]:
                    raise ValueError(f"calendar_holidays {a!r} and {b!r} fall in the same week in some years, got "
                                     f"{self.calendar_holidays}")
            if self.calendar_pooling is None:
                raise ValueError("calendar_pooling must be specified when calendar_holidays is non-empty")
        elif self.calendar_pooling is not None:
            raise ValueError("calendar_pooling should not be specified when calendar_holidays is empty")
        for name in ("calendar_effect_sd_prior_scale", "calendar_effect_mu_prior_scale", "innovation_df_prior_scale"):
            value = getattr(self, name)
            if value is not None and not _positive_finite(value):
                raise ValueError(f"{name} must be positive and finite or None, got {value}")
        multiple = self.draw_cap_multiple
        if multiple is not None and not (math.isfinite(multiple) and multiple >= 1):
            raise ValueError(f"draw_cap_multiple must be finite and at least 1 or None, got {multiple}")
        for name in ("max_dropped_draw_share", "max_capped_draw_share"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {getattr(self, name)}")
        min_draws = self.min_kept_draws_for_quantiles
        if isinstance(min_draws, bool) or not isinstance(min_draws, int) or min_draws < 1:
            raise ValueError(f"min_kept_draws_for_quantiles must be a positive integer, got {min_draws!r}")

    def _pooling_fields(self) -> list[str]:
        """Names of the pooling fields to validate, extended by subclasses."""
        return ["theta_pooling", "sigma_pooling", "intercept_pooling", "calendar_pooling", "innovation_df_pooling",
                "sigma_level_pooling"]


@dataclass
class SARIXFourierModelConfig(SARIXModelConfig):
    fourier_K: int = 1
    fourier_pooling: PoolingStrategy = PoolingStrategy.UNSHARED

    def _pooling_fields(self) -> list[str]:
        return super()._pooling_fields() + ["fourier_pooling"]


@dataclass
class GBQRModelConfig(ModelConfig):
    supplementary_sources: list[SourceType] = field(default_factory=list)
    incl_level_feats: bool = True
    num_bags: int = 100
    bag_frac_samples: float = 0.7
    reporting_adj: bool = False
    # save each fit's feature importances (LightGBM's "gain": total loss reduction from splits on the feature)
    save_feat_importance: bool = False
    # extra keyword arguments for each lightgbm.LGBMRegressor fit (e.g. tuned n_estimators, learning_rate,
    # num_leaves); empty = LightGBM's defaults. GBQR sets objective, alpha, random_state, n_jobs, verbosity and
    # importance_type itself, so those keys, their LightGBM aliases and the seeds derived from random_state
    # (GBQR_RESERVED_LGB_PARAMS) are rejected, as are keys LightGBM does not know (LightGBM would only warn, and
    # GBQR silences its warnings). Note that subsample (row bagging) has no effect unless subsample_freq is set too
    lgb_params: dict[str, Any] = field(default_factory=dict)

    # smh trajectory filters. SMH rows are only used when fit_locations_separately=False: per-location
    # fits train on each real location's own rows, which never include SMH's synthetic "syn-" locations
    smh_model: list[str] = field(default_factory=list)
    # explicit output_type_ids (trajectory sample ids), applied as-is across every round and location.
    # Note that ids only mean "the same trajectory everywhere" in round 4: rounds 5+ scope each id to a
    # single location, so an explicit list there typically keeps SMH rows for just one location. To get
    # trajectories for every location, use smh_num_otid instead.
    smh_otid: list[str] = field(default_factory=list)
    # alternative to smh_otid: randomly sample this many output_type_ids from those available
    # for smh_model, since they're arbitrary per model and not necessarily sequential. Sampled
    # independently within each (round, location, model), so every location gets trajectories
    smh_num_otid: int | None = None
    # seed for smh_num_otid sampling; None uses GBQR's ref_date-based seed. Sampled ids for the requested
    # locations are saved under artifact_store_root/UMass-{model_name}/smh_otid/ when artifact_store_root is set
    smh_otid_seed: int | None = None

    # directional wave features (disabled by default)
    use_directional_waves: bool = False
    wave_directions: list[str] = field(default_factory=lambda: ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    wave_temporal_lags: list[int] = field(default_factory=lambda: [1, 2])
    wave_max_distance_km: float = 1000.0
    wave_include_velocity: bool = False
    wave_include_aggregate: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.lgb_params, dict):
            raise TypeError(f"lgb_params must be a dict, not {type(self.lgb_params).__name__}.")
        reserved = sorted(set(self.lgb_params) & GBQR_RESERVED_LGB_PARAMS)
        if reserved:
            raise ValueError(f"lgb_params may not set {reserved}: GBQR sets them (or the settings they alias) itself.")
        unknown = sorted(set(self.lgb_params) - _lightgbm_param_names()) if self.lgb_params else []
        if unknown:
            raise ValueError(f"lgb_params has keys LightGBM does not know: {unknown}.")
        if self.smh_otid and self.smh_num_otid:
            raise ValueError("Set at most one of smh_otid (an explicit list) and smh_num_otid (a random sample size).")
        # without this, smh_num_otid=0 would be falsy and silently mean "no trajectory filter" (all trajectories)
        if self.smh_num_otid is not None and self.smh_num_otid < 1:
            raise ValueError(f"smh_num_otid must be at least 1 (or None), got {self.smh_num_otid}.")
        # also warned at run time (GBQRModel._fit_and_predict), in case the config is changed after construction
        if self.fit_locations_separately and SourceType.SMH in [self.main_source] + self.supplementary_sources:
            warnings.warn(SMH_UNUSED_WHEN_FITTING_SEPARATELY, stacklevel=3)
        # SMH's synthetic "syn-" locations have no centroids, so wave features can't be computed for them
        if self.use_directional_waves and SourceType.SMH in [self.main_source] + self.supplementary_sources:
            raise ValueError("use_directional_waves=True is not supported with SMH as a source: SMH's synthetic "
                             "'syn-' locations have no centroids.")


@dataclass
class PeakModelConfig:
    """
    Configuration shared by the direct seasonal-peak models (see idmodels.peak). These models always forecast the
    NHSN peak; `supplementary_sources` (ILINet and/or FluSurvNet) supply additional historical seasons used only for
    training.
    """

    model_name: str
    supplementary_sources: list[SourceType] = field(default_factory=lambda: [SourceType.ILINET, SourceType.FLUSURVNET])
    # (source, location) pairs never used for training. ILINet for Puerto Rico and the US Virgin Islands is zero for
    # whole seasons or has implausible pre-season values (sparse lab testing), so it is excluded.
    exclude_training_series: list[tuple[str, str]] = field(default_factory=lambda: [("ilinet", "72"), ("ilinet", "78")])
    # season weeks (1 = MMWR week 31) bounding the window in which the peak is defined. The FluSight window is the 34
    # weeks starting MMWR week 40, which is always season weeks 10-43 (e.g. 2025-10-04 through 2026-05-23 for 2025/26
    # and 2026-10-10 through 2027-05-29 for 2026/27), so these do not need to change from season to season
    window_start_week: int = 10
    window_end_week: int = 43
    # earliest season week of the most recent observation for which training rows are built
    replay_start_week: int = 5
    # minimum number of non-missing in-window weeks for a historical season to be used for training
    min_window_obs: int = 25
    # data revision (backfill) Monte Carlo
    num_revision_draws: int = 200
    revision_max_lag: int = 10
    # if False, raise an error when a requested location has no current-season NHSN data or population; if True,
    # omit such locations from the forecast with a warning (an error is still raised if no location has data)
    drop_missing_locations: bool = False
    # floor applied to every peak-week probability before renormalizing; guarantees a finite log score
    pmf_floor: float = 1e-4
    # standard deviation (in weeks) of the Gaussian kernel used to smooth the climatological peak-week distribution
    timing_smoothing_sd: float = 1.5
    # number of stratified probability levels per revision draw used to turn predicted z quantiles into samples
    num_size_levels: int = 200

    def __post_init__(self):
        if type(self) is PeakModelConfig:
            raise TypeError("PeakModelConfig is abstract - use one of the model-specific peak configs")


@dataclass
class PeakBaselineModelConfig(PeakModelConfig):
    # half-width (in season weeks) of the window of historical rows used for the empirical distribution of peak size
    size_week_halfwidth: int = 2


@dataclass
class PeakGBQRModelConfig(PeakModelConfig):
    num_bags: int = 25
    progress_bar: bool = True
    bag_frac_samples: float = 0.7
    # timing classes are {already peaked, 1, ..., max_k weeks ahead, more than max_k weeks ahead}
    max_k: int = 12
    # feature groups for the peak-size quantile regressions and the timing classifier, from "core"
    # (idmodels.peak.series.CORE_FEATURES), "sb" (synchrony and burden, SYNC_BURDEN_FEATURES) and "holiday"
    # (idmodels.peak.extra_features.FEATURE_GROUPS)
    size_feature_groups: list[str] = field(default_factory=lambda: ["core"])
    timing_feature_groups: list[str] = field(default_factory=lambda: ["core"])
    # passed through to lightgbm
    n_estimators: int = 100
    learning_rate: float = 0.05
    min_child_samples: int = 50
    # starting point from which the peak-size quantile regressions boost. "quantile" (LightGBM's default): each level
    # starts from its own unconditional quantile of z. "median": the levels above 0.5 start from the median of z in
    # the bag's training rows. Training rows replay whole seasons, so the upper unconditional quantiles are dominated
    # by early-season rows with large remaining growth, and with "quantile" the upper levels stay far above the
    # running maximum after the peak; "median" lets them come down. Levels at or below 0.5 are unaffected.
    size_init: str = "quantile"
    # learning rate for the peak-size models only: any positive number, or None to use the value of learning_rate above.
    # The timing model always uses learning_rate.
    size_learning_rate: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.size_init not in ("quantile", "median"):
            raise ValueError(f"size_init must be 'quantile' or 'median', not {self.size_init!r}")
        if self.size_learning_rate is not None and self.size_learning_rate <= 0:
            raise ValueError(f"size_learning_rate must be positive, not {self.size_learning_rate}")
