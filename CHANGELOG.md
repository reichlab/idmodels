# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `GBQRModelConfig.lgb_params` (default empty: LightGBM's defaults, as before): extra keyword arguments for every `lightgbm.LGBMRegressor` that GBQR fits, such as tuned `n_estimators`, `learning_rate` or `num_leaves`. GBQR still sets `objective`, `alpha`, `random_state`, `n_jobs`, `verbosity` and `importance_type` itself; setting any of them, a LightGBM alias for one (such as `seed`, `num_threads` or `objective_type`, which LightGBM would otherwise let override GBQR's value) or one of the seeds LightGBM derives from `random_state` (such as `bagging_seed` or `feature_fraction_seed`) in `lgb_params` raises an error when the config is built. So do keys LightGBM does not know (such as `num_leafs`), which LightGBM would ignore with a warning that GBQR silences, and an `lgb_params` that is not a dict
- SARIX calendar (holiday) effects: `SARIXModelConfig.calendar_holidays` (holiday specs such as `christmas`, `new_year`, `thanksgiving`, optionally shifted by whole weeks, e.g. `christmas-1`; default empty = off; specs that fall in the same week in any year, such as `new_year` and `christmas+1`, or `thanksgiving` and `christmas-4`, are rejected), `calendar_pooling` (required when `calendar_holidays` is non-empty; `UNSHARED`, `SHARED` or `PARTIAL`), `calendar_effect_sd_prior_scale` and `calendar_effect_mu_prior_scale` (default `None`: not passed, so SARIX's defaults apply; otherwise positive and finite, checked when the config is built). The effects are estimated inside SARIX and are multiplicative on the original scale; idmodels passes the week labels and the scale of `inc_trans_cs` (`input_power` 1/4 with the fourth-root transform, else 1; `input_center` = `inc_trans_center_factor`). Requires a SARIX version with calendar effects
- `idmodels.calendar_effects.calendar_labels()`: integer holiday labels for Saturday week-ending dates
- SARIX t-distributed innovations: `SARIXModelConfig.innovation_dist` (an `InnovationDistribution`: `NORMAL`, the default, or `T`; the strings `"normal"` and `"t"` are also accepted), `innovation_df_pooling` (required with `T`; `UNSHARED`, `SHARED` or `PARTIAL`) and `innovation_df_prior_scale` (default `None`: not passed, so SARIX's default applies; otherwise positive and finite, checked when the config is built). Requires a SARIX version with t innovations
- SARIX level-dependent innovation sd: `SARIXModelConfig.sigma_level` (default `False`), `sigma_level_pooling` (required with `sigma_level`; pools only the level coefficient across locations; `UNSHARED`, `SHARED` or `PARTIAL`), `sigma_level_prior_scale` and `sigma_level_offset_prior_scale` (default `None`: not passed, so SARIX's defaults apply). Each modeled variable's innovation sd (`inc_trans_cs` and any `x` covariates) then depends, through a fitted coefficient, on the variable's previous-week value relative to its mean for that location; see SARIX's docs for the form. `sigma_level` requires `d = D = 0` and `p > 0` or `P > 0`, checked when the config is built. Requires a SARIX version with `sigma_level`; sarix is pinned to the head of reichlab/sarix#19 (not yet merged)
- `SARIXModel.sarix_fit`, `fit_unique_ids` and `fit_wk_end_dates`: the last run's SARIX fit, for inspection
- `SARIXModelConfig.PARTIAL_POOLING_FIELDS`: the pooling fields that accept `PoolingStrategy.PARTIAL` (`intercept_pooling`, `calendar_pooling`, `innovation_df_pooling` and `sigma_level_pooling`)

### Changed
- GBQR's saved feature importances (`GBQRModelConfig.save_feat_importance`) are now LightGBM's `"gain"` (total loss reduction from splits on the feature) instead of its default `"split"` (number of splits on the feature). Forecasts are unchanged; importances saved before this change are not comparable with new ones
- SARIX raises an error before fitting if locations do not all have the same weeks or their rows are not contiguous, since the reshape into SARIX's batches would misalign them
- SARIX checks its posterior predictive draws before computing quantiles and samples. Forecasts above `SARIXModelConfig.draw_cap_multiple` (default 5, at least 1; `None` for no cap) times the location's largest value in the fit window, compared before the power transform, are capped at that value. It warns with each affected location's largest number of capped draws over the horizons and the quantile levels that may then be the cap, and raises if more than `max_capped_draw_share` (default 25%) of a location's draws are capped at any horizon. Draws with NaN or inf forecasts (with a cap, +inf is capped instead), as missing input data or `sigma_level`'s feedback can produce, are dropped for all locations, with a warning. It raises if more than `max_dropped_draw_share` (default 1%) of draws are dropped, if too few are left for `num_sample_forecasts`, or, when quantiles are requested, if fewer than `min_kept_draws_for_quantiles` (default 100) are left. SARIX itself only warns about NaN and inf, so these values could otherwise reach the output.

## [3.1.0] - 2026-12-15

### Added
- `PeakGBQRModelConfig.size_init` (default `"quantile"`, LightGBM's default): with `"median"`, the peak-size quantile regressions for levels above 0.5 boost from the median of z in each bag's training rows instead of from their own unconditional quantile. Training rows replay whole seasons, so the upper unconditional quantiles are dominated by early-season rows with large remaining growth; with `"quantile"` the upper peak-size quantiles stay several times the running maximum after the peak. Levels at or below 0.5 and the timing model are unchanged
- `PeakGBQRModelConfig.size_learning_rate` (default `None`): LightGBM learning rate (how much each successive tree adjusts the prediction; larger values move further from the starting point in a given number of trees) for the peak-size models only. Set it to any positive number (e.g. `0.1`) to give the peak-size models their own learning rate, or leave it as `None` to have them use the value of the existing `PeakGBQRModelConfig.learning_rate` setting (default `0.05`), as before. The peak-timing model always uses `learning_rate`

### Changed
- **Behavior change:** peak models' `run()` now applies `RunConfig.max_data_lag_weeks` (default `1`) the same way `IDModel.run()` has since 3.0.0: it raises if the newest current-season week with a value in the latest NHSN release, across the requested locations, is older than the week ending `ref_date` minus that many weeks. Individual locations behind that week get a warning and are forecast from their latest reported week, as before; locations with no current-season data are left to `drop_missing_locations`. `forecast()` (used for hindcasts) does not check. Peak runs that previously succeeded on a stale release now fail unless `max_data_lag_weeks=None`

## [3.0.0] - 2026-12-03

### Added
- Sample-format forecasts (`output_type == "sample"`), written alongside quantile rows: `RunConfig.num_sample_forecasts` sets the number of sample trajectories per location (default `0`, no samples)
- Sample `output_type_id`s are labeled `{unique_id}-{n}`, where `unique_id` is `agg_level` + `location` and `n` runs from 1 to `num_sample_forecasts` (e.g. `nationalUS-1`, `state25-100`, `hsa25-3`), so labels are unique across locations and agg levels
- `SARIXModel` sample output: posterior predictive draws are subsampled without replacement (seeded by `ref_date`), using the same draws for every location. `SARIXModel.run()` raises before loading data if `num_sample_forecasts` exceeds `num_samples * num_chains`
- Samples-only runs: `q_levels`/`q_labels` may be empty when `num_sample_forecasts > 0` (`RunConfig` rejects a run with neither, and `q_levels`/`q_labels` of different lengths)
- `IDModel.supports_sample_forecasts` (`True` for `SARIXModel`): `IDModel.run()` raises `NotImplementedError` before loading any data when `num_sample_forecasts > 0` for a model that doesn't support samples, such as `GBQRModel`
- Peak models (`PeakBaselineModel`, `PeakGBQRModel`) raise `NotImplementedError` (in `run()`, before loading data) when `num_sample_forecasts > 0`, since peak targets have no forecast horizons to form trajectories over
- `RunConfig.drop_incomplete_locations` (default `False`): drop, with a warning, locations missing a main-source value for the latest week. Dropped locations are missing from the output and recorded in `IDModel.dropped_unique_ids`
- `RunConfig.max_data_lag_weeks` (default `1`): `run()` raises an error if the latest main-source week with a non-NaN value is older than `ref_date` minus this many weeks, instead of silently forecasting from stale data with every horizon shifted by a week. `None` turns the check off. When set, `drop_incomplete_locations` compares each location against this expected week rather than the newest week in the data

- SARIX models with no autoregressive terms (`p=0`, `P=0`), e.g. a Fourier-only `SARIXFourierModelConfig`
- `SARIXModelConfig.include_intercept` (default `False`) and `intercept_pooling`, required when `include_intercept` is `True` and `None` otherwise. The intercept is on the modeled scale: a level with `d=0` and a drift with `d=1`. Without AR terms and with `d=0`, an intercept is needed for the forecasts to match the series' level
- `PoolingStrategy.UNSHARED` (separate parameters per location) and `PoolingStrategy.PARTIAL` (only for `intercept_pooling`: per-location intercepts shrunk toward a learned mean)

### Changed
- `IDModel._fit_and_predict` implementations now set `output_type` on each row (previously hardcoded to `"quantile"` in `_format_output`); sample rows carry a 0-based `sample_index` that `_format_output` turns into `output_type_id`
- The `ref_date`-based random seed helper moved from `gbqr.py` to `idmodels.utils.ref_date_seed(ref_date)`, shared by GBQR, SARIX, and the peak models
- **Behavior change:** because `max_data_lag_weeks` defaults to `1`, runs whose main-source data are older than `ref_date - 1 week` now raise an error instead of producing a forecast. Callers that intentionally run with a longer lag (e.g. backtests, or a holiday-week reporting delay) need `max_data_lag_weeks=None` or a larger value
- **Breaking**: `PoolingStrategy.NONE` (`"none"`) renamed to `PoolingStrategy.UNSHARED` (`"unshared"`), following sarix's rename. `"none"` now raises a `ValueError`
- Updated `sarix` to `03b063e` (adds no-AR models, intercepts, and the `'unshared'` pooling name)
- SARIX pooling fields now default to `PoolingStrategy.UNSHARED`. String values (e.g. `"shared"`) are converted to `PoolingStrategy`, and `PARTIAL` is rejected for anything other than `intercept_pooling`

## [2.2.0] - 2026-10-19

### Added
- Scenario Modeling Hub (SMH) trajectory data as a GBQR training source (`SourceType.SMH`, flu only), via iddata's `SMHDataSource`
- `GBQRModelConfig` fields for filtering SMH trajectories: `smh_model`, `smh_otid` (explicit output_type_ids), `smh_num_otid` (randomly sample this many ids within each round, location, and model), and `smh_otid_seed`
- When SMH is a source, GBQR's time-series features (lags, rolling means, Taylor features, and horizon targets) are grouped by `(source, location, season)`, so each SMH trajectory is featurized as its own series. In SMH runs this also applies to the other sources, so to measure SMH's effect, compare against a baseline that also groups by season. Runs without SMH keep the `(source, location)` grouping
- When `smh_num_otid` is set and `artifact_store_root` is configured, the sampled trajectory ids for the requested locations are saved under `UMass-{model_name}/smh_otid/`
- `IDModel._filter_sources_df()` hook for subclasses to filter the combined, loaded sources DataFrame
- `group_columns` parameter on `LagFeature`, `TaylorFeature`, and `HorizonTargetFeature` (default `["source", "location"]`)
- Warning when SMH is combined with `fit_locations_separately=True`, raised both when the config is created and at run time, since per-location fits never use SMH data
- `joblib` dependency
- `idmodels.peak`: direct models for the FluSight seasonal targets `peak week inc flu hosp` (pmf) and `peak inc flu hosp` (quantiles): `PeakBaselineModel` (conditional climatology) and `PeakGBQRModel` (LightGBM quantile regression + multiclass timing, bagged over seasons), configured with `PeakBaselineModelConfig` and `PeakGBQRModelConfig`
- Season-replay training set construction from NHSN, ILINet and FluSurvNet seasons (`idmodels.peak.series`)
- NHSN data-revision model (`idmodels.peak.revision`): block bootstrap of revision vectors estimated from NHSN vintages; peak forecasts propagate revision uncertainty by Monte Carlo so that past weeks that could be revised into the peak receive probability, and every peak-week probability is floored (`PeakModelConfig.pmf_floor`)
- Peak GBQR feature groups (`PeakGBQRModelConfig.size_feature_groups` / `timing_feature_groups`): core, synchrony and burden-to-date, and Christmas / New Year holiday-week features
- `PeakModelConfig.drop_missing_locations` (default `False`): peak forecasts raise an error when a requested location has no current-season NHSN data, unless this is set; peak models raise an error for diseases other than influenza
- `s3fs` is a direct dependency (used to list NHSN data vintages)

### Changed
- GBQR bag × quantile model fits now run in parallel with `joblib` (threads), with results still deterministic
- `RollingMeanFeature` now honors its `group_columns` argument (previously overridden), and its default is `["source", "location"]` to match the other features
- `IDModel._filter_locations()` matches requested states on the last two characters of `location`, restricted to state/national rows, so SMH's synthetic `syn-XX` locations are kept
- `GBQRModel` uses the same `ref_date`-based seed for SMH trajectory sampling (when `smh_otid_seed` is unset) as for bagging
- Updated `iddata` dependency to `6f55530`

### Fixed
- `GBQRModel` silently writing an empty submission CSV when the main source's latest week lagged another source's; the test set is now the main source's latest week
- `IDModel._raise_if_incomplete()` now also raises on an empty prediction set

## [2.1.0]

### Added
- `supplementary_sources` field on `GBQRModelConfig` for combining NHSN and NSSP as additional training data alongside `main_source`
- Tests covering `main_source` validation and `supplementary_sources` deduplication in `GBQRModel`/`SARIXModel._build_sources`

### Changed
- **Breaking**: `ModelConfig.sources` replaced by `ModelConfig.main_source` (a single `SourceType`); `main_source` determines output formatting (target name, unit conversion) while `GBQRModelConfig.supplementary_sources` lists any additional sources used only for model fitting
- `GBQRModel`/`SARIXModel` output formatting (`_build_transform`, `_invert_transform`, `_format_output`) now keyed off `main_source` instead of scanning `sources`

### Fixed
- `GBQRModel` producing duplicate forecast rows when NHSN and NSSP were both present as sources; test-set filtering in `_train_gbq_and_predict()` now scopes to `main_source` instead of `source.isin(["nhsn", "nssp"])`

## [2.0.0]

### Added
- `features.py` module with composable feature engineering classes: `Feature` (abstract base), `OneHotEncodingFeature`, `HolidayFeature`, `TaylorFeature`, `RollingMeanFeature`, `LagFeature`, `HorizonTargetFeature`, `LevelFeatureFilter`, `DirectionalWaveFeature`, `FeaturePipeline`
- `transforms.py` module with `Transform` (abstract base), `FourthRootTransform`, `IdentityTransform`, `CenterScaleTransform`, `ComposedTransform`, `SourceScaleTransform`
- `model.py` module with `IDModel` abstract base class shared by `GBQRModel` and `SARIXModel`
- `SourceType` exported from `idmodels` top-level (sourced from `iddata.enums`)
- Unit tests for `HolidayFeature`, `TaylorFeature`, `RollingMeanFeature`, `CenterScaleTransform`, `FeaturePipeline` edge cases, and `SourceScaleTransform`
- `tests/integration/conftest.py` with shared `make_run_config` pytest fixture, replacing duplicate `create_test_gbqr_run_config` and `create_test_sarix_run_config` helpers
- `ILINET_FLOOR`, `ILINET_SCALE`, `FLUSURVNET_FLOOR`, `FLUSURVNET_SCALE` constants in `constants.py`

### Changed
- **Breaking**: `DataSource` enum removed from `idmodels`; replace with `SourceType` from `iddata.enums`
- **Breaking**: `model_config.sources` now expects `list[SourceType]` instead of `list[DataSource]`
- **Breaking**: `preprocess.py` replaced by `features.py`; feature engineering is now class-based via `FeaturePipeline`
- **Breaking**: source-specific numeric pre-transforms moved from `iddata` `DataSource.load()` into `idmodels` `_build_transform()`: NHSN `+0.75**4`, ILINet `(+exp(-7))*4`, FluSurvNet `(+exp(-3))/2.5` are now applied and explicitly inverted in idmodels; predictions for ILINet and FluSurvNet now come out in original measurement units rather than a silently rescaled space
- **Breaking**: `FourthRootTransform` and `IdentityTransform` `additive_shift` parameter removed; source-specific shifts are now handled by `SourceScaleTransform`
- `_build_transform()` pipeline extended to `[SourceScaleTransform, power_transform, CenterScaleTransform]`
- `ADDITIVE_SHIFT` renamed to `NHSN_FLOOR` in `constants.py`
- `GBQRModel` and `SARIXModel` refactored to extend `IDModel` base class and use `FeaturePipeline`
- `Disease` and `SourceType` enums now sourced directly from `iddata.enums`
- Updated `iddata` dependency to latest commit
- Ruff isort config: pinned `idmodels` as `known-first-party` for consistent cross-environment linting

### Removed
- `DataSource` enum (use `SourceType` from `iddata.enums`)
- `preprocess.py` (superseded by `features.py`)

## [1.3.1]

### Changed
- **Breaking**: `SARIXRunConfig` and `GBQRRunConfig` removed; use `RunConfig` directly (was abstract but is now directly instantiable)
- **Breaking**: `num_warmup`, `num_samples`, `num_chains` moved from `SARIXRunConfig` to `SARIXModelConfig`
- **Breaking**: `save_feat_importance` moved from `GBQRRunConfig` to `GBQRModelConfig`

## [1.3.0]

### Added
- Concrete configuration dataclasses: `ModelConfig`, `RunConfig` (abstract bases), `SARIXModelConfig`, `SARIXRunConfig`, `GBQRModelConfig`, `GBQRRunConfig`
- `SARIXFourierModelConfig` dataclass with `fourier_K` and `fourier_pooling` fields
- Wave feature fields on `GBQRModelConfig` (`use_directional_waves`, `wave_directions`, etc.), disabled by default
- Enum types: `DataSource`, `Disease`, `PowerTransform`, `PoolingStrategy`
- Docstrings for `ModelConfig` and `RunConfig` base classes
- All config types exported from `idmodels.__init__`

### Changed
- **Breaking**: `model_config.sources` now expects `list[DataSource]` instead of `list[str]`
- **Breaking**: `model_config.power_transform` now expects `PowerTransform` instead of `str`
- **Breaking**: `model_config.disease` now expects `Disease` instead of `str`
- Source validation in `sarix.py` and `gbqr.py` uses `DataSource` enums and set operations instead of `np.isin` with string arrays
- All tests use concrete config dataclasses instead of `SimpleNamespace`
- Updated `directional_wave_features.md` examples to use config dataclasses

### Removed
- `SimpleNamespace` usage throughout tests and documentation
- `model_class` field from model configurations (implied by the dataclass type)
- `num_bags` from `GBQRRunConfig` test helper (it is a `GBQRModelConfig` field)
- `save_feat_importance` from `SARIXRunConfig` test helper (not a SARIX field)

## [1.1.0] - 2025-12-08

### Added
- Directional wave features for spatial-temporal disease modeling in GBQR
- Spatial utilities module (`spatial_utils.py`) with location centroids for US states
- State centroids data file (`state_centroids.csv`) with geographic coordinates for all 50 US states, DC, and territories
- Data directory README documenting available data files
- Haversine distance and bearing calculations for spatial analysis
- `create_directional_wave_features()` function in preprocessing pipeline
- Configuration options for directional wave features (disabled by default for backwards compatibility)
- Comprehensive test suite: 20 unit tests for spatial utilities, 14 for feature generation, 7 integration tests
- Documentation for directional wave features implementation

### Removed
- Optional "examples" dependencies (jupyter, matplotlib, plotly)

## [1.0.0] - 2025-11-24

### Added
- NSSP data source support for SARIX and GBQR models
- HSA (Hospital Service Area) level forecasting support
- State-level forecasting for NSSP data

### Changed
- **Breaking**: `run_config.locations` superseded by `run_config.states` and `run_config.hsas`
- NSSP predictions restricted to [0, 1] range for proportion data
- Updated test infrastructure with config creation helpers

## [0.1.0] - 2025-11-03

### Added
- Support for Fourier pooling option in SARIX models
- `SARIXFourierModel` as a proper subclass of `SARIXModel`
- `uv.lock` for reproducible builds
- Location filter option for models

### Changed
- Pinned sarix dependency to commit 35eea237 for stability
- Updated dependencies (iddata, sarix)
- Refactored `SARIXFourierModel` implementation as subclass

### Fixed
- SARIX `sigma_pooling='shared'` bug with multiple batches
- Import sorting issues (ruff compliance)
- Covariate ordering issue (#10)
- Test determinism across different operating systems
- Horizon handling for SARIX and GBQR models
- Missing value handling in input NHSN data

## [0.0.1] - 2024

### Added
- Initial package setup and structure
- SARIX model support for infectious disease forecasting
- GBQR (Gradient Boosted Quantile Regression) model
- COVID-19 disease support
- Integration tests for core models
- Basic model implementations sourced from flusion-experiments
- Pre-commit hooks with ruff linting
- Python 3.11+ support

### Changed
- Updated to latest iddata API

[Unreleased]: https://github.com/reichlab/idmodels/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/reichlab/idmodels/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/reichlab/idmodels/compare/v1.3.1...v2.0.0
[1.3.0]: https://github.com/reichlab/idmodels/compare/v1.1.0...v1.3.0
[1.1.0]: https://github.com/reichlab/idmodels/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/reichlab/idmodels/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/reichlab/idmodels/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/reichlab/idmodels/releases/tag/v0.0.1
