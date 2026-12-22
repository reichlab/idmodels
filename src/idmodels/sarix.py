import warnings

import numpy as np
import pandas as pd
from iddata.sources.nhsn import NHSNDataSource
from iddata.sources.nssp import NSSPDataSource
from sarix import sarix

from idmodels.calendar_effects import calendar_labels
from idmodels.config import (
    PowerTransform,
    RunConfig,
    SARIXFourierModelConfig,
    SARIXModelConfig,
    SourceType,
)
from idmodels.features import FeaturePipeline
from idmodels.model import IDModel
from idmodels.utils import ref_date_seed

# SARIXModelConfig fields passed to sarix.SARIX under the same name, for SARIX features that are set by the config
# alone. A field that is None is not passed, so that SARIX's default applies. Parameters that depend on the data are
# built by SARIXModel methods such as _calendar_sarix_params.
SARIX_CONFIG_PARAMS = ("calendar_pooling", "calendar_effect_sd_prior_scale", "calendar_effect_mu_prior_scale",
                       "innovation_dist", "innovation_df_pooling", "innovation_df_prior_scale",
                       "sigma_level", "sigma_level_pooling", "sigma_level_prior_scale",
                       "sigma_level_offset_prior_scale")


class SARIXModel(IDModel):
    """SARIX (Bayesian ARIMA with exogenous covariates) forecast model."""

    supports_sample_forecasts = True


    def __init__(self, model_config: SARIXModelConfig):
        # Narrow self.model_config from ModelConfig to SARIXModelConfig so that
        # type checkers resolve SARIXModelConfig-specific attributes in this class.
        super().__init__(model_config)
        self.model_config: SARIXModelConfig = model_config
        # set by the last run(), for inspecting fits (e.g. posterior samples of calendar effects):
        # the fitted sarix.SARIX object, the unique_ids in batch order and the training weeks' end dates
        self.sarix_fit: sarix.SARIX | None = None
        self.fit_unique_ids: list[str] = []
        self.fit_wk_end_dates: pd.DatetimeIndex | None = None


    def _validate_run_config(self, run_config: RunConfig) -> None:
        # raise before loading data and fitting, rather than after the (slow) MCMC fit
        num_draws = self.model_config.num_samples * self.model_config.num_chains
        _raise_if_too_few_draws(num_draws, run_config.num_sample_forecasts)


    def _build_sources(self, run_config: RunConfig):
        sources_map = {SourceType.NHSN: NHSNDataSource(disease=run_config.disease),
                       SourceType.NSSP: NSSPDataSource(disease=run_config.disease)}
        if self.model_config.main_source not in sources_map:
            raise ValueError("SARIXModel only supports NHSN and NSSP as main source.")

        return [sources_map[self.model_config.main_source]]


    def _build_feature_pipeline(self, run_config: RunConfig) -> FeaturePipeline:
        return FeaturePipeline(features=[],
                               initial_feat_names=["inc_trans_cs"] + self.model_config.x)


    def _fit_and_predict(self, df: pd.DataFrame, feat_names: list[str], run_config: RunConfig) -> pd.DataFrame:
        """Fit SARIX and return quantile (and optionally sample) predictions in long format (inc_trans_cs space)."""
        xy_colnames = self.model_config.x + ["inc_trans_cs"]

        # missing values are interpolated when possible
        df = _interpolate_by_location(df.query("wk_end_date >= '2022-10-01'"), xy_colnames)
        # checks that the reshape aligns weeks across locations, before the (slow) fit
        wk_end_dates = _batch_wk_end_dates(df)
        batched_xy = df[xy_colnames].values.reshape(
            len(df["unique_id"].unique()), -1, len(xy_colnames))

        sarix_fit = sarix.SARIX(xy=batched_xy,
                                p=self.model_config.p,
                                d=self.model_config.d,
                                P=self.model_config.P,
                                D=self.model_config.D,
                                season_period=self.model_config.season_period,
                                transform="none",  # transformations are handled outside of SARIX
                                theta_pooling=self.model_config.theta_pooling,
                                sigma_pooling=self.model_config.sigma_pooling,
                                include_intercept=self.model_config.include_intercept,
                                intercept_pooling=self.model_config.intercept_pooling,
                                forecast_horizon=run_config.max_horizon,
                                num_warmup=self.model_config.num_warmup,
                                num_samples=self.model_config.num_samples,
                                num_chains=self.model_config.num_chains,
                                **self._config_sarix_params(),
                                **self._calendar_sarix_params(df, wk_end_dates, run_config),
                                **self._get_extra_sarix_params(df, run_config))
        self.sarix_fit = sarix_fit
        self.fit_unique_ids = list(df["unique_id"].unique())
        self.fit_wk_end_dates = wk_end_dates

        # posterior predictive draws, shape (num_samples * num_chains, n_locations, max_horizon)
        draws = np.asarray(sarix_fit.predictions[..., :, :, 0])
        df_data_last_obs = df.groupby(["unique_id", "agg_level"]).tail(1)
        unique_ids = df_data_last_obs["unique_id"].values
        cfg = self.model_config
        # SARIX only warns about non-finite paths (e.g. from sigma_level's feedback); NaN, inf and runaway paths must
        # not reach the quantiles or samples
        cap = None
        if cfg.draw_cap_multiple is not None:
            power, center = self._target_power_and_center(df)
            max_obs = df.groupby("unique_id", sort=False)["inc_trans_cs"].max().to_numpy()
            cap = _draw_cap(max_obs, center, power, cfg.draw_cap_multiple)
        draws = _drop_bad_draws(draws, unique_ids, run_config.num_sample_forecasts,
                                quantiles=bool(run_config.q_levels), max_share=cfg.max_dropped_draw_share,
                                min_draws_for_quantiles=cfg.min_kept_draws_for_quantiles, sigma_level=cfg.sigma_level,
                                keep_pos_inf=cap is not None)
        if cap is not None:
            draws = _cap_draws(draws, unique_ids, cap, cfg.draw_cap_multiple, q_levels=run_config.q_levels,
                               max_share=cfg.max_capped_draw_share, sigma_level=cfg.sigma_level)

        # quantile and/or sample blocks; RunConfig.validate() ensures at least one is requested
        blocks = []
        if run_config.q_levels:
            pred_qs = _np_percentile(
                draws,
                np.array(run_config.q_levels) * 100,
                axis=0,
            )
            blocks.append(pd.concat(
                [
                    pd.DataFrame(pred_qs[i, :, :])
                    .set_axis(df_data_last_obs["unique_id"], axis="index")
                    .set_axis(np.arange(1, run_config.max_horizon + 1), axis="columns")
                    .assign(output_type_id=q_label)
                    for i, q_label in enumerate(run_config.q_labels)
                ]
            ).reset_index()
                .melt(["unique_id", "output_type_id"], var_name="horizon")
                .assign(output_type="quantile")
                .merge(df_data_last_obs, on="unique_id", how="left"))

        if run_config.num_sample_forecasts > 0:
            draw_inds = _select_draw_indices(draws.shape[0], run_config.num_sample_forecasts,
                                             ref_date_seed(run_config.ref_date))
            blocks.append(_draws_to_samples_df(draws, df_data_last_obs["unique_id"].values, draw_inds)
                          .assign(output_type="sample")
                          .merge(df_data_last_obs, on="unique_id", how="left"))

        # value is already in inc_trans_cs space (SARIX predicts inc_trans_cs directly)
        return pd.concat(blocks, ignore_index=True)


    def _config_sarix_params(self) -> dict:
        """
        SARIX constructor parameters taken from model_config fields of the same name, as listed in
        SARIX_CONFIG_PARAMS. Fields that are None are left out, so that SARIX's own defaults apply.
        """
        values = {name: getattr(self.model_config, name) for name in SARIX_CONFIG_PARAMS}
        return {name: value for name, value in values.items() if value is not None}


    def _calendar_sarix_params(self, df: pd.DataFrame, wk_end_dates: pd.DatetimeIndex,
                               run_config: RunConfig) -> dict:
        """
        SARIX constructor parameters for calendar effects that depend on the data: {} when
        model_config.calendar_holidays is empty. wk_end_dates are the training weeks' end dates, from
        _batch_wk_end_dates(df).
        """
        cfg = self.model_config
        if not cfg.calendar_holidays:
            return {}

        # labels for the training weeks followed by the forecast weeks, shared across locations;
        # only the target (last column of xy) gets calendar effects
        fcast_dates = wk_end_dates[-1] + pd.to_timedelta(7 * np.arange(1, run_config.max_horizon + 1), unit="D")
        target_labels = calendar_labels(wk_end_dates.append(fcast_dates), cfg.calendar_holidays)
        labels = np.zeros((len(target_labels), len(cfg.x) + 1), dtype=int)
        labels[:, -1] = target_labels

        # tell SARIX the power and center of inc_trans_cs (see _target_power_and_center) so that calendar effects act
        # as multipliers on u
        power, center = self._target_power_and_center(df)
        input_center = np.full((len(center), len(cfg.x) + 1), np.nan)  # x columns have no calendar effects
        input_center[:, -1] = center

        return {"calendar_labels": labels, "input_power": power, "input_center": input_center}


    def _target_power_and_center(self, df: pd.DataFrame) -> tuple[float, np.ndarray]:
        """
        The power and per-location center of xy's target: inc_trans_cs = a * u**power - center for a positive u on
        the original scale (incidence plus floors/offsets) and a = 1 / (scale_factor + 0.01) > 0, with center and a
        constant within each location. center is in the batch order of xy.
        """
        power = 0.25 if self.model_config.power_transform == PowerTransform.FOURTH_ROOT else 1.0
        center = df.groupby("unique_id", sort=False)["inc_trans_center_factor"].agg(["min", "max"])
        if not np.allclose(center["min"], center["max"]):
            raise ValueError("inc_trans_center_factor is not constant within each location")
        return power, center["min"].to_numpy()


    def _get_extra_sarix_params(self, df: pd.DataFrame, run_config: RunConfig) -> dict:
        """Hook for subclass-specific SARIX constructor parameters. Returns {} by default."""
        return {}


class SARIXFourierModel(SARIXModel):
    """Extends SARIXModel with Fourier seasonality terms."""


    def __init__(self, model_config: SARIXFourierModelConfig):
        if not isinstance(model_config, SARIXFourierModelConfig):
            raise TypeError(f"SARIXFourierModel requires a SARIXFourierModelConfig, got {type(model_config).__name__}")

        super().__init__(model_config)
        # Narrow self.model_config from SARIXModelConfig to SARIXFourierModelConfig so
        # that type checkers resolve fourier-specific attributes in this subclass.
        self.model_config: SARIXFourierModelConfig = model_config


    def _get_extra_sarix_params(self, df: pd.DataFrame, run_config: RunConfig) -> dict:
        # Extract day-of-year from dates for Fourier features
        # Take the first location's dates (same for all locations after reshaping)
        day_of_year = (
            df.groupby("location")["wk_end_date"]
            .apply(lambda x: x.dt.dayofyear.values)
            .iloc[0]
        )
        return {"day_of_year": day_of_year,
                "fourier_K": self.model_config.fourier_K,
                "fourier_pooling": self.model_config.fourier_pooling}


def _batch_wk_end_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Week-ending dates of the time points of SARIX's xy, which is df reshaped to (unique_id, time, variable): the
    dates of the first unique_id's rows, checked to be the same for every unique_id, with each unique_id's rows
    contiguous in df.
    """
    if (df["unique_id"] != df["unique_id"].shift()).sum() != df["unique_id"].nunique():
        raise ValueError("each location's rows must be contiguous in df, so that they can be reshaped into xy")
    dates_by_id = df.groupby("unique_id", sort=False)["wk_end_date"].apply(lambda x: tuple(pd.to_datetime(x)))
    if dates_by_id.nunique() != 1:
        raise ValueError("locations do not all have the same weeks, so their dates cannot be aligned in xy")
    return pd.DatetimeIndex(dates_by_id.iloc[0])


def _np_percentile(predictions, q_levels, axis):
    """Helper to ease patching from unit tests."""
    return np.percentile(predictions, q_levels, axis)


def _select_draw_indices(num_draws: int, num_sample_forecasts: int, seed: int) -> np.ndarray:
    """
    Choose which posterior predictive draws to output as samples, without replacement. Chosen once
    for all locations, so sample k in every location comes from the same posterior draw.
    """
    _raise_if_too_few_draws(num_draws, num_sample_forecasts)
    return np.random.default_rng(seed=seed).choice(num_draws, size=num_sample_forecasts, replace=False)


def _draw_cap(max_obs: np.ndarray, center: np.ndarray, power: float, multiple: float) -> np.ndarray:
    """
    Per-location cap, on the scale of inc_trans_cs, at multiple times the location's largest observed value max_obs,
    compared on the scale of u in inc_trans_cs = a * u**power - center (see SARIXModel._target_power_and_center).
    max_obs and center are per location. The scale a cancels:
    u > multiple * u_max exactly when inc_trans_cs + center > multiple**power * (max_obs + center).
    """
    return multiple**power * (max_obs + center) - center


def _percent(share: float) -> str:
    """A share as a percentage, without rounding small shares to 0%."""
    return f"{share * 100:g}%"


def _fit_check_advice(sigma_level: bool) -> str:
    advice = "Check the input data for missing or extreme values and the fit (divergences, convergence)."
    if sigma_level:
        advice += (" The feedback of the level-dependent innovation sd (sigma_level) can also cause this; a shorter "
                   "forecast horizon may help.")
    return advice


def _drop_bad_draws(draws: np.ndarray, unique_ids: np.ndarray, num_sample_forecasts: int, *, quantiles: bool,
                    max_share: float, min_draws_for_quantiles: int, sigma_level: bool,
                    keep_pos_inf: bool = False) -> np.ndarray:
    """
    Drop the posterior predictive draws (first axis of draws, shape (num_draws, n_locations, max_horizon)) that, for
    any location and horizon, are NaN or inf, with a warning. With keep_pos_inf, +inf is kept, for _cap_draws to cap.
    A draw is dropped for every location, so samples keep using the same draws across locations. If any draws are
    dropped, raises if more than max_share of them are, if fewer are left than num_sample_forecasts, or, when
    quantiles are requested, if fewer than min_draws_for_quantiles are left. sigma_level says whether the model has a
    level-dependent innovation sd, a possible cause.
    """
    bad_cells = ~np.isfinite(draws)
    if keep_pos_inf:
        bad_cells &= ~np.isposinf(draws)
    bad = bad_cells.any(axis=(1, 2))
    if not bad.any():
        return draws
    n_bad, n_draws = int(bad.sum()), len(bad)
    n_kept = n_draws - n_bad
    bad_ids = unique_ids[bad_cells.any(axis=(0, 2))]
    msg = (f"{n_bad} of {n_draws} SARIX posterior predictive draws have NaN or inf forecasts (in "
           f"{', '.join(map(str, bad_ids))}). {_fit_check_advice(sigma_level)}")
    if n_bad > max_share * n_draws:
        raise ValueError(f"{msg} That is more than the {_percent(max_share)} that may be dropped.")
    if n_kept < num_sample_forecasts:
        raise ValueError(f"{msg} The {n_kept} remaining draws are fewer than num_sample_forecasts "
                         f"({num_sample_forecasts}).")
    if quantiles and n_kept < min_draws_for_quantiles:
        raise ValueError(f"{msg} The {n_kept} remaining draws are too few to compute quantiles from (at least "
                         f"{min_draws_for_quantiles} are needed).")
    warnings.warn(f"{msg} Dropping them for all locations: quantiles and samples come from the "
                  f"{n_kept} remaining draws.", stacklevel=2)
    return draws[~bad]


def _cap_draws(draws: np.ndarray, unique_ids: np.ndarray, cap: np.ndarray, multiple: float, *,
               q_levels: list[float], max_share: float, sigma_level: bool) -> np.ndarray:
    """
    Cap the posterior predictive draws (shape (num_draws, n_locations, max_horizon), with no NaN) at the per-location
    cap from _draw_cap with the given multiple. If any are capped, warns with each affected location's largest number
    of capped draws over the horizons, and the requested quantile levels (q_levels) that may then be the cap itself.
    Raises instead if, for any location and horizon, more than max_share of the draws are capped. sigma_level says
    whether the model has a level-dependent innovation sd, a possible cause.
    """
    above = draws > cap[None, :, None]
    if not above.any():
        return draws
    n_draws = draws.shape[0]
    counts = above.sum(axis=0)  # (n_locations, max_horizon)
    shares = counts / n_draws
    parts = []
    for i in np.flatnonzero(counts.max(axis=1) > 0):
        h = int(counts[i].argmax())
        part = f"{unique_ids[i]}: {counts[i, h]} of {n_draws} at horizon {h + 1}"
        at_cap = [q for q in q_levels if q > 1 - shares[i, h]]
        if at_cap:
            part += f", so quantiles {', '.join(f'{q:g}' for q in at_cap)} may be the cap"
        parts.append(part)
    msg = (f"Capped SARIX posterior predictive draws at {multiple:g} times the location's largest value in the fit "
           f"window, compared before the power transform. Largest number of draws capped at any horizon: "
           f"{'; '.join(parts)}.")
    if shares.max() > max_share:
        raise ValueError(f"{msg} That is more than the {_percent(max_share)} of draws that may be capped for a "
                         f"location and horizon. {_fit_check_advice(sigma_level)}")
    warnings.warn(f"{msg} The cap can hide a bad fit. {_fit_check_advice(sigma_level)}", stacklevel=2)
    return np.minimum(draws, cap[None, :, None])


def _raise_if_too_few_draws(num_draws: int, num_sample_forecasts: int) -> None:
    if num_sample_forecasts > num_draws:
        raise ValueError(f"num_sample_forecasts ({num_sample_forecasts}) exceeds the {num_draws} available SARIX "
                         f"posterior draws (num_samples * num_chains).")


def _draws_to_samples_df(draws: np.ndarray, unique_ids: np.ndarray, draw_inds: np.ndarray) -> pd.DataFrame:
    """
    Reshape the selected draws (draws has shape (num_draws, n_locations, max_horizon), with locations in
    unique_ids order) into long format with columns unique_id, horizon (1-based), sample_index, value.
    sample_index is the 0-based position of each draw in draw_inds.
    """
    sampled = draws[draw_inds]
    n_samples, n_locations, max_horizon = sampled.shape
    return pd.DataFrame({
        "unique_id": np.tile(np.repeat(unique_ids, max_horizon), n_samples),
        "horizon": np.tile(np.arange(1, max_horizon + 1), n_samples * n_locations),
        "sample_index": np.repeat(np.arange(n_samples), n_locations * max_horizon),
        "value": sampled.reshape(-1),
    })


def _interpolate_by_location(df: pd.DataFrame, xy_colnames: list[str]) -> pd.DataFrame:
    """Interpolate missing values per location.

    Interpolating across the concatenated frame directly would blend values across location
    boundaries (a single-row gap at the end of one location's block would be filled from the
    next location's first row). limit_area="inside" leaves a genuine trailing gap (e.g. missing
    population for the latest week) as NaN rather than forward-filling it, so it can still be
    caught downstream instead of silently propagating a fabricated value.
    """
    df = df.copy()
    df[xy_colnames] = df.groupby("unique_id")[xy_colnames].transform(
        lambda g: g.interpolate(limit_area="inside")
    )
    return df
