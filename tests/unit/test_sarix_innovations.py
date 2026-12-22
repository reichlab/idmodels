import datetime
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from idmodels.config import (
    InnovationDistribution,
    PoolingStrategy,
    PowerTransform,
    RunConfig,
    SARIXFourierModelConfig,
    SARIXModelConfig,
    SourceType,
)
from idmodels.sarix import SARIXFourierModel, SARIXModel


def _config(config_class=SARIXModelConfig, **kwargs):
    return config_class(model_name="test", main_source=SourceType.NHSN, fit_locations_separately=False,
                        power_transform=PowerTransform.FOURTH_ROOT, **{"p": 1, **kwargs})


def _run_config(**kwargs):
    return RunConfig(disease=None, ref_date=datetime.date(2023, 12, 23), output_root=None, artifact_store_root=None,
                     max_horizon=4, states=["US"], hsas=[], q_levels=[0.5], q_labels=["0.5"], **kwargs)


def _df():
    dates = pd.date_range("2023-11-04", "2023-12-16", freq="W-SAT")
    return pd.concat([
        pd.DataFrame({"unique_id": uid, "location": uid[-2:], "wk_end_date": dates, "inc_trans_cs": 0.0,
                      "inc_trans_center_factor": c, "agg_level": "state"})
        for uid, c in [("stateUS", 0.7), ("state01", 0.4)]
    ], ignore_index=True)


def _fake_sarix(**kwargs):
    xy = kwargs["xy"]
    return SimpleNamespace(predictions=np.zeros((5, xy.shape[0], kwargs["forecast_horizon"], xy.shape[-1])))


def test_config_validation():
    with pytest.raises(ValueError, match="innovation_dist must be"):
        _config(innovation_dist="cauchy")
    with pytest.raises(ValueError, match="innovation_df_pooling must be specified"):
        _config(innovation_dist=InnovationDistribution.T)
    with pytest.raises(ValueError, match="should not be specified"):
        _config(innovation_df_pooling=PoolingStrategy.SHARED)


def test_config_sarix_params_normal():
    params = SARIXModel(_config())._config_sarix_params()
    assert params["innovation_dist"] is InnovationDistribution.NORMAL
    assert "innovation_df_pooling" not in params


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_config_rejects_bad_innovation_df_prior_scale(value):
    with pytest.raises(ValueError, match="innovation_df_prior_scale must be positive and finite"):
        _config(innovation_dist=InnovationDistribution.T, innovation_df_pooling=PoolingStrategy.SHARED,
                innovation_df_prior_scale=value)


def test_config_converts_innovation_dist_string_to_enum():
    cfg = _config(innovation_dist="t", innovation_df_pooling=PoolingStrategy.SHARED)
    assert cfg.innovation_dist is InnovationDistribution.T


@pytest.mark.parametrize("pooling, expected", [
    (PoolingStrategy.UNSHARED, "unshared"),
    (PoolingStrategy.SHARED, "shared"),
    (PoolingStrategy.PARTIAL, "partial"),
])
def test_config_sarix_params_t(pooling, expected):
    model = SARIXModel(_config(innovation_dist=InnovationDistribution.T, innovation_df_pooling=pooling,
                               innovation_df_prior_scale=5.0))
    params = model._config_sarix_params()
    assert {k: v for k, v in params.items() if k.startswith("innovation")} == {
        "innovation_dist": "t", "innovation_df_pooling": expected, "innovation_df_prior_scale": 5.0}


def test_fit_and_predict_passes_t_with_calendar_and_fourier_params():
    """The Fourier model passes the innovation, calendar and Fourier parameters together."""
    cfg = _config(SARIXFourierModelConfig, fourier_K=2, fourier_pooling=PoolingStrategy.SHARED,
                  calendar_holidays=["christmas"], calendar_pooling=PoolingStrategy.SHARED,
                  innovation_dist=InnovationDistribution.T, innovation_df_pooling=PoolingStrategy.PARTIAL)
    with patch("idmodels.sarix.sarix.SARIX", side_effect=_fake_sarix) as m:
        SARIXFourierModel(cfg)._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    kw = m.call_args.kwargs
    assert kw["innovation_dist"] is InnovationDistribution.T
    assert kw["innovation_df_pooling"] == "partial"
    assert "innovation_df_prior_scale" not in kw  # None: SARIX's default applies
    assert kw["calendar_pooling"] == "shared" and kw["calendar_labels"].shape == (11, 1)
    assert kw["fourier_K"] == 2


def test_fit_and_predict_normal_passes_no_df_pooling():
    with patch("idmodels.sarix.sarix.SARIX", side_effect=_fake_sarix) as m:
        SARIXModel(_config())._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    assert m.call_args.kwargs["innovation_dist"] is InnovationDistribution.NORMAL
    assert "innovation_df_pooling" not in m.call_args.kwargs


def test_sigma_level_config_validation():
    with pytest.raises(ValueError, match="sigma_level_pooling must be specified"):
        _config(sigma_level=True)
    with pytest.raises(ValueError, match="sigma_level_pooling should not be specified"):
        _config(sigma_level_pooling=PoolingStrategy.SHARED)
    with pytest.raises(ValueError, match="sigma_level must be True or False, got 'false'"):
        _config(sigma_level="false", sigma_level_pooling=PoolingStrategy.SHARED)


@pytest.mark.parametrize("kwargs, match", [
    ({"d": 1}, "requires d = 0 and D = 0"),
    ({"D": 1}, "requires d = 0 and D = 0"),
    ({"p": 0}, "at least one autoregressive lag"),
    ({"sigma_level_prior_scale": 0.0}, "sigma_level_prior_scale must be positive"),
    ({"sigma_level_prior_scale": float("nan")}, "sigma_level_prior_scale must be positive"),
    ({"sigma_level_offset_prior_scale": 0.0}, "sigma_level_offset_prior_scale must be positive"),
    ({"sigma_level_offset_prior_scale": float("inf")}, "sigma_level_offset_prior_scale must be positive"),
])
def test_sigma_level_config_rejects_what_sarix_rejects(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _config(**{"sigma_level": True, "sigma_level_pooling": PoolingStrategy.SHARED, **kwargs})


def test_sigma_level_config_accepts_seasonal_lag_only():
    _config(sigma_level=True, sigma_level_pooling=PoolingStrategy.SHARED, p=0, P=1)


@pytest.mark.parametrize("pooling, expected", [
    (PoolingStrategy.UNSHARED, "unshared"),
    (PoolingStrategy.SHARED, "shared"),
    (PoolingStrategy.PARTIAL, "partial"),
])
def test_config_sarix_params_sigma_level(pooling, expected):
    model = SARIXModel(_config(sigma_level=True, sigma_level_pooling=pooling, sigma_level_prior_scale=2.0,
                               sigma_level_offset_prior_scale=3.0))
    params = model._config_sarix_params()
    assert {k: v for k, v in params.items() if k.startswith("sigma_level")} == {
        "sigma_level": True, "sigma_level_pooling": expected, "sigma_level_prior_scale": 2.0,
        "sigma_level_offset_prior_scale": 3.0}


def test_config_sarix_params_sigma_level_passes_only_prior_scales_that_are_set():
    model = SARIXModel(_config(sigma_level=True, sigma_level_pooling=PoolingStrategy.SHARED,
                               sigma_level_offset_prior_scale=3.0))
    params = model._config_sarix_params()
    assert {k: v for k, v in params.items() if k.startswith("sigma_level")} == {
        "sigma_level": True, "sigma_level_pooling": "shared", "sigma_level_offset_prior_scale": 3.0}


def test_fit_and_predict_passes_sigma_level_with_t_calendar_and_fourier_params():
    """The Fourier model passes the level-dependent sd, innovation, calendar and Fourier parameters together."""
    cfg = _config(SARIXFourierModelConfig, fourier_K=2, fourier_pooling=PoolingStrategy.SHARED,
                  calendar_holidays=["christmas"], calendar_pooling=PoolingStrategy.SHARED,
                  innovation_dist="t", innovation_df_pooling=PoolingStrategy.SHARED,
                  sigma_level=True, sigma_level_pooling=PoolingStrategy.SHARED)
    with patch("idmodels.sarix.sarix.SARIX", side_effect=_fake_sarix) as m:
        SARIXFourierModel(cfg)._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    kw = m.call_args.kwargs
    assert kw["sigma_level"] is True
    assert kw["sigma_level_pooling"] == "shared"
    # prior scales left as None are not passed, so SARIX's defaults apply
    assert "sigma_level_prior_scale" not in kw and "sigma_level_offset_prior_scale" not in kw
    assert kw["innovation_dist"] == "t"
    assert kw["calendar_pooling"] == "shared" and kw["calendar_labels"].shape == (11, 1)
    assert kw["fourier_K"] == 2


def test_fit_and_predict_default_passes_sigma_level_off():
    with patch("idmodels.sarix.sarix.SARIX", side_effect=_fake_sarix) as m:
        SARIXModel(_config())._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    kw = m.call_args.kwargs
    assert kw["sigma_level"] is False
    assert not any(k.startswith("sigma_level_") for k in kw)


def test_fit_and_predict_drops_non_finite_draws_before_quantiles():
    def fake(**kwargs):
        xy = kwargs["xy"]
        fit = SimpleNamespace(predictions=np.zeros((200, xy.shape[0], kwargs["forecast_horizon"], xy.shape[-1])))
        fit.predictions[0, 1, 3, 0] = np.inf  # one path of state01 blows up at the last horizon
        fit.predictions[1, 0, 2, 0] = np.nan
        return fit
    cfg = _config(sigma_level=True, sigma_level_pooling=PoolingStrategy.SHARED)
    # with the cap, +inf is capped and only the NaN draw is dropped
    with patch("idmodels.sarix.sarix.SARIX", side_effect=fake), pytest.warns(UserWarning, match="1 of 200"), \
            pytest.warns(UserWarning, match="Capped"):
        preds = SARIXModel(cfg)._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    assert np.isfinite(preds["value"]).all()
    # without the cap, both are dropped
    with patch("idmodels.sarix.sarix.SARIX", side_effect=fake), pytest.warns(UserWarning, match="2 of 200"):
        preds = SARIXModel(_config(draw_cap_multiple=None))._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    assert np.isfinite(preds["value"]).all()


def test_fit_and_predict_uses_configured_max_dropped_draw_share():
    def fake(**kwargs):
        xy = kwargs["xy"]
        fit = SimpleNamespace(predictions=np.zeros((200, xy.shape[0], kwargs["forecast_horizon"], xy.shape[-1])))
        fit.predictions[:4, 0, 0, 0] = np.nan  # 2%: above the default 1%
        return fit
    with patch("idmodels.sarix.sarix.SARIX", side_effect=fake), pytest.raises(ValueError, match="more than the 1%"):
        SARIXModel(_config())._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    with patch("idmodels.sarix.sarix.SARIX", side_effect=fake), pytest.warns(UserWarning, match="4 of 200"):
        SARIXModel(_config(max_dropped_draw_share=0.05))._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())


def _fake_with_runaway_draw(**kwargs):
    xy = kwargs["xy"]
    fit = SimpleNamespace(predictions=np.zeros((200, xy.shape[0], kwargs["forecast_horizon"], xy.shape[-1])))
    fit.predictions[0, 1, 3, 0] = 1e6  # finite but far above state01's largest value
    return fit


def test_fit_and_predict_caps_runaway_draws():
    with patch("idmodels.sarix.sarix.SARIX", side_effect=_fake_with_runaway_draw), \
            pytest.warns(UserWarning, match=r"Capped .* at 5 times .* state01: 1 of 200 at horizon 4"):
        preds = SARIXModel(_config())._fit_and_predict(_df(), ["inc_trans_cs"], _run_config(num_sample_forecasts=200))
    assert preds["value"].max() < 1e6


def test_fit_and_predict_uses_configured_max_capped_draw_share():
    with patch("idmodels.sarix.sarix.SARIX", side_effect=_fake_with_runaway_draw), \
            pytest.raises(ValueError, match="more than the 0.1% of draws that may be capped"):
        SARIXModel(_config(max_capped_draw_share=0.001))._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())


def test_fit_and_predict_keeps_large_draws_without_multiple(recwarn):
    with patch("idmodels.sarix.sarix.SARIX", side_effect=_fake_with_runaway_draw):
        preds = SARIXModel(_config(draw_cap_multiple=None))._fit_and_predict(
            _df(), ["inc_trans_cs"], _run_config(num_sample_forecasts=200))
    assert preds["value"].max() == 1e6
    assert not [w for w in recwarn.list if "Capped" in str(w.message)]
