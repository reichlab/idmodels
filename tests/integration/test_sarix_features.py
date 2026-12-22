"""
Small fits with the real sarix.SARIX, to check that the parameters idmodels passes for optional SARIX features are
accepted and used. The unit tests replace sarix.SARIX with a fake that accepts any argument.
"""
import datetime

import numpy as np
import pandas as pd
import pytest

from idmodels.config import (
    InnovationDistribution,
    PoolingStrategy,
    PowerTransform,
    RunConfig,
    SARIXModelConfig,
    SourceType,
)
from idmodels.sarix import SARIXModel


def _config(**kwargs):
    return SARIXModelConfig(model_name="test", main_source=SourceType.NHSN, fit_locations_separately=False,
                            power_transform=PowerTransform.FOURTH_ROOT, p=1, num_warmup=50, num_samples=100,
                            **kwargs)


def _run_config():
    return RunConfig(disease=None, ref_date=datetime.date(2024, 1, 6), output_root=None, artifact_store_root=None,
                     max_horizon=3, states=["US"], hsas=[], q_levels=[0.1, 0.5, 0.9], q_labels=["0.1", "0.5", "0.9"])


def _df():
    """
    Two locations with a seasonal series, two seasons of weekly data up to 2023-12-30. inc_trans_cs stays above
    -inc_trans_center_factor, as it does for a positive series on the original scale.
    """
    dates = pd.date_range("2022-10-01", "2023-12-30", freq="W-SAT")
    rng = np.random.default_rng(1)
    t = np.arange(len(dates))
    return pd.concat([
        pd.DataFrame({"unique_id": uid, "location": uid[-2:], "agg_level": "state", "wk_end_date": dates,
                      "inc_trans_cs": 0.5 + 0.3 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 0.05, len(t)),
                      "inc_trans_center_factor": c})
        for uid, c in [("stateUS", 0.7), ("state01", 0.4)]
    ], ignore_index=True)


@pytest.fixture(scope="module")
def calendar_fit():
    model = SARIXModel(_config(calendar_holidays=["christmas", "new_year"], calendar_pooling=PoolingStrategy.SHARED,
                               calendar_effect_sd_prior_scale=0.5))
    preds = model._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    return model, preds


def test_real_sarix_fit_with_calendar_effects(calendar_fit):
    model, preds = calendar_fit
    assert np.isfinite(preds["value"]).all()
    assert len(preds) == 2 * 3 * 3  # locations x horizons x quantile levels
    # one effect per holiday label: christmas and new_year
    assert model.sarix_fit.samples["calendar_effect"].shape[-1] == 2
    assert model.sarix_fit.calendar_effect_sd_prior_scale == 0.5


def test_real_sarix_fit_with_t_innovations():
    model = SARIXModel(_config(innovation_dist=InnovationDistribution.T, innovation_df_pooling=PoolingStrategy.SHARED,
                               innovation_df_prior_scale=5.0))
    preds = model._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    assert np.isfinite(preds["value"]).all()
    assert model.sarix_fit.innovation_dist == "t"
    assert model.sarix_fit.innovation_df_prior_scale == 5.0
    assert "innovation_df_excess" in model.sarix_fit.samples


def test_real_sarix_fit_with_sigma_level():
    model = SARIXModel(_config(sigma_level=True, sigma_level_pooling=PoolingStrategy.SHARED,
                               sigma_level_offset_prior_scale=1.5))
    preds = model._fit_and_predict(_df(), ["inc_trans_cs"], _run_config())
    assert np.isfinite(preds["value"]).all()
    assert model.sarix_fit.sigma_level
    assert model.sarix_fit.sigma_level_offset_prior_scale == 1.5
    assert "sigma_level_offset" in model.sarix_fit.samples
