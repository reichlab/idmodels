import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from iddata.enums import Disease

import idmodels.gbqr as gbqr_module
from idmodels.config import GBQRModelConfig, PowerTransform, RunConfig, SourceType
from idmodels.gbqr import GBQRModel


def _config(**kwargs):
    return GBQRModelConfig(model_name="gbqr_test", main_source=SourceType.NHSN, fit_locations_separately=False,
                           power_transform=PowerTransform.FOURTH_ROOT, num_bags=2, **kwargs)


def _fit(model_config, monkeypatch):
    """Run GBQR's bagged quantile fits on a small synthetic frame, recording each LGBMRegressor's arguments."""
    seen = []

    class Recording(gbqr_module.lgb.LGBMRegressor):
        def __init__(self, **kwargs):
            seen.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(gbqr_module.lgb, "LGBMRegressor", Recording)
    rng = np.random.default_rng(1)
    n = 200
    df_train = pd.DataFrame({"season": np.repeat([f"s{k}" for k in range(4)], n // 4)})
    x_train = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y_train = pd.Series(x_train["x1"] + rng.normal(size=n))
    run_config = RunConfig(disease=Disease.FLU, ref_date=datetime.date(2024, 1, 6), output_root=Path("."),
                           artifact_store_root=None, max_horizon=1, states=["US"], hsas=[], q_levels=[0.1, 0.5, 0.9],
                           q_labels=["0.1", "0.5", "0.9"])
    preds = GBQRModel(model_config)._get_test_quantile_predictions(run_config, df_train, x_train, y_train,
                                                                    x_train.head(5))
    return preds, seen


def test_lgb_params_default_to_lightgbm_defaults(monkeypatch):
    _, seen = _fit(_config(), monkeypatch)
    assert len(seen) == 2 * 3  # bags x quantile levels
    assert all(set(kw) == {"verbosity", "objective", "alpha", "random_state", "n_jobs"} for kw in seen)


def test_lgb_params_reach_every_fit(monkeypatch):
    params = {"n_estimators": 7, "learning_rate": 0.05, "num_leaves": 5}
    preds, seen = _fit(_config(lgb_params=params), monkeypatch)
    assert len(seen) == 2 * 3
    assert all(kw.items() >= params.items() for kw in seen)
    assert sorted(kw["alpha"] for kw in seen) == [0.1, 0.1, 0.5, 0.5, 0.9, 0.9]
    assert preds.shape == (5, 3)


@pytest.mark.parametrize("key", ["objective", "alpha", "random_state", "n_jobs", "verbosity"])
def test_lgb_params_may_not_override_gbqr_settings(key):
    with pytest.raises(ValueError, match="lgb_params may not set"):
        _config(lgb_params={key: 1})
