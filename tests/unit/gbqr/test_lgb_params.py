import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from iddata.enums import Disease

import idmodels.gbqr as gbqr_module
from idmodels.config import GBQR_RESERVED_LGB_PARAMS, GBQRModelConfig, PowerTransform, RunConfig, SourceType
from idmodels.gbqr import GBQRModel


def _config(**kwargs):
    return GBQRModelConfig(model_name="gbqr_test", main_source=SourceType.NHSN, fit_locations_separately=False,
                           power_transform=PowerTransform.FOURTH_ROOT, num_bags=2, **kwargs)


def _fit(model_config, monkeypatch):
    """Run GBQR's bagged quantile fits on a small synthetic frame, recording each LGBMRegressor's arguments."""
    seen = []

    real_regressor = gbqr_module.lgb.LGBMRegressor

    # a function, not a subclass: a subclass's __init__(**kwargs) hides the argument names that LightGBM 4.5's
    # get_params() reads from the constructor's signature
    def recording(**kwargs):
        seen.append(kwargs)
        return real_regressor(**kwargs)

    monkeypatch.setattr(gbqr_module.lgb, "LGBMRegressor", recording)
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
    assert all(set(kw) == {"verbosity", "objective", "alpha", "random_state", "n_jobs", "importance_type"}
               for kw in seen)
    assert all(kw["importance_type"] == "gain" for kw in seen)


def test_lgb_params_reach_every_fit(monkeypatch):
    params = {"n_estimators": 7, "learning_rate": 0.05, "num_leaves": 5}
    preds, seen = _fit(_config(lgb_params=params), monkeypatch)
    assert len(seen) == 2 * 3
    assert all(kw.items() >= params.items() for kw in seen)
    assert sorted(kw["alpha"] for kw in seen) == [0.1, 0.1, 0.5, 0.5, 0.9, 0.9]
    assert preds.shape == (5, 3)


@pytest.mark.parametrize("key", [
    "objective", "objective_type", "app", "application", "loss",
    "alpha",
    "random_state", "seed", "random_seed",
    "data_random_seed", "data_seed", "bagging_seed", "bagging_fraction_seed", "feature_fraction_seed", "extra_seed",
    "drop_seed", "objective_seed",
    "n_jobs", "num_threads", "num_thread", "nthread", "nthreads",
    "verbosity", "verbose",
    "importance_type",
])
def test_lgb_params_may_not_override_gbqr_settings(key):
    with pytest.raises(ValueError, match="lgb_params may not set"):
        _config(lgb_params={key: 1})


def test_reserved_params_cover_lightgbm_aliases():
    # an alias passed alongside GBQR's own argument takes precedence in LightGBM, so every alias of a setting GBQR
    # fixes must be reserved. Uses LightGBM's private alias table: if it moves, update this test, not the reserved set
    from lightgbm.basic import _ConfigAliases

    for param in ["objective", "alpha", "seed", "num_threads", "verbosity", "data_random_seed", "bagging_seed",
                  "feature_fraction_seed", "extra_seed", "drop_seed", "objective_seed"]:
        assert _ConfigAliases.get(param) <= GBQR_RESERVED_LGB_PARAMS, param


def test_lgb_params_rejects_unknown_keys():
    # LightGBM ignores an unknown key with a warning, which GBQR's verbosity=-1 hides
    with pytest.raises(ValueError, match=r"LightGBM does not know: \['num_leafs'\]"):
        _config(lgb_params={"num_leafs": 5})


def test_lgb_params_accepts_sklearn_and_core_names():
    # LGBMRegressor's own argument names, LightGBM's parameter names and their aliases are all accepted
    _config(lgb_params={"max_depth": 7, "n_estimators": 100, "min_split_gain": 0.0, "min_child_samples": 20,
                        "min_child_weight": 0, "num_leaves": 20, "learning_rate": 0.05, "colsample_bytree": 0.5,
                        "colsample_bynode": 0.5, "reg_lambda": 1.0, "reg_alpha": 0.1, "subsample": 0.9,
                        "subsample_freq": 1, "max_bin": 125, "feature_fraction": 0.5, "lambda_l2": 1.0})


@pytest.mark.parametrize("value", [None, ["num_leaves"], "num_leaves=5"])
def test_lgb_params_must_be_a_dict(value):
    with pytest.raises(TypeError, match="lgb_params must be a dict"):
        _config(lgb_params=value)
