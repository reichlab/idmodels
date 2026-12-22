import pytest

from idmodels.config import (
    PoolingStrategy,
    PowerTransform,
    SARIXFourierModelConfig,
    SARIXModelConfig,
    SourceType,
)


def _make_config(config_class=SARIXFourierModelConfig, **kwargs):
    return config_class(model_name="sarix_test", main_source=SourceType.NHSN, fit_locations_separately=False,
                        power_transform=PowerTransform.FOURTH_ROOT, **kwargs)


def test_defaults_are_unshared_without_intercept():
    config = _make_config()
    assert config.theta_pooling is PoolingStrategy.UNSHARED
    assert config.sigma_pooling is PoolingStrategy.UNSHARED
    assert config.fourier_pooling is PoolingStrategy.UNSHARED
    assert not config.include_intercept
    assert config.intercept_pooling is None


@pytest.mark.parametrize("field", ["theta_pooling", "sigma_pooling", "fourier_pooling", "intercept_pooling"])
def test_none_pooling_raises(field):
    kwargs = {field: "none"}
    if field == "intercept_pooling":
        kwargs["include_intercept"] = True
    with pytest.raises(ValueError, match="'none' is not a valid PoolingStrategy"):
        _make_config(**kwargs)


def test_string_pooling_values_are_converted_to_enum():
    config = _make_config(theta_pooling="shared", include_intercept=True, intercept_pooling="partial")
    assert config.theta_pooling is PoolingStrategy.SHARED
    assert config.intercept_pooling is PoolingStrategy.PARTIAL


@pytest.mark.parametrize("field", ["theta_pooling", "sigma_pooling", "fourier_pooling"])
def test_partial_pooling_rejected_for_other_fields(field):
    with pytest.raises(ValueError, match=f"{field} must be PoolingStrategy.UNSHARED or PoolingStrategy.SHARED"):
        _make_config(**{field: PoolingStrategy.PARTIAL})


@pytest.mark.parametrize("intercept_pooling",
                         [PoolingStrategy.UNSHARED, PoolingStrategy.SHARED, PoolingStrategy.PARTIAL])
def test_intercept_pooling_values(intercept_pooling):
    config = _make_config(SARIXModelConfig, include_intercept=True, intercept_pooling=intercept_pooling)
    assert config.intercept_pooling is intercept_pooling


def test_include_intercept_requires_intercept_pooling():
    with pytest.raises(ValueError, match="intercept_pooling must be set when include_intercept is True"):
        _make_config(include_intercept=True)


def test_intercept_pooling_requires_include_intercept():
    with pytest.raises(ValueError, match="intercept_pooling must be None when include_intercept is False"):
        _make_config(intercept_pooling=PoolingStrategy.SHARED)


def test_invalid_pooling_value_raises():
    with pytest.raises(ValueError, match="'pooled' is not a valid PoolingStrategy"):
        _make_config(theta_pooling="pooled")


@pytest.mark.parametrize("kwargs, match", [
    ({"max_dropped_draw_share": -0.1}, "max_dropped_draw_share must be between 0 and 1"),
    ({"max_dropped_draw_share": 1.5}, "max_dropped_draw_share must be between 0 and 1"),
    ({"max_dropped_draw_share": float("nan")}, "max_dropped_draw_share must be between 0 and 1"),
    ({"min_kept_draws_for_quantiles": 0}, "min_kept_draws_for_quantiles must be a positive integer"),
    ({"min_kept_draws_for_quantiles": 10.5}, "min_kept_draws_for_quantiles must be a positive integer"),
    ({"min_kept_draws_for_quantiles": True}, "min_kept_draws_for_quantiles must be a positive integer"),
    ({"draw_cap_multiple": 0.5}, "draw_cap_multiple must be finite and at least 1 or None"),
    ({"draw_cap_multiple": float("inf")}, "draw_cap_multiple must be finite and at least 1 or None"),
    ({"draw_cap_multiple": float("nan")}, "draw_cap_multiple must be finite and at least 1 or None"),
    ({"max_capped_draw_share": 1.5}, "max_capped_draw_share must be between 0 and 1"),
    ({"max_capped_draw_share": float("nan")}, "max_capped_draw_share must be between 0 and 1"),
])
def test_draw_check_thresholds_validated(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _make_config(SARIXModelConfig, **kwargs)


def test_draw_check_thresholds_defaults_and_off():
    config = _make_config(SARIXModelConfig)
    assert (config.max_dropped_draw_share, config.min_kept_draws_for_quantiles, config.draw_cap_multiple,
            config.max_capped_draw_share) == (0.01, 100, 5.0, 0.25)
    assert _make_config(SARIXModelConfig, draw_cap_multiple=1).draw_cap_multiple == 1
    assert _make_config(SARIXModelConfig, draw_cap_multiple=None).draw_cap_multiple is None
