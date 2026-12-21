import numpy as np
import pytest

from idmodels.sarix import _draws_to_samples_df, _select_draw_indices, _warn_implausible_draws
from idmodels.sarix import _drop_non_finite_draws as _drop_non_finite_draws_impl


def _drop_non_finite_draws(draws, unique_ids, num_sample_forecasts, quantiles, max_share=0.01,
                           min_draws_for_quantiles=100, sigma_level=False):
    """_drop_non_finite_draws with the SARIXModelConfig defaults for its thresholds."""
    return _drop_non_finite_draws_impl(draws, unique_ids, num_sample_forecasts, quantiles=quantiles,
                                       max_share=max_share, min_draws_for_quantiles=min_draws_for_quantiles,
                                       sigma_level=sigma_level)


def test_select_draw_indices_is_reproducible_and_without_replacement():
    inds = _select_draw_indices(num_draws=200, num_sample_forecasts=50, seed=123)
    assert len(set(inds)) == 50
    assert all(0 <= i < 200 for i in inds)
    np.testing.assert_array_equal(inds, _select_draw_indices(num_draws=200, num_sample_forecasts=50, seed=123))


def test_select_draw_indices_raises_when_too_few_draws():
    with pytest.raises(ValueError, match="exceeds the 10 available SARIX posterior draws"):
        _select_draw_indices(num_draws=10, num_sample_forecasts=11, seed=123)


def test_draws_to_samples_df_uses_same_draw_for_every_location():
    # value encodes (draw, location, horizon) as draw * 100 + location * 10 + horizon
    num_draws, n_locations, max_horizon = 6, 3, 4
    draws = np.fromfunction(lambda d, loc, h: d * 100 + loc * 10 + h, (num_draws, n_locations, max_horizon))
    unique_ids = np.array(["nationalUS", "state01", "hsa1"])
    draw_inds = np.array([4, 1])

    samples_df = _draws_to_samples_df(draws, unique_ids, draw_inds)

    assert len(samples_df) == len(draw_inds) * n_locations * max_horizon
    for _, row in samples_df.iterrows():
        loc_ind = list(unique_ids).index(row["unique_id"])
        expected = draw_inds[row["sample_index"]] * 100 + loc_ind * 10 + (row["horizon"] - 1)
        assert row["value"] == expected
    assert sorted(samples_df["sample_index"].unique()) == [0, 1]
    assert sorted(samples_df["horizon"].unique()) == [1, 2, 3, 4]


def test_drop_non_finite_draws_keeps_finite_draws_unchanged():
    draws = np.arange(24.0).reshape(4, 2, 3)
    assert _drop_non_finite_draws(draws, np.array(["a", "b"]), 4, quantiles=True) is draws


def test_drop_non_finite_draws_drops_draw_for_every_location_and_warns():
    draws = np.arange(1200.0).reshape(200, 2, 3)
    draws[1, 0, 2] = np.nan
    draws[3, 1, 0] = np.inf
    with pytest.warns(UserWarning, match=r"2 of 200 SARIX posterior predictive draws have NaN or inf forecasts "
                                         r"\(in a, b\)"):
        kept = _drop_non_finite_draws(draws, np.array(["a", "b"]), 0, quantiles=True)
    np.testing.assert_array_equal(kept, np.delete(draws, [1, 3], axis=0))


def test_drop_non_finite_draws_raises_above_max_share():
    draws = np.zeros((200, 1, 2))
    draws[:2, 0, 0] = np.nan  # 1%: allowed
    with pytest.warns(UserWarning, match="2 of 200"):
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=False)
    draws[2, 0, 1] = np.inf  # 1.5%
    with pytest.raises(ValueError, match="3 of 200 .* more than the 1% that may be dropped"):
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=False)
    with pytest.raises(ValueError, match="2 of 2 .* more than the 1%"):
        _drop_non_finite_draws(np.full((2, 1, 3), np.nan), np.array(["a"]), 0, quantiles=False)


def test_drop_non_finite_draws_raises_when_too_few_for_samples():
    draws = np.zeros((200, 1, 2))
    draws[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match=r"The 199 finite draws are fewer than num_sample_forecasts \(200\)"):
        _drop_non_finite_draws(draws, np.array(["a"]), 200, quantiles=False)


def test_drop_non_finite_draws_needs_enough_finite_draws_for_quantiles():
    draws = np.zeros((100, 1, 2))
    draws[0, 0, 0] = np.nan  # 1% of 100, leaving 99
    with pytest.raises(ValueError, match=r"The 99 finite draws are too few to compute quantiles from \(at least 100"):
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=True)
    with pytest.warns(UserWarning, match="1 of 100"):  # samples only: no floor
        assert len(_drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=False)) == 99


def test_drop_non_finite_draws_mentions_sigma_level_only_when_on():
    draws = np.zeros((200, 1, 2))
    draws[0, 0, 0] = np.nan
    with pytest.warns(UserWarning, match="Check the input data for missing") as record:
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=True)
    assert "sigma_level" not in str(record[0].message)
    with pytest.warns(UserWarning, match=r"missing.*level-dependent innovation sd \(sigma_level\)"):
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=True, sigma_level=True)


def test_drop_non_finite_draws_uses_given_thresholds():
    draws = np.zeros((100, 1, 2))
    draws[:3, 0, 0] = np.nan
    with pytest.raises(ValueError, match="more than the 1%"):
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=False)
    with pytest.warns(UserWarning, match="3 of 100"):
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=True, max_share=0.05, min_draws_for_quantiles=90)
    with pytest.raises(ValueError, match="at least 98"):
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=True, max_share=0.05, min_draws_for_quantiles=98)


def test_warn_implausible_draws_compares_before_the_power_transform():
    # power 1/4: with center 1 and largest observed value 1 (u_max = 2**4 / a**4), u = 5 * u_max is reached at
    # draw + 1 = 5**0.25 * 2
    bound = 5**0.25 * 2 - 1
    draws = np.zeros((4, 2, 3))
    draws[1, 0, 2] = bound + 0.01
    draws[2, 0, 0] = bound - 0.01
    draws[3, 1, 1] = bound + 0.01
    with pytest.warns(UserWarning, match=r"2 of 4 .* more than 5 times .* a \(1\), b \(1\)"):
        _warn_implausible_draws(draws, np.array(["a", "b"]), max_obs=np.array([1.0, 1.0]),
                                center=np.array([1.0, 1.0]), power=0.25, multiple=5.0)


def test_warn_implausible_draws_silent_below_bound(recwarn):
    _warn_implausible_draws(np.zeros((4, 1, 3)), np.array(["a"]), max_obs=np.array([0.0]), center=np.array([0.5]),
                            power=0.25, multiple=5.0)
    assert not recwarn.list
