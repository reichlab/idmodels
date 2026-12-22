import numpy as np
import pytest

from idmodels.sarix import _cap_draws, _draw_cap, _draws_to_samples_df, _select_draw_indices
from idmodels.sarix import _drop_bad_draws as _drop_bad_draws_impl


def _drop_bad_draws(draws, unique_ids, num_sample_forecasts, quantiles, max_share=0.01, min_draws_for_quantiles=100,
                    sigma_level=False, keep_pos_inf=False):
    """_drop_bad_draws with the SARIXModelConfig defaults for its thresholds."""
    return _drop_bad_draws_impl(draws, unique_ids, num_sample_forecasts, quantiles=quantiles, max_share=max_share,
                                min_draws_for_quantiles=min_draws_for_quantiles, sigma_level=sigma_level,
                                keep_pos_inf=keep_pos_inf)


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


def test_drop_bad_draws_keeps_finite_draws_unchanged():
    draws = np.arange(24.0).reshape(4, 2, 3)
    assert _drop_bad_draws(draws, np.array(["a", "b"]), 4, quantiles=True) is draws


def test_drop_bad_draws_drops_draw_for_every_location_and_warns():
    draws = np.arange(1200.0).reshape(200, 2, 3)
    draws[1, 0, 2] = np.nan
    draws[3, 1, 0] = np.inf
    with pytest.warns(UserWarning, match=r"2 of 200 SARIX posterior predictive draws have NaN or inf "
                                         r"forecasts \(in a, b\)"):
        kept = _drop_bad_draws(draws, np.array(["a", "b"]), 0, quantiles=True)
    np.testing.assert_array_equal(kept, np.delete(draws, [1, 3], axis=0))


def test_drop_bad_draws_raises_above_max_share():
    draws = np.zeros((200, 1, 2))
    draws[:2, 0, 0] = np.nan  # 1%: allowed
    with pytest.warns(UserWarning, match="2 of 200"):
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=False)
    draws[2, 0, 1] = np.inf  # 1.5%
    with pytest.raises(ValueError, match="3 of 200 .* more than the 1% that may be dropped"):
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=False)
    with pytest.raises(ValueError, match="2 of 2 .* more than the 1%"):
        _drop_bad_draws(np.full((2, 1, 3), np.nan), np.array(["a"]), 0, quantiles=False)


def test_drop_bad_draws_raises_when_too_few_for_samples():
    draws = np.zeros((200, 1, 2))
    draws[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match=r"The 199 remaining draws are fewer than num_sample_forecasts \(200\)"):
        _drop_bad_draws(draws, np.array(["a"]), 200, quantiles=False)


def test_drop_bad_draws_needs_enough_finite_draws_for_quantiles():
    draws = np.zeros((100, 1, 2))
    draws[0, 0, 0] = np.nan  # 1% of 100, leaving 99
    with pytest.raises(ValueError, match=r"The 99 remaining draws are too few to compute quantiles from \(at least 100"):
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=True)
    with pytest.warns(UserWarning, match="1 of 100"):  # samples only: no floor
        assert len(_drop_bad_draws(draws, np.array(["a"]), 0, quantiles=False)) == 99


def test_drop_bad_draws_mentions_sigma_level_only_when_on():
    draws = np.zeros((200, 1, 2))
    draws[0, 0, 0] = np.nan
    with pytest.warns(UserWarning, match="Check the input data for missing") as record:
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=True)
    assert "sigma_level" not in str(record[0].message)
    with pytest.warns(UserWarning, match=r"missing.*level-dependent innovation sd \(sigma_level\)"):
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=True, sigma_level=True)


def test_drop_bad_draws_uses_given_thresholds():
    draws = np.zeros((100, 1, 2))
    draws[:3, 0, 0] = np.nan
    with pytest.raises(ValueError, match="more than the 1%"):
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=False)
    with pytest.warns(UserWarning, match="3 of 100"):
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=True, max_share=0.05, min_draws_for_quantiles=90)
    with pytest.raises(ValueError, match="at least 98"):
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=True, max_share=0.05, min_draws_for_quantiles=98)


def test_draw_cap_compares_before_the_power_transform():
    # power 1/4: with center 1 and largest observed value 1 (u_max = 2**4 / a**4), u = 10 * u_max is reached at
    # inc_trans_cs + 1 = 10**0.25 * 2
    np.testing.assert_allclose(_draw_cap(np.array([1.0, 0.0]), np.array([1.0, 0.5]), 0.25, 10.0),
                               [10**0.25 * 2 - 1, 10**0.25 * 0.5 - 0.5])
    # no power transform: u scales linearly
    np.testing.assert_allclose(_draw_cap(np.array([3.0]), np.array([1.0]), 1.0, 10.0), [39.0])


def test_drop_bad_draws_keeps_pos_inf_for_the_cap():
    draws = np.zeros((200, 1, 3))
    draws[0, 0, 0] = np.inf
    draws[1, 0, 1] = -np.inf
    draws[2, 0, 2] = np.nan
    with pytest.warns(UserWarning, match="2 of 200"):
        kept = _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=True, keep_pos_inf=True)
    np.testing.assert_array_equal(kept, np.delete(draws, [1, 2], axis=0))


def test_cap_draws_caps_and_warns_with_worst_horizon_and_quantiles_at_the_cap():
    cap = np.array([1.0, 2.0])
    draws = np.zeros((200, 2, 3))
    draws[:3, 0, 1] = 5.0  # 1.5% of a's draws at horizon 2
    draws[3, 0, 2] = np.inf  # 0.5% at horizon 3
    draws[4, 1, 0] = 1.5  # below b's cap
    with pytest.warns(UserWarning, match=r"at 5 times .* any horizon: a: 3 of 200 at horizon 2, so quantiles 0\.99 may "
                                         r"be the cap\. The cap can hide a bad fit\. Check the input data") as record:
        capped = _cap_draws(draws, np.array(["a", "b"]), cap, 5.0, q_levels=[0.5, 0.975, 0.99], max_share=0.25,
                            sigma_level=False)
    assert "b:" not in str(record[0].message)
    expected = draws.copy()
    expected[:4, 0, 1:] = np.minimum(expected[:4, 0, 1:], 1.0)
    np.testing.assert_array_equal(capped, expected)


def test_cap_draws_leaves_draws_below_cap_unchanged():
    draws = np.ones((4, 1, 3))
    assert _cap_draws(draws, np.array(["a"]), np.array([1.0]), 5.0, q_levels=[0.99], max_share=0.25,
                      sigma_level=False) is draws


def test_cap_draws_raises_above_max_share_for_a_location_and_horizon():
    draws = np.zeros((200, 2, 3))
    draws[:50, 0, 2] = np.inf  # 25% of a's draws at horizon 3: allowed
    draws[:10, 1, 0] = 9.0  # 5% of b's
    with pytest.warns(UserWarning, match="a: 50 of 200 at horizon 3"):
        _cap_draws(draws, np.array(["a", "b"]), np.array([1.0, 1.0]), 5.0, q_levels=[0.99], max_share=0.25,
                   sigma_level=False)
    draws[50, 0, 2] = 2.0  # 25.5%
    with pytest.raises(ValueError, match=r"a: 51 of 200 at horizon 3.* more than the 25% of draws that may be capped"):
        _cap_draws(draws, np.array(["a", "b"]), np.array([1.0, 1.0]), 5.0, q_levels=[0.99], max_share=0.25,
                   sigma_level=False)


def test_drop_bad_draws_shows_small_max_share_without_rounding():
    draws = np.zeros((200, 1, 2))
    draws[:2, 0, 0] = np.nan  # 1%
    with pytest.raises(ValueError, match=r"more than the 0\.5% that may be dropped"):
        _drop_bad_draws(draws, np.array(["a"]), 0, quantiles=False, max_share=0.005)
