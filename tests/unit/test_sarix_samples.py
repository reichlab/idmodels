import numpy as np
import pytest

from idmodels.sarix import _draws_to_samples_df, _drop_non_finite_draws, _select_draw_indices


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
    draws = np.arange(24.0).reshape(4, 2, 3)
    draws[1, 0, 2] = np.nan
    draws[3, 1, 0] = np.inf
    with pytest.warns(UserWarning, match=r"2 of 4 SARIX posterior predictive draws have NaN or inf forecasts \(in a, b\)"):
        kept = _drop_non_finite_draws(draws, np.array(["a", "b"]), 2, quantiles=False)
    np.testing.assert_array_equal(kept, draws[[0, 2]])


def test_drop_non_finite_draws_raises_when_none_finite():
    with pytest.raises(ValueError, match="2 of 2 SARIX posterior predictive draws"):
        _drop_non_finite_draws(np.full((2, 1, 3), np.nan), np.array(["a"]), 0, quantiles=False)


def test_drop_non_finite_draws_raises_when_too_few_for_samples():
    draws = np.zeros((3, 1, 2))
    draws[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match=r"The 2 finite draws are fewer than num_sample_forecasts \(3\)"):
        _drop_non_finite_draws(draws, np.array(["a"]), 3, quantiles=False)


def test_drop_non_finite_draws_needs_enough_finite_draws_for_quantiles():
    draws = np.zeros((101, 1, 2))
    draws[0, 0, 0] = np.nan
    with pytest.warns(UserWarning, match="1 of 101"):
        assert len(_drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=True)) == 100
    draws[1, 0, 1] = np.inf
    with pytest.raises(ValueError, match=r"The 99 finite draws are too few to compute quantiles from \(at least 100"):
        _drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=True)
    with pytest.warns(UserWarning, match="2 of 101"):  # samples only: no minimum
        assert len(_drop_non_finite_draws(draws, np.array(["a"]), 0, quantiles=False)) == 99
