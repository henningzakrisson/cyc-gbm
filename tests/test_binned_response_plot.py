import numpy as np
import pytest

from numerical_illustration.plots.binned_response_plot import _compute_bins


def _half_width(*, bins):
    return bins.pred_upper - bins.pred_mean


def test_band_matches_expected_sample_variance():
    """The band half-width is the model's expected within-bin sample std."""
    pred_mean = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    pred_var = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y = np.zeros(6)

    bins = _compute_bins(y=y, pred_mean=pred_mean, pred_var=pred_var, n_bins=2)

    # Bin 0: m=3, mean(var)=2, var(mu)=2/3 -> (2/3)*2 + 2/3 = 2
    # Bin 1: m=3, mean(var)=5, var(mu)=2/3 -> (2/3)*5 + 2/3 = 4
    expected_sd = np.sqrt([2.0, 4.0])
    half_width = _half_width(bins=bins)
    np.testing.assert_allclose(actual=half_width, desired=expected_sd)
    np.testing.assert_allclose(actual=bins.pred_mean - bins.pred_lower, desired=expected_sd)


def test_uneven_bins_use_their_own_size():
    """A single-observation bin has zero expected sample variance."""
    pred_mean = np.array([1.0, 2.0, 4.0])
    pred_var = np.array([3.0, 1.0, 3.0])
    y = np.zeros(3)

    bins = _compute_bins(y=y, pred_mean=pred_mean, pred_var=pred_var, n_bins=2)

    # Bin 0: m=1 -> 0. Bin 1: m=2, mean(var)=2, var(mu)=1 -> (1/2)*2 + 1 = 2
    expected_sd = np.sqrt([0.0, 2.0])
    half_width = _half_width(bins=bins)
    np.testing.assert_allclose(actual=half_width, desired=expected_sd)


def test_too_many_bins_raises():
    values = np.ones(3)
    with pytest.raises(ValueError, match="n_bins"):
        _compute_bins(y=values, pred_mean=values, pred_var=values, n_bins=4)


def test_expected_sample_variance_by_simulation():
    """Averaged over simulations, the observed bin variance matches the band."""
    rng = np.random.default_rng(seed=0)
    pred_mean = np.linspace(start=1.0, stop=3.0, num=20)
    pred_var = np.linspace(start=0.5, stop=2.0, num=20)
    noise = rng.normal(size=(20_000, 20)) * np.sqrt(pred_var)
    y = pred_mean + noise

    observed_var = y.var(axis=1).mean()
    bins = _compute_bins(y=y[0], pred_mean=pred_mean, pred_var=pred_var, n_bins=1)
    band_var = _half_width(bins=bins)[0] ** 2

    np.testing.assert_allclose(actual=observed_var, desired=band_var, rtol=0.01)
