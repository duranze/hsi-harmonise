import numpy as np
import pytest

from hsi_harmonise import fusion as F


def test_block_folds_are_spatially_disjoint():
    folds = F.block_folds(100, 120, block=20, k=4, seed=0)
    assert folds.shape == (100, 120)
    assert set(np.unique(folds)) == {0, 1, 2, 3}
    # every 20x20 block carries a single fold id
    blocks = folds.reshape(5, 20, 6, 20).transpose(0, 2, 1, 3).reshape(30, -1)
    assert all(len(np.unique(b)) == 1 for b in blocks)


def test_ensemble_recovers_linear_mapping_and_reports_spread():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 0.5, (4000, 6))
    A = rng.normal(0, 1, (6, 30))
    Y = X @ A + 0.01
    ens = F.fit_ensemble(X, Y, n_models=4, n_components=6, seed=0, kind="pls")
    mean, std = F.predict_ensemble(ens, X[:100])
    assert mean.shape == (100, 30) and std.shape == (100, 30)
    np.testing.assert_allclose(mean, Y[:100], atol=1e-3)
    assert np.all(std >= 0)


def test_metrics():
    y = np.array([[0.1, 0.2, 0.3]])
    m = F.spectral_metrics(y, y * 1.0)
    assert m["rmse"] == pytest.approx(0.0)
    assert m["sam_deg"] == pytest.approx(0.0, abs=1e-6)
    m2 = F.spectral_metrics(y, y * 2)  # same shape, different scale
    assert m2["sam_deg"] == pytest.approx(0.0, abs=1e-4) and m2["rmse"] > 0


def test_calibration_fraction():
    err = np.array([0.0, 1.0, 3.0])
    sig = np.array([1.0, 1.0, 1.0])
    assert F.coverage_2sigma(err, sig) == pytest.approx(2 / 3)


def test_pick_window_prefers_heterogeneous_valid_area():
    nd = np.full((256, 256), 0.5)
    nd[128:, 128:] = np.tile([0.1, 0.9], (128, 64))  # mixed fields bottom-right
    nd[:64, :64] = np.nan
    assert F.pick_window(nd, 128, step=64) == (128, 128)
