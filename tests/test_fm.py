import numpy as np
import pytest

from hsi_harmonise import fm


def test_patches_skip_nan():
    cube = np.zeros((3, 10, 10), "float32")
    cube[:, 0, 0] = np.nan
    got = [(r, c) for r, c, _ in fm.patches(cube, size=5, stride=5)]
    assert got == [(0, 5), (5, 0), (5, 5)]


def test_cosine_and_retrieval():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 8))
    b = a + rng.normal(0, 0.01, a.shape)
    assert np.all(fm.cosine(a, b) > 0.99)
    assert fm.retrieval_accuracy(a, b) == pytest.approx(1.0)
    assert fm.retrieval_accuracy(a, b[::-1]) < 0.2
