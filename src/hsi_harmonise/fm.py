"""Wavelength-conditioned foundation-model embeddings (DOFA).

DOFA (Xiong et al., 2024) generates its patch-embedding weights from each input band's
central wavelength, so one pretrained ViT accepts EnMAP (hundreds of bands), the
CHIME-like grid and Sentinel-2 alike. That makes it a natural probe of
harmonisation: if two sensors see the same ground, their embeddings should agree,
and better harmonised inputs should agree more.

Weights: torchgeo ``DOFABase16_Weights.DOFA_MAE`` (CC-BY-4.0), loaded from a local file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_dofa(weights: str | Path, device: str = "cuda"):
    import torch
    from torchgeo.models import dofa_base_patch16_224

    model = dofa_base_patch16_224()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The MAE checkpoint has no classifier head and no fc_norm; a default LayerNorm
    # (weight 1, bias 0) just standardises the mean-pooled token, which is what we want.
    real_missing = [k for k in missing if not k.startswith(("head", "fc_norm"))]
    if real_missing:
        raise RuntimeError(f"DOFA weights missing keys: {real_missing[:5]}")
    return model.eval().to(device)


def patches(cube: np.ndarray, size: int = 224, stride: int = 224, max_nan: float = 0.0):
    """Yield (row, col, patch) for (bands, y, x) cubes; skip patches with NaNs."""
    _, ny, nx = cube.shape
    for r in range(0, ny - size + 1, stride):
        for c in range(0, nx - size + 1, stride):
            p = cube[:, r:r + size, c:c + size]
            if np.isnan(p).mean() <= max_nan:
                yield r, c, p


def embed(model, cube: np.ndarray, wavelengths_nm: np.ndarray, *, size: int = 224, stride: int = 224,
          device: str = "cuda", batch: int = 16, norm: tuple[float, float] | None = None,
          max_nan: float = 0.05):
    """DOFA embeddings for every valid patch: returns (positions, embeddings[n, 768]).

    Inputs are reflectance; they are standardised with one global mean/std (``norm``)
    shared across sensors, so differences in embeddings come from the spectra, not
    from per-sensor normalisation.
    """
    import torch

    mean, std = norm if norm is not None else (0.15, 0.12)
    wl_um = [float(w) / 1000.0 for w in wavelengths_nm]
    pos, feats, buf = [], [], []

    def flush():
        x = torch.from_numpy(np.stack(buf)).float().to(device)
        with torch.no_grad():
            f = model.forward_features(x, wl_um)
        feats.append(f.float().cpu().numpy())
        buf.clear()

    for r, c, p in patches(cube, size, stride, max_nan=max_nan):
        pos.append((r, c))
        buf.append(np.nan_to_num((p - mean) / std))  # missing pixels → 0 after standardising
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return np.array(pos), (np.concatenate(feats) if feats else np.zeros((0, 768), "float32"))


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.sum(a * b, axis=1)


def retrieval_accuracy(a: np.ndarray, b: np.ndarray) -> float:
    """Share of patches whose nearest neighbour (cosine) in ``b`` is the same location."""
    an = a / np.linalg.norm(a, axis=1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float(np.mean(np.argmax(an @ bn.T, axis=1) == np.arange(len(a))))
