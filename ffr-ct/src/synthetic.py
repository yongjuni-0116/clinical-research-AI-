"""Synthetic coronary trees with known stenoses, for testing the geometry pipeline.

Not anatomy-accurate and never used for performance evaluation.
"""
from __future__ import annotations

import numpy as np

SPACING = (0.5, 0.5, 0.5)  # mm, (z, y, x)
FOV_MM = 64.0


def _polyline(points_mm: list[tuple], step: float = 0.25) -> np.ndarray:
    pts = []
    for a, b in zip(points_mm[:-1], points_mm[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(int(np.linalg.norm(b - a) / step), 1)
        pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    pts.append(np.asarray(points_mm[-1], float)[None])
    return np.concatenate(pts)


def _paint(mask: np.ndarray, centers_mm: np.ndarray, radii_mm: np.ndarray, spacing) -> None:
    sp = np.asarray(spacing)
    for c, r in zip(centers_mm, radii_mm):
        lo = np.maximum(np.floor((c - r) / sp).astype(int), 0)
        hi = np.minimum(np.ceil((c + r) / sp).astype(int) + 1, mask.shape)
        zz, yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        d = np.sqrt(((zz * sp[0] - c[0]) ** 2) + ((yy * sp[1] - c[1]) ** 2) + ((xx * sp[2] - c[2]) ** 2))
        mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= d <= r


def _vessel(points_mm, r0, r1, stenosis=None) -> tuple[np.ndarray, np.ndarray]:
    """Tapering tube; stenosis = (position 0-1, diameter stenosis 0-1, length mm)."""
    c = _polyline(points_mm)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    frac = s / s[-1]
    r = r0 + (r1 - r0) * frac
    if stenosis:
        pos, sev, length = stenosis
        d = np.abs(s - pos * s[-1])
        narrowing = np.clip(1 - d / (length / 2), 0, 1)  # triangular profile
        r = r * (1 - sev * narrowing)
    return c, np.maximum(r, 0.35)


def make_case(lad_stenosis=(0.45, 0.7, 5.0), rca_stenosis=None, seed: int = 0,
              spacing=SPACING) -> dict:
    """Left tree (LM -> LAD + LCX) and a right tree (RCA). Coordinates in mm, (z, y, x)."""
    shape = tuple(int(FOV_MM / d) for d in spacing)
    mask = np.zeros(shape, bool)
    lm_end = (40.0, 26.0, 44.0)
    parts = {
        # LM runs to the patient's left (+x); LAD goes anterior (-y) and down; LCX goes posterior (+y).
        "LM": _vessel([(40.0, 26.0, 36.0), lm_end], 2.2, 2.0),
        "LAD": _vessel([lm_end, (34.0, 16.0, 50.0), (22.0, 8.0, 54.0), (10.0, 6.0, 56.0)], 1.9, 0.9, lad_stenosis),
        "LCX": _vessel([lm_end, (38.0, 36.0, 52.0), (30.0, 48.0, 54.0), (20.0, 54.0, 52.0)], 1.7, 0.9),
        "RCA": _vessel([(40.0, 26.0, 22.0), (34.0, 20.0, 12.0), (22.0, 24.0, 8.0), (10.0, 34.0, 10.0)], 2.0, 1.0, rca_stenosis),
    }
    for c, r in parts.values():
        _paint(mask, c, r, spacing)
    rng = np.random.default_rng(seed)
    image = np.where(mask, 400.0, 40.0) + rng.normal(0, 15, shape)
    return {"image": image.astype(np.float32), "mask": mask, "spacing": tuple(spacing),
            "truth": {"lad_stenosis": lad_stenosis, "rca_stenosis": rca_stenosis}}
