"""Model inputs for one lesion: a straightened image patch and a tabular feature vector."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .centerline import Segment, arc_length
from .config import CLINICAL_FIELDS, N_SEGMENTS, PATCH_SHAPE, PATCH_SPACING_MM, VESSELS
from .lesion import Lesion

HU_WINDOW = (-200.0, 800.0)

TABULAR_FIELDS = (
    ["max_stenosis", "mld_mm", "reference_diameter_mm", "length_mm", "calcified_frac",
     "position", "distal_length_mm", "distal_volume_mm3", "n_proximal_lesions",
     "proximal_max_stenosis"]
    + [f"vessel_{v}" for v in VESSELS]
)


def straightened_patch(image: np.ndarray, path: list[tuple], spacing, center_voxel: tuple,
                       shape=PATCH_SHAPE, step_mm: float = PATCH_SPACING_MM) -> np.ndarray:
    """Curved planar reformation around a lesion.

    Axis 0 follows the centerline (centred on the lesion), axes 1-2 are the cross-section.
    Returns HU scaled to [0, 1] with the window HU_WINDOW.
    """
    sp = np.asarray(spacing, float)
    pts = ndimage.gaussian_filter1d(np.asarray(path, float) * sp, sigma=2, axis=0)  # mm
    s = arc_length(path, spacing)
    c = int(np.argmin(np.linalg.norm(np.asarray(path) - np.asarray(center_voxel), axis=1)))
    n_along, n_h, n_w = shape
    targets = s[c] + (np.arange(n_along) - n_along / 2) * step_mm
    centers = np.stack([np.interp(targets, s, pts[:, k]) for k in range(3)], axis=1)
    tangents = np.gradient(centers, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8

    ref = np.array([1.0, 0.0, 0.0])
    grid_h = (np.arange(n_h) - n_h / 2) * step_mm
    grid_w = (np.arange(n_w) - n_w / 2) * step_mm
    coords = np.empty((3, n_along, n_h, n_w))
    for i, (p, t) in enumerate(zip(centers, tangents)):
        a = ref if abs(np.dot(ref, t)) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(t, a); u /= np.linalg.norm(u)
        v = np.cross(t, u)
        plane = p[:, None, None] + u[:, None, None] * grid_h[None, :, None] + v[:, None, None] * grid_w[None, None, :]
        coords[:, i] = plane / sp[:, None, None]  # back to voxel indices
    patch = ndimage.map_coordinates(image, coords.reshape(3, -1), order=1, mode="nearest")
    patch = patch.reshape(shape)
    lo, hi = HU_WINDOW
    return np.clip((patch - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def tabular_features(lesion: Lesion, segments: list[Segment], all_lesions: list[Lesion]) -> dict:
    """Shape of the lesion plus how much myocardium sits downstream of it."""
    distal = [s for s in segments if s.index > lesion.end_segment]
    proximal = [l for l in all_lesions if l.vessel == lesion.vessel and l.end_segment < lesion.start_segment]
    feats = {
        "max_stenosis": lesion.max_stenosis,
        "mld_mm": lesion.mld_mm,
        "reference_diameter_mm": lesion.reference_diameter_mm,
        "length_mm": lesion.length_mm,
        "calcified_frac": lesion.calcified_frac,
        "position": lesion.worst_segment / N_SEGMENTS,
        "distal_length_mm": float(sum(s.length_mm for s in distal)),
        # Downstream lumen volume as a stand-in for the myocardium the vessel supplies.
        "distal_volume_mm3": float(sum(np.pi * s.mean_radius_mm ** 2 * s.length_mm for s in distal)),
        "n_proximal_lesions": float(len(proximal)),
        "proximal_max_stenosis": float(max((l.max_stenosis for l in proximal), default=0.0)),
    }
    for v in VESSELS:
        feats[f"vessel_{v}"] = float(lesion.vessel == v)
    return feats


def clinical_vector(clinical: dict) -> dict:
    """sex as 1 = male; missing values stay NaN and are imputed with training means."""
    sex = clinical.get("sex")
    out = {"sex_male": float(sex in ("M", "male", 1, "1")) if sex is not None else np.nan}
    for k in CLINICAL_FIELDS[1:]:
        out[k] = float(clinical[k]) if clinical.get(k) is not None else np.nan
    return out
