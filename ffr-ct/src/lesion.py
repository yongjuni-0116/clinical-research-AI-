"""Per-segment diameter stenosis and lesion detection."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import theilslopes

from .centerline import Segment
from .config import STENOSIS_THRESHOLD


@dataclass
class Lesion:
    vessel: str
    start_segment: int      # 1-based, inclusive
    end_segment: int
    max_stenosis: float     # diameter stenosis, 0-1
    mld_mm: float           # minimal lumen diameter
    reference_diameter_mm: float
    length_mm: float
    calcified_frac: float
    worst_segment: int
    center: tuple           # voxel index of the narrowest segment's centre

    def to_dict(self) -> dict:
        return asdict(self)


def reference_radius(segments: list[Segment]) -> np.ndarray:
    """Expected healthy radius per segment: a robust linear taper fitted to mean radii.

    Theil-Sen ignores the narrowed segments as outliers, so the fit follows the
    normal proximal-to-distal tapering of the artery.
    """
    x = np.array([s.index for s in segments], dtype=float)
    y = np.array([s.mean_radius_mm for s in segments])
    slope, intercept, _, _ = theilslopes(y, x)
    ref = intercept + slope * x
    return np.maximum(ref, y.max() * 0.2)  # never let the reference collapse to ~0


def stenosis_profile(segments: list[Segment]) -> np.ndarray:
    ref = reference_radius(segments)
    mins = np.array([s.min_radius_mm for s in segments])
    return np.clip(1.0 - mins / ref, 0.0, 1.0)


def detect_lesions(vessel: str, segments: list[Segment],
                   threshold: float = STENOSIS_THRESHOLD) -> list[Lesion]:
    """Group consecutive segments at or above `threshold` into lesions."""
    ref = reference_radius(segments)
    sten = stenosis_profile(segments)
    lesions, run = [], []
    for i, s in enumerate(sten):
        if s >= threshold:
            run.append(i)
        if run and (s < threshold or i == len(sten) - 1):
            w = max(run, key=lambda j: sten[j])
            segs = [segments[j] for j in run]
            lesions.append(Lesion(
                vessel=vessel,
                start_segment=segments[run[0]].index,
                end_segment=segments[run[-1]].index,
                max_stenosis=float(sten[w]),
                mld_mm=2 * segments[w].min_radius_mm,
                reference_diameter_mm=float(2 * ref[w]),
                length_mm=float(sum(sg.length_mm for sg in segs)),
                calcified_frac=float(np.mean([sg.calcified_frac for sg in segs])),
                worst_segment=segments[w].index,
                center=segments[w].center,
            ))
            run = []
    return lesions
