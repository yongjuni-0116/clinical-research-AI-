"""CT + coronary mask -> vessels -> 20 segments -> lesions -> model inputs."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .centerline import Segment, split_segments
from .features import straightened_patch, tabular_features
from .lesion import Lesion, detect_lesions, stenosis_profile
from .vessel_labeling import label_vessels


@dataclass
class CaseAnalysis:
    segments: dict[str, list[Segment]] = field(default_factory=dict)
    stenosis: dict[str, list[float]] = field(default_factory=dict)  # per vessel, 20 values
    lesions: list[Lesion] = field(default_factory=list)
    patches: list[np.ndarray] = field(default_factory=list)       # one per lesion
    tabular: list[dict] = field(default_factory=list)              # one per lesion
    warnings: list[str] = field(default_factory=list)
    paths: dict[str, list[tuple]] = field(default_factory=dict)   # centerline per vessel
    radii: np.ndarray | None = None                                # lumen radius map (mm)


def analyse_case(image: np.ndarray, mask: np.ndarray, spacing,
                 left_hint=None, right_hint=None) -> CaseAnalysis:
    out = CaseAnalysis()
    trees = label_vessels(mask, spacing, left_hint, right_hint)
    out.warnings += trees.warnings
    out.radii = trees.radii
    paths = out.paths
    for vessel, path in trees.paths.items():
        if len(path) < 20:
            out.warnings.append(f"{vessel}: centerline too short ({len(path)} voxels), skipped")
            continue
        segs = split_segments(path, trees.radii, image, spacing)
        out.segments[vessel] = segs
        out.stenosis[vessel] = [round(float(v), 3) for v in stenosis_profile(segs)]
        out.lesions += detect_lesions(vessel, segs)
        paths[vessel] = path
    for les in out.lesions:
        out.patches.append(straightened_patch(image, paths[les.vessel], spacing, les.center))
        out.tabular.append(tabular_features(les, out.segments[les.vessel], out.lesions))
    return out
