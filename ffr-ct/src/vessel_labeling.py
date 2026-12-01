"""Split a binary coronary mask into LM+LAD, LCX and RCA centerline paths.

Public segmentation data (ImageCAS, ASOCA) labels the whole coronary tree as one class,
so vessels are named afterwards with anatomical rules:

  * the two largest connected components are the left and right coronary trees;
    the one lying further to the patient's left is the left tree
  * in the left tree, LM+LAD and LCX are the two longest paths that split within
    LM_MAX_MM of the ostium; the one ending more anteriorly is LAD
  * RCA is the longest path of the right tree

Anatomical variants (ramus intermedius, separate LAD/LCX ostia, dominance) break these
rules; cases with warnings should be checked by a reader.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .centerline import dijkstra, endpoints, pick_ostium, radius_map, skeleton_graph, trace
from .config import AXIS_X, AXIS_Y, LM_MAX_MM


@dataclass
class VesselTrees:
    paths: dict[str, list[tuple]] = field(default_factory=dict)  # vessel -> voxel path
    radii: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)


def _largest_components(mask: np.ndarray, k: int = 2) -> list[np.ndarray]:
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return []
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    order = np.argsort(sizes)[::-1][:k]
    return [lab == (i + 1) for i in order]


def label_vessels(mask: np.ndarray, spacing, left_hint=None, right_hint=None) -> VesselTrees:
    out = VesselTrees(radii=radius_map(mask, spacing))
    comps = _largest_components(mask)
    if len(comps) < 2:
        out.warnings.append(f"expected 2 coronary trees, found {len(comps)}")
        if not comps:
            return out
    # Larger x index = patient left in LPS.
    comps.sort(key=lambda c: np.argwhere(c)[:, AXIS_X].mean(), reverse=True)
    left = comps[0]
    right = comps[1] if len(comps) > 1 else None

    _label_left(left, spacing, out, left_hint)
    if right is not None:
        g = skeleton_graph(right, spacing)
        start = pick_ostium(g, out.radii, right_hint)
        dist, prev = dijkstra(g, start)
        out.paths["RCA"] = trace(prev, max(dist, key=dist.get))
    return out


def _label_left(tree: np.ndarray, spacing, out: VesselTrees, hint) -> None:
    g = skeleton_graph(tree, spacing)
    start = pick_ostium(g, out.radii, hint)
    dist, prev = dijkstra(g, start)
    far = max(dist, key=dist.get)
    main = trace(prev, far)
    on_main = set(main)

    best, best_len = None, 0.0
    for e in endpoints(g):
        if e in on_main or e not in dist:
            continue
        path = trace(prev, e)
        branch_node = next(p for p in reversed(path) if p in on_main)
        branch_len = dist[e] - dist[branch_node]
        if dist[branch_node] <= LM_MAX_MM and branch_len > best_len and branch_len >= 0.3 * dist[far]:
            best, best_len = (path, branch_node), branch_len

    if best is None:
        out.paths["LM_LAD"] = main
        out.warnings.append("LCX not found: no long branch within LM_MAX_MM of the left ostium")
        return

    other, branch_node = best
    # The path that ends more anteriorly (smaller y in LPS) is LAD.
    if other[-1][AXIS_Y] < main[-1][AXIS_Y]:
        lad, lcx_full = other, main
    else:
        lad, lcx_full = main, other
    out.paths["LM_LAD"] = lad
    out.paths["LCX"] = lcx_full[lcx_full.index(branch_node):]  # LCX starts at the bifurcation
