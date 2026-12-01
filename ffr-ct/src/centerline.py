"""Centerline extraction, lumen radius and 20 equal-length segments.

All coordinates are voxel indices (z, y, x); `spacing` is mm per voxel in the same order.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from .config import CALCIUM_HU, N_SEGMENTS

_OFFSETS = [o for o in itertools.product((-1, 0, 1), repeat=3) if o != (0, 0, 0)]


def skeleton_graph(mask: np.ndarray, spacing) -> dict[tuple, list[tuple[tuple, float]]]:
    """26-connected graph over skeleton voxels, edges weighted by distance in mm."""
    skel = skeletonize(mask.astype(bool))
    pts = set(map(tuple, np.argwhere(skel)))
    sp = np.asarray(spacing, dtype=float)
    graph = {}
    for p in pts:
        nbrs = []
        for o in _OFFSETS:
            q = (p[0] + o[0], p[1] + o[1], p[2] + o[2])
            if q in pts:
                nbrs.append((q, float(np.linalg.norm(np.multiply(o, sp)))))
        graph[p] = nbrs
    return graph


def dijkstra(graph, start) -> tuple[dict, dict]:
    dist, prev = {start: 0.0}, {start: None}
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist.get(v, np.inf):
                dist[v], prev[v] = nd, u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def trace(prev: dict, end) -> list[tuple]:
    path = []
    while end is not None:
        path.append(end)
        end = prev[end]
    return path[::-1]


def endpoints(graph) -> list[tuple]:
    return [p for p, n in graph.items() if len(n) == 1]


def radius_map(mask: np.ndarray, spacing) -> np.ndarray:
    """Distance (mm) from each lumen voxel to the nearest background voxel."""
    return ndimage.distance_transform_edt(mask.astype(bool), sampling=spacing)


def pick_ostium(graph, radii: np.ndarray, hint=None) -> tuple:
    """Proximal start: the skeleton voxel nearest `hint`, else the widest skeleton endpoint."""
    if hint is not None:
        pts = np.array(list(graph))
        return tuple(pts[np.argmin(np.linalg.norm(pts - np.asarray(hint), axis=1))])
    ends = endpoints(graph) or list(graph)
    return max(ends, key=lambda p: radii[p])


@dataclass
class Segment:
    index: int                 # 1 = proximal ... 20 = distal
    length_mm: float
    min_radius_mm: float
    mean_radius_mm: float
    hu_mean: float
    calcified_frac: float
    center: tuple = field(default=(0, 0, 0))


def arc_length(path: list[tuple], spacing) -> np.ndarray:
    pts = np.asarray(path, dtype=float) * np.asarray(spacing)
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def split_segments(path: list[tuple], radii: np.ndarray, image: np.ndarray | None,
                   spacing, n: int = N_SEGMENTS) -> list[Segment]:
    """Divide the path into n pieces of equal arc length and summarise each."""
    s = arc_length(path, spacing)
    total = s[-1]
    edges = np.linspace(0.0, total, n + 1)
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n - 1)
    path_arr = np.asarray(path)
    segs = []
    for k in range(n):
        sel = path_arr[idx == k]
        if len(sel) == 0:  # very short vessel: reuse the nearest point
            sel = path_arr[[np.argmin(np.abs(s - (edges[k] + edges[k + 1]) / 2))]]
        r = radii[tuple(sel.T)]
        if image is not None:
            hu = _shell_hu(image, sel, r, spacing)
            hu_mean, calc = float(np.mean(hu)), float(np.mean(hu > CALCIUM_HU))
        else:
            hu_mean, calc = float("nan"), 0.0
        segs.append(Segment(index=k + 1, length_mm=float(total / n),
                            min_radius_mm=float(r.min()), mean_radius_mm=float(r.mean()),
                            hu_mean=hu_mean, calcified_frac=calc,
                            center=tuple(int(v) for v in sel[len(sel) // 2])))
    return segs


def _shell_hu(image, pts, radii, spacing, margin_mm: float = 1.0) -> np.ndarray:
    """HU of voxels within (radius + margin) of each centerline point: lumen plus wall."""
    sp = np.asarray(spacing, dtype=float)
    vals = []
    for p, r in zip(pts, radii):
        reach = np.ceil((r + margin_mm) / sp).astype(int)
        lo = np.maximum(p - reach, 0)
        hi = np.minimum(p + reach + 1, image.shape)
        vals.append(image[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].ravel())
    return np.concatenate(vals)
