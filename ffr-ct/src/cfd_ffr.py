"""Reduced-order (1D) CFD estimate of FFR along each vessel, for use as training labels
when there are not enough invasive FFR measurements.

Model (per vessel, along its centerline):
  * pressure losses per step
        viscous (Poiseuille):            dP = 8 mu Q dl / (pi r^4)
        expansion (Borda-Carnot):        dP = K_exp * rho / 2 * (v_in - v_out)^2   when lumen widens
    contractions are treated as lossless (Bernoulli, recovered downstream)
  * flow decreases distally as side branches take blood: Q(s) = Q_in * (r_ref(s) / r_ref(0))^(7/3)
    (diameter-flow scaling of coronary trees, on the healthy reference radius)
  * the outlet drains through a microvascular resistance R into venous pressure Pv;
    R is set so that the *healthy* vessel (reference radii) carries the assumed
    hyperaemic flow. With the real (stenosed) radii, Q_in is solved from
        Pa - Pv = a Q_in + b Q_in^2 + R f_end Q_in
  * FFR(s) = P(s) / Pa

The result depends strongly on the lumen radius at the throat: at 0.5 mm voxels a
severe stenosis looks milder and its FFR comes out too high. Run it on a lumen
segmented at <= 0.3 mm (or on a smoothed surface mesh) before using it as a label.

This is a screening-grade surrogate for full 3D CFD (e.g. SimVascular, OpenFOAM, which
can replace `simulate_vessel` without changing the rest of the pipeline). Its parameters,
especially HYPEREMIC_VELOCITY and K_EXP, must be calibrated against invasive FFR.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import theilslopes

from .centerline import arc_length
from .config import N_SEGMENTS

MMHG = 133.322            # Pa
MU = 0.0035               # blood viscosity, Pa s
RHO = 1060.0              # blood density, kg/m^3
PA_MMHG = 93.0            # mean aortic pressure at hyperaemia
PV_MMHG = 5.0             # venous pressure
HYPEREMIC_VELOCITY = 0.30  # m/s, mean velocity at the healthy inlet (calibrate)
K_EXP = 1.0               # expansion loss coefficient (1.0 = Borda-Carnot)


@dataclass
class CFDResult:
    ffr_along: np.ndarray       # FFR at every centerline point
    ffr_segments: np.ndarray    # FFR at the distal end of each of the 20 segments
    inlet_flow_ml_s: float
    s_mm: np.ndarray


def _reference(s: np.ndarray, r: np.ndarray) -> np.ndarray:
    slope, intercept, _, _ = theilslopes(r, s)
    ref = intercept + slope * s
    return np.maximum(ref, r.max() * 0.2)


def _loss_coefficients(r_m: np.ndarray, dl_m: np.ndarray, flow_frac: np.ndarray):
    """Pressure drop up to each point = a_i * Q_in + b_i * Q_in^2 (cumulative)."""
    area = np.pi * r_m ** 2
    visc = 8 * MU * flow_frac[1:] * dl_m / (np.pi * r_m[1:] ** 4)
    vel = flow_frac / area  # velocity per unit Q_in
    # Borda-Carnot applies to a whole expansion (throat -> widest point downstream),
    # not to each small step, or a gradual expansion would lose almost nothing.
    exp_loss = np.zeros(len(r_m) - 1)
    i = 0
    while i < len(area) - 1:
        if area[i + 1] > area[i]:
            j = i
            while j < len(area) - 1 and area[j + 1] >= area[j]:
                j += 1
            exp_loss[j - 1] = K_EXP * RHO / 2 * max(vel[i] - vel[j], 0.0) ** 2
            i = j
        else:
            i += 1
    a = np.concatenate([[0.0], np.cumsum(visc)])
    b = np.concatenate([[0.0], np.cumsum(exp_loss)])
    return a, b


def simulate_vessel(path: list[tuple], radii_map: np.ndarray, spacing,
                    n_segments: int = N_SEGMENTS) -> CFDResult:
    s_mm = arc_length(path, spacing)
    r_mm = median_filter(radii_map[tuple(np.asarray(path).T)], size=3, mode="nearest")
    r_mm = np.maximum(r_mm, 0.15)
    ref_mm = _reference(s_mm, r_mm)

    dl = np.diff(s_mm) * 1e-3
    # Branches take flow distally (Q ~ D^(7/3)). Floor at 0.2 so a noisy distal tip
    # does not starve the whole vessel.
    flow_frac = np.maximum((ref_mm / ref_mm[0]) ** (7 / 3), 0.2)
    pa, pv = PA_MMHG * MMHG, PV_MMHG * MMHG

    # Microvascular resistance from the healthy vessel at the assumed hyperaemic flow.
    q_healthy = HYPEREMIC_VELOCITY * np.pi * (ref_mm[0] * 1e-3) ** 2
    a_ref, b_ref = _loss_coefficients(ref_mm * 1e-3, dl, flow_frac)
    drop_ref = a_ref[-1] * q_healthy + b_ref[-1] * q_healthy ** 2
    r_micro = max(pa - pv - drop_ref, 1.0) / (q_healthy * flow_frac[-1])

    # Real geometry: solve b Q^2 + (a + R f_end) Q - (Pa - Pv) = 0 for Q_in > 0.
    a, b = _loss_coefficients(r_mm * 1e-3, dl, flow_frac)
    A, B, C = b[-1], a[-1] + r_micro * flow_frac[-1], -(pa - pv)
    q = (-B + np.sqrt(B * B - 4 * A * C)) / (2 * A) if A > 0 else -C / B

    pressure = pa - (a * q + b * q ** 2)
    ffr = np.clip(pressure / pa, 0.0, 1.0)
    edges = np.linspace(0, s_mm[-1], n_segments + 1)[1:]
    seg_ffr = np.interp(edges, s_mm, ffr)
    return CFDResult(ffr_along=ffr, ffr_segments=seg_ffr, inlet_flow_ml_s=float(q * 1e6), s_mm=s_mm)


def lesion_ffr(result: CFDResult, end_segment: int, next_lesion_start: int | None = None,
               margin: int = 3) -> float:
    """FFR distal to a lesion, where an invasive pressure wire would sit.

    Pressure is lost over the whole post-stenotic expansion, not at the throat, so the
    value is read `margin` segments past the lesion, but before the next lesion starts.
    """
    n = len(result.ffr_segments)
    stop = min(end_segment + margin, n)
    if next_lesion_start is not None:
        stop = max(min(stop, next_lesion_start - 1), end_segment)
    return float(result.ffr_segments[stop - 1])
