"""Reduced-order CFD FFR on synthetic vessels. Run with: python -m pytest tests/"""
import numpy as np
import pytest

from src.cfd_ffr import lesion_ffr, simulate_vessel
from src.pipeline import analyse_case
from src.synthetic import make_case

FINE = (0.3, 0.3, 0.3)  # the CFD needs a finely resolved throat


def _lad(lad_stenosis):
    c = make_case(lad_stenosis=lad_stenosis, spacing=FINE)
    a = analyse_case(c["image"], c["mask"], c["spacing"])
    return a, simulate_vessel(a.paths["LM_LAD"], a.radii, c["spacing"])


def test_pressure_only_falls_along_vessel():
    _, r = _lad((0.45, 0.7, 6.0))
    assert np.all(np.diff(r.ffr_along) <= 1e-9)
    assert len(r.ffr_segments) == 20


def test_normal_vessel_ffr_near_one():
    _, r = _lad(None)
    assert r.ffr_segments[-1] > 0.95


@pytest.mark.parametrize("sev,expect_below", [(0.5, None), (0.8, 0.80)])
def test_ffr_falls_with_severity(sev, expect_below):
    a, r = _lad((0.45, sev, 8.0 if sev > 0.6 else 6.0))
    les = a.lesions[0]
    value = lesion_ffr(r, les.end_segment)
    if expect_below is None:
        assert value > 0.90
    else:
        assert value < expect_below


def test_severe_lower_than_moderate():
    a1, r1 = _lad((0.45, 0.6, 6.0))
    a2, r2 = _lad((0.45, 0.8, 6.0))
    assert lesion_ffr(r2, a2.lesions[0].end_segment) < lesion_ffr(r1, a1.lesions[0].end_segment)
