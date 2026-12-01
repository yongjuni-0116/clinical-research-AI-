"""Geometry tests on a synthetic coronary tree. Run with: python -m pytest tests/"""
import numpy as np
import pytest

from src.centerline import arc_length
from src.config import N_SEGMENTS
from src.extract import match_lesion
from src.metrics import ffr_metrics
from src.pipeline import analyse_case
from src.synthetic import make_case


@pytest.fixture(scope="module")
def case():
    c = make_case(lad_stenosis=(0.45, 0.7, 5.0), rca_stenosis=None)
    return c, analyse_case(c["image"], c["mask"], c["spacing"])


def test_three_vessels_found(case):
    _, a = case
    assert set(a.segments) == {"LM_LAD", "LCX", "RCA"}
    assert a.warnings == []


def test_twenty_equal_segments(case):
    _, a = case
    for segs in a.segments.values():
        assert len(segs) == N_SEGMENTS
        lengths = [s.length_mm for s in segs]
        assert max(lengths) - min(lengths) < 1e-6


def test_lad_is_anterior(case):
    c, a = case
    from src.vessel_labeling import label_vessels
    t = label_vessels(c["mask"], c["spacing"])
    # LPS: smaller y = more anterior. LAD ends anterior to LCX.
    assert t.paths["LM_LAD"][-1][1] < t.paths["LCX"][-1][1]


def test_lad_stenosis_detected_only_there(case):
    _, a = case
    assert [l.vessel for l in a.lesions] == ["LM_LAD"]
    les = a.lesions[0]
    assert 9 <= les.worst_segment <= 13          # stenosis placed ~mid LAD
    assert les.max_stenosis >= 0.5


def test_patch_and_features(case):
    _, a = case
    assert a.patches[0].shape == (32, 32, 32)
    centre = a.patches[0][:, 14:18, 14:18].mean()
    edge = a.patches[0][:, :4, :4].mean()
    assert centre > edge                         # lumen is bright, surroundings dark
    assert a.tabular[0]["vessel_LM_LAD"] == 1.0
    assert a.tabular[0]["distal_length_mm"] > 0


def test_match_lesion_prefers_upstream(case):
    _, a = case
    les = a.lesions[0]
    assert match_lesion(a.lesions, "LM_LAD", les.worst_segment + 3) is les
    assert match_lesion(a.lesions, "RCA", 10) is None


def test_ffr_metrics_counts_false_negatives():
    true = np.array([0.70, 0.78, 0.90, 0.95])
    pred = np.array([0.72, 0.84, 0.88, 0.93])   # second lesion missed
    m = ffr_metrics(true, pred)
    assert m["false_negatives"] == 1 and m["sensitivity"] == 0.5 and m["specificity"] == 1.0
