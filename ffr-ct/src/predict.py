"""Lesion-level FFR report for one CT.

Usage:
    python -m src.predict --image ct.nii.gz --mask coronary_mask.nii.gz \
        --results results/ --sex M --age 63 --hba1c 6.8 --hb 13.1
(omit --mask to segment with --seg-model)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .config import FFR_ISCHEMIA, GRAY_ZONE
from .features import clinical_vector
from .ffr_model import FFRNet
from .io_utils import load_volume
from .pipeline import analyse_case
from .train_ffr import Scaler, raw_tabular


def recommendation(ffr: float, warnings: list[str]) -> str:
    if warnings or GRAY_ZONE[0] <= ffr <= GRAY_ZONE[1]:
        return "침습적 FFR 권고"
    return "유의 협착 가능성 높음" if ffr <= FFR_ISCHEMIA else "유의 협착 가능성 낮음"


def report(image, mask, spacing, clinical: dict, results_dir: str) -> dict:
    case = analyse_case(image, mask, spacing)
    with open(os.path.join(results_dir, "scaler.json")) as f:
        sc = json.load(f)
    scaler = Scaler(); scaler.mean, scaler.std = np.array(sc["mean"]), np.array(sc["std"])
    model = FFRNet(len(sc["fields"]))
    model.load_state_dict(torch.load(os.path.join(results_dir, "ffr_model.pt"), map_location="cpu"))
    model.eval()

    clin = clinical_vector(clinical)
    lesions = []
    for les, patch, tab in zip(case.lesions, case.patches, case.tabular):
        x = scaler.transform(np.array([raw_tabular({"tabular": tab, "clinical": clin})], dtype=float))
        with torch.no_grad():
            ffr, logit = model(torch.from_numpy(patch)[None, None], torch.from_numpy(x))
        ffr = float(ffr[0])
        lesions.append({**les.to_dict(), "pred_ffr": round(ffr, 3),
                        "prob_ffr_le_0_80": round(float(torch.sigmoid(logit)[0]), 3),
                        "recommendation": recommendation(ffr, case.warnings)})
    vessels_without_lesion = [v for v in case.segments if not any(l["vessel"] == v for l in lesions)]
    return {"lesions": lesions,
            "no_significant_stenosis": vessels_without_lesion,
            "stenosis_by_segment": case.stenosis,
            "warnings": case.warnings}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--mask", default=None)
    p.add_argument("--seg-model", default=None)
    p.add_argument("--results", required=True)
    p.add_argument("--sex"); p.add_argument("--age", type=float)
    p.add_argument("--hba1c", type=float); p.add_argument("--hb", type=float)
    args = p.parse_args()

    image, spacing = load_volume(args.image)
    if args.mask:
        mask = load_volume(args.mask)[0] > 0
    else:
        from .segmentation import segment
        mask = segment(args.image, args.seg_model)  # same LPS grid as load_volume
    clinical = {"sex": args.sex, "age": args.age, "hba1c": args.hba1c, "hb": args.hb}
    print(json.dumps(report(image, mask, spacing, clinical, args.results), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
