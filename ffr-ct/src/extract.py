"""Build lesion-level training records from CT cases and invasive FFR measurements.

Inputs
  --cases   CSV: case_id, image, mask, sex, age, hba1c, hb
            (mask = coronary segmentation from src.segmentation or manual)
  --ffr     CSV: case_id, vessel (LM_LAD | LCX | RCA), ffr, segment (optional)
            `segment` = 1-20 position of the pressure wire, if known from the cath report

Each FFR measurement is matched to a detected lesion in the same vessel: the lesion whose
narrowest segment lies proximal to and nearest the wire position, else the most severe
lesion. Unmatched measurements are written to unmatched.csv for manual review; they also
count as missed lesions when reporting detection sensitivity.

Usage:
    python -m src.extract --cases data/cases.csv --ffr data/ffr.csv --out data/records
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from .features import clinical_vector
from .io_utils import load_volume
from .pipeline import analyse_case


def match_lesion(lesions, vessel: str, wire_segment: float | None):
    cands = [l for l in lesions if l.vessel == vessel]
    if not cands:
        return None
    if wire_segment is not None and not np.isnan(wire_segment):
        upstream = [l for l in cands if l.worst_segment <= wire_segment]
        pool = upstream or cands
        return min(pool, key=lambda l: abs(wire_segment - l.worst_segment))
    return max(cands, key=lambda l: l.max_stenosis)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", required=True)
    p.add_argument("--ffr", required=True)
    p.add_argument("--out", default="data/records")
    args = p.parse_args()

    os.makedirs(os.path.join(args.out, "patches"), exist_ok=True)
    cases = pd.read_csv(args.cases)
    ffr = pd.read_csv(args.ffr)
    records, unmatched = [], []
    for _, case in cases.iterrows():
        image, spacing = load_volume(case["image"])
        mask, _ = load_volume(case["mask"])
        result = analyse_case(image, mask > 0, spacing)
        clin = clinical_vector(case.to_dict())
        for _, m in ffr[ffr["case_id"] == case["case_id"]].iterrows():
            seg = m.get("segment")
            les = match_lesion(result.lesions, m["vessel"], float(seg) if pd.notna(seg) else None)
            if les is None:
                unmatched.append({**m.to_dict(), "reason": "no lesion detected in vessel"})
                continue
            i = result.lesions.index(les)
            patch_path = os.path.join(args.out, "patches", f"{case['case_id']}_{m['vessel']}_{les.worst_segment}.npy")
            np.save(patch_path, result.patches[i])
            records.append({"case_id": case["case_id"], "vessel": m["vessel"], "ffr": float(m["ffr"]),
                            "patch": patch_path, "lesion": les.to_dict(),
                            "tabular": result.tabular[i], "clinical": clin,
                            "warnings": result.warnings})
        print(f"{case['case_id']}: {len(result.lesions)} lesions, warnings={result.warnings}")

    with open(os.path.join(args.out, "records.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    pd.DataFrame(unmatched).to_csv(os.path.join(args.out, "unmatched.csv"), index=False)
    print(f"{len(records)} records, {len(unmatched)} unmatched measurements")


if __name__ == "__main__":
    main()
