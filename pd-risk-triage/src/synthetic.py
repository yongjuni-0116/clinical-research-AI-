"""Synthetic records for checking that the pipeline runs end to end.

These are template sentences, not patient data. Never report performance on them.

Usage:
    python -m src.synthetic --out data/synthetic.jsonl --n-patients 60
"""
from __future__ import annotations

import argparse
import json
import random

TEMPLATES = {
    4: ["투석액이 뿌옇게 나와요", "배가 아프고 열이 나요", "숨이 차고 어지러워요"],
    3: ["출구부에 고름이 조금 나와요", "줄이 빠진 것 같아요", "물이 안 빠지고 다리가 부었어요"],
    2: ["출구부가 살짝 빨개요", "며칠째 변비가 있어요", "배액이 평소보다 조금 느려요"],
    1: ["드레싱은 몇 번 갈아야 하나요?", "교환할 때 손 씻는 순서가 궁금해요", "식단은 어떻게 해야 하나요?"],
    0: ["다음 외래 예약이 언제인가요?", "투석액 배송 날짜 바꿀 수 있나요?", "앱 비밀번호를 잊었어요"],
}


def make(n_patients: int, per_patient: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for p in range(n_patients):
        for _ in range(per_patient):
            label = rng.choices(range(5), weights=[3, 3, 2, 1.5, 1])[0]
            has_cbc = rng.random() < 0.8
            records.append({
                "patient_id": f"SYN{p:04d}",
                "message": rng.choice(TEMPLATES[label]),
                "label": label,
                "cbc": {"WBC": round(rng.gauss(7 + label, 1.5), 1), "NEUT_PCT": round(rng.gauss(60 + 3 * label, 8)),
                        "LYMPH_PCT": round(rng.gauss(28, 6)), "HB": round(rng.gauss(10.5, 1.2), 1),
                        "HCT": round(rng.gauss(32, 3)), "PLT": round(rng.gauss(220, 50))} if has_cbc else None,
                "cbc_days_ago": rng.randint(1, 90) if has_cbc else None,
                "image_path": None,
            })
    return records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n-patients", type=int, default=60)
    p.add_argument("--per-patient", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    with open(args.out, "w", encoding="utf-8") as f:
        for r in make(args.n_patients, args.per_patient, args.seed):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
