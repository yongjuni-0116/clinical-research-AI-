"""Data loading, patient-level split and leakage-free imputation for the
PhysioNet/CinC Challenge 2019 sepsis dataset.

Each patient is one pipe-separated file (pXXXXXX.psv) with one row per ICU hour,
40 clinical variables and the challenge label `SepsisLabel` (1 from 6 hours
before Sepsis-3 onset onward).

Imputation (fit on the training split only):
  1. Causal forward fill inside each patient (only past values are used).
  2. Remaining gaps are filled from the k most similar *training* rows,
     where similarity is measured on vital signs. Labels are never used.
  3. Anything still missing falls back to the training median.
An observed/missing mask is kept as an extra input feature.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets",
]
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
FEATURES = VITALS + LABS + DEMOGRAPHICS  # 40 variables = 40 graph nodes
LABEL = "SepsisLabel"

# Vitals used to find similar patients-hours (EtCO2 is almost always missing).
SIMILARITY_FEATURES = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]


def load_patients(data_dir: str) -> dict[str, pd.DataFrame]:
    """Read every .psv file under data_dir (training_setA and training_setB)."""
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.psv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .psv files found under {data_dir}")
    return {os.path.basename(f)[:-4]: pd.read_csv(f, sep="|") for f in files}


def split_patients(
    patients: dict[str, pd.DataFrame], val_size: float, test_size: float, seed: int
) -> tuple[list[str], list[str], list[str]]:
    """Patient-level split, stratified by whether the patient ever becomes septic."""
    ids = np.array(list(patients))
    septic = np.array([int(patients[i][LABEL].max()) for i in ids])
    train_ids, rest_ids, _, rest_y = train_test_split(
        ids, septic, test_size=val_size + test_size, stratify=septic, random_state=seed
    )
    val_ids, test_ids = train_test_split(
        rest_ids,
        test_size=test_size / (val_size + test_size),
        stratify=rest_y,
        random_state=seed,
    )
    return list(train_ids), list(val_ids), list(test_ids)


@dataclass
class Imputer:
    """Similarity-based imputer fitted on training patients only."""

    k: int = 10
    max_reference_rows: int = 200_000
    seed: int = 0

    def fit(self, train: dict[str, pd.DataFrame]) -> "Imputer":
        rows = pd.concat([self._ffill(df) for df in train.values()], ignore_index=True)
        self.median_ = rows[FEATURES].median().fillna(0.0)

        if len(rows) > self.max_reference_rows:
            rows = rows.sample(self.max_reference_rows, random_state=self.seed)
        self.reference_ = rows[FEATURES].to_numpy(dtype=np.float32)

        sim = rows[SIMILARITY_FEATURES].fillna(self.median_[SIMILARITY_FEATURES])
        self.sim_mean_ = sim.mean()
        self.sim_std_ = sim.std().replace(0, 1.0)
        self.nn_ = NearestNeighbors(n_neighbors=self.k).fit(self._sim_matrix(sim))
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (values, observed_mask), both shaped (T, 40)."""
        mask = df[FEATURES].notna().to_numpy(dtype=np.float32)
        filled = self._ffill(df)[FEATURES]
        values = filled.to_numpy(dtype=np.float32)

        missing_rows = np.isnan(values).any(axis=1)
        if missing_rows.any():
            sim = filled.loc[missing_rows, SIMILARITY_FEATURES].fillna(
                self.median_[SIMILARITY_FEATURES]
            )
            _, idx = self.nn_.kneighbors(self._sim_matrix(sim))
            # Mean of the neighbours' observed values; NaN if no neighbour has one.
            with np.errstate(invalid="ignore"), _quiet_nanmean():
                neighbour_mean = np.nanmean(self.reference_[idx], axis=1)
            block = values[missing_rows]
            gaps = np.isnan(block)
            block[gaps] = neighbour_mean[gaps]
            values[missing_rows] = block

        still_missing = np.isnan(values)
        if still_missing.any():
            values[still_missing] = np.take(
                self.median_.to_numpy(dtype=np.float32), np.where(still_missing)[1]
            )
        return values, mask

    @staticmethod
    def _ffill(df: pd.DataFrame) -> pd.DataFrame:
        return df.ffill()  # one patient per frame, so this never crosses patients

    def _sim_matrix(self, sim: pd.DataFrame) -> np.ndarray:
        return ((sim - self.sim_mean_) / self.sim_std_).to_numpy(dtype=np.float32)


class _quiet_nanmean:
    """Silence 'Mean of empty slice' warnings from np.nanmean."""

    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore", category=RuntimeWarning)

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


@dataclass
class Normalizer:
    """Per-variable z-score, statistics from the training split only."""

    def fit(self, train_values: list[np.ndarray]) -> "Normalizer":
        stacked = np.concatenate(train_values, axis=0)
        self.mean_ = stacked.mean(axis=0)
        self.std_ = stacked.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean_) / self.std_).astype(np.float32)


def build_sequences(
    patients: dict[str, pd.DataFrame],
    ids: list[str],
    imputer: Imputer,
    normalizer: Normalizer | None = None,
) -> list[dict]:
    """Turn patients into model inputs: node features (T, 40, 2) and labels (T,)."""
    out = []
    for pid in ids:
        df = patients[pid]
        values, mask = imputer.transform(df)
        if normalizer is not None:
            values = normalizer.transform(values)
        nodes = np.stack([values, mask], axis=-1)  # (T, 40, 2): value + observed flag
        out.append(
            {
                "id": pid,
                "x": nodes.astype(np.float32),
                "y": df[LABEL].to_numpy(dtype=np.float32),
            }
        )
    return out
