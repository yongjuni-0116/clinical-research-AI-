"""Reading CT volumes (NIfTI, NRRD, DICOM folders) as (z, y, x) arrays in LPS."""
from __future__ import annotations

import os

import numpy as np


def load_volume(path: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    import SimpleITK as sitk

    if os.path.isdir(path):  # DICOM series
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(path))
        img = reader.Execute()
    else:
        img = sitk.ReadImage(path)
    img = sitk.DICOMOrient(img, "LPS")
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (z, y, x)
    sx, sy, sz = img.GetSpacing()
    return arr, (sz, sy, sx)
