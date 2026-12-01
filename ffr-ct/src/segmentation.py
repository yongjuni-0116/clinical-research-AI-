"""Stage 1: binary coronary artery segmentation with a 3D U-Net (MONAI).

Trained on ImageCAS-style pairs (one CT and one coronary label volume per case).
Works on the CT's native voxel grid so the mask lines up with the image used later.

Usage:
    python -m src.segmentation train --pairs data/imagecas_pairs.csv --out models/seg.pt
    python -m src.segmentation infer --image ct.nii.gz --model models/seg.pt --out mask.nii.gz
pairs CSV columns: image, label
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

HU_RANGE = (-200.0, 800.0)
PATCH = (96, 96, 96)


def build_model():
    from monai.networks.nets import UNet
    return UNet(spatial_dims=3, in_channels=1, out_channels=2,
                channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2)


def _transforms(train: bool):
    from monai import transforms as T
    keys = ["image", "label"]
    base = [T.LoadImaged(keys), T.EnsureChannelFirstd(keys), T.Orientationd(keys, axcodes="LPS"),
            T.ScaleIntensityRanged("image", *HU_RANGE, 0.0, 1.0, clip=True)]
    if not train:
        return T.Compose(base)
    return T.Compose(base + [
        # Vessels are a tiny fraction of the volume: sample most patches on vessel voxels.
        T.RandCropByPosNegLabeld(keys, label_key="label", spatial_size=PATCH, pos=3, neg=1, num_samples=4),
        T.RandFlipd(keys, prob=0.5, spatial_axis=0),
        T.RandShiftIntensityd("image", offsets=0.05, prob=0.5),
    ])


def train(pairs_csv: str, out: str, epochs: int = 200, val_frac: float = 0.1, seed: int = 42) -> None:
    import pandas as pd
    from monai.data import CacheDataset, DataLoader
    from monai.inferers import sliding_window_inference
    from monai.losses import DiceCELoss
    from monai.metrics import DiceMetric

    torch.manual_seed(seed)
    df = pd.read_csv(pairs_csv).sample(frac=1.0, random_state=seed)
    items = [{"image": r.image, "label": r.label} for r in df.itertuples()]
    n_val = max(1, int(len(items) * val_frac))
    tr = CacheDataset(items[n_val:], _transforms(True), cache_rate=0.2)
    va = CacheDataset(items[:n_val], _transforms(False), cache_rate=1.0)
    tl = DataLoader(tr, batch_size=2, shuffle=True, num_workers=4)
    vl = DataLoader(va, batch_size=1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    dice = DiceMetric(include_background=False)
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for b in tl:
            loss = loss_fn(model(b["image"].to(device)), b["label"].to(device))
            optim.zero_grad(); loss.backward(); optim.step()
        if epoch % 5:
            continue
        model.eval()
        with torch.no_grad():
            for b in vl:
                pred = sliding_window_inference(b["image"].to(device), PATCH, 2, model).argmax(1, keepdim=True)
                dice(torch.nn.functional.one_hot(pred[:, 0], 2).permute(0, 4, 1, 2, 3),
                     torch.nn.functional.one_hot(b["label"][:, 0].long().to(device), 2).permute(0, 4, 1, 2, 3))
        score = dice.aggregate().item(); dice.reset()
        print(f"epoch {epoch}  val Dice {score:.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), out)


@torch.no_grad()
def segment(image_path: str, model_path: str) -> np.ndarray:
    """Binary coronary mask as a (z, y, x) array on the image's native grid (LPS)."""
    import SimpleITK as sitk
    from monai.inferers import sliding_window_inference

    img = sitk.DICOMOrient(sitk.ReadImage(image_path), "LPS")
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    lo, hi = HU_RANGE
    x = torch.from_numpy(np.clip((arr - lo) / (hi - lo), 0, 1))[None, None]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device)); model.eval()
    # MONAI works in (x, y, z); SimpleITK arrays are (z, y, x).
    pred = sliding_window_inference(x.permute(0, 1, 4, 3, 2).to(device), PATCH, 2, model)
    return pred.argmax(1)[0].permute(2, 1, 0).cpu().numpy().astype(bool)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--pairs", required=True); t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=200)
    i = sub.add_parser("infer"); i.add_argument("--image", required=True); i.add_argument("--model", required=True)
    i.add_argument("--out", required=True)
    args = p.parse_args()
    if args.cmd == "train":
        train(args.pairs, args.out, args.epochs)
    else:
        import SimpleITK as sitk
        ref = sitk.DICOMOrient(sitk.ReadImage(args.image), "LPS")
        out = sitk.GetImageFromArray(segment(args.image, args.model).astype(np.uint8))
        out.CopyInformation(ref)
        sitk.WriteImage(out, args.out)


if __name__ == "__main__":
    main()
