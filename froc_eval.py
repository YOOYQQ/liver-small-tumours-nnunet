"""
FROC, step 1: tumour detections and false positives at many probability thresholds, per case.

For each threshold t, the prediction is "tumour probability >= t". Tumours, specks, sizes, detection and false
positives are defined exactly as in lesion_eval_3d.py:
  - tumour         = connected region of label 2 (26-connectivity), >= 10 voxels and >= 3 mm
  - detected       = touched by at least one predicted voxel
  - false positive = predicted region of >= 10 voxels that touches no tumour voxel
Very low thresholds let regions merge; froc_compare.py leaves those points out.

Reads probs/<config>/fold_<f>/<case>.npz (from shrink_probabilities.py) and the labels in nnUNet_raw.
Writes results/liver_froc_per_case.csv (one row per configuration, case and threshold). No GPU.

Usage:
    python froc_eval.py
    python froc_eval.py --configs 3d_lowres 3d_fullres 3d_cascade_fullres
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from lesion_eval_3d import GROUP_NAMES, OUT_DIR, RAW, STRUCTURE, group_of, read

THRESHOLDS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999]


def bounding_box(mask):
    found = ndimage.find_objects(mask.astype(np.uint8))
    return found[0] if found else None


def load_prob(path):
    """Full-size uint16 volume of the tumour probability (65535 = 1)."""
    with np.load(path) as d:
        prob, offset, shape = d["prob"], d["offset"], d["shape"]
    full = np.zeros(tuple(shape), np.uint16)
    full[tuple(slice(o, o + n) for o, n in zip(offset, prob.shape))] = prob
    return full


def eval_case(gt, prob, spacing, thresholds, args):
    """One dict per threshold: detected and total tumours per size group, and the false-positive count."""
    voxel_mm3 = float(np.prod(spacing))
    box = bounding_box(gt | (prob > 0))
    if box is None:
        gt, prob = gt[:1, :1, :1], prob[:1, :1, :1]
    else:
        gt, prob = gt[box], prob[box]                       # same result, much faster

    gt_lab, n = ndimage.label(gt, structure=STRUCTURE)
    gt_size = np.bincount(gt_lab.ravel(), minlength=n + 1)
    tumours = []                                            # (region number, size group) of the tumours that count
    for k in range(1, n + 1):
        diam = (6 * gt_size[k] * voxel_mm3 / np.pi) ** (1 / 3)
        if gt_size[k] >= args.min_voxels and diam >= args.min_diam:
            tumours.append((k, group_of(diam)))

    rows = []
    for t in thresholds:
        pred = prob >= t * 65535
        pr_lab, m = ndimage.label(pred, structure=STRUCTURE)
        pr_size = np.bincount(pr_lab.ravel(), minlength=m + 1)
        overlap = gt & pred
        hit = np.zeros(n + 1, bool)
        hit[np.unique(gt_lab[overlap])] = True              # tumours touched by the prediction
        is_fp = pr_size >= args.min_pred_voxels
        is_fp[0] = False
        is_fp[np.unique(pr_lab[overlap])] = False           # regions that touch a tumour
        row = {"threshold": t, "n_fp": int(is_fp.sum())}
        for g in GROUP_NAMES:
            chosen = [k for k, group in tumours if g == "all" or group == g]
            row[f"n {g}"] = len(chosen)
            row[f"detected {g}"] = int(hit[chosen].sum())
        rows.append(row)
    return rows


def check_folds(probs, configs, folds):
    """Stop if a case is in another validation fold than in the published tables: its model would have seen it."""
    table = OUT_DIR / "liver_eval_per_case.csv"
    if not table.exists():
        return
    with open(table, encoding="utf-8") as fh:
        published = {r["case"]: int(r["fold"]) for r in csv.DictReader(fh)}
    for cfg in configs:
        for fold in folds:
            for f in (probs / cfg / f"fold_{fold}").glob("*.npz"):
                assert published.get(f.stem) == fold, (f"{cfg}: {f.stem} is in fold {fold} here but in fold "
                                                       f"{published.get(f.stem)} in {table.name}. Different split!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset003_Liver")
    ap.add_argument("--label", type=int, default=2)
    ap.add_argument("--configs", nargs="+", default=["3d_lowres", "3d_fullres"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--probs", type=Path, default=Path(__file__).resolve().parent / "probs")
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--min-voxels", type=int, default=10)
    ap.add_argument("--min-diam", type=float, default=3.0)
    ap.add_argument("--min-pred-voxels", type=int, default=10)
    args = ap.parse_args()

    check_folds(args.probs, args.configs, args.folds)
    rows, t0 = [], time.time()
    for cfg in args.configs:
        for fold in args.folds:
            files = sorted((args.probs / cfg / f"fold_{fold}").glob("*.npz"))
            assert files, f"No files in {args.probs / cfg / f'fold_{fold}'}"
            for f in files:
                gt, spacing = read(args.raw / args.dataset / "labelsTr" / f"{f.stem}.nii.gz", args.label)
                prob = load_prob(f)
                assert prob.shape == gt.shape, f"Shape mismatch {f.stem}: {prob.shape} vs {gt.shape}"
                for r in eval_case(gt, prob, spacing, THRESHOLDS, args):
                    rows.append({"config": cfg, "fold": fold, "case": f.stem, **r})
            print(f"  {cfg} fold {fold}: {len(files)} cases  ({time.time() - t0:.0f} s)", flush=True)

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "liver_froc_per_case.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {out}\nNext: python froc_compare.py")


if __name__ == "__main__":
    main()
