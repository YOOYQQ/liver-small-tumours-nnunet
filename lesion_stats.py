"""
Count and size the lesions in an nnU-Net labelsTr folder, before any training.

Each connected region of the chosen label (26-connectivity in 3D) counts as one lesion. Size is given as
volume (mm^3, using the voxel spacing) and equivalent sphere diameter (mm).

Regions smaller than --min-voxels or --min-diam are treated as annotation specks: they are listed in the CSV
(kept = 0) but left out of the counts. Default thresholds: 10 voxels and 3 mm.

Usage (nnU-Net environment active; SimpleITK comes with nnunetv2):
    python lesion_stats.py --dataset Dataset003_Liver --label 2      # liver tumours
    python lesion_stats.py --dataset Dataset006_Lung --label 1       # lung tumours

Writes results/gt_lesions_<dataset>.csv (one row per region) and results/gt_cases_<dataset>.csv (one row per case).
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

RAW = Path(r"D:/nnUNet/nnUNet_raw")
OUT_DIR = Path(__file__).resolve().parent / "results"
STRUCTURE = np.ones((3, 3, 3), dtype=int)  # 26-connectivity
GROUPS = [("<10 mm", 0, 10), ("10-20 mm", 10, 20), ("20-30 mm", 20, 30), (">=30 mm", 30, 1e9)]


def group_of(d):
    for name, lo, hi in GROUPS:
        if lo <= d < hi:
            return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="e.g. Dataset003_Liver")
    ap.add_argument("--label", type=int, required=True, help="label value of the lesion class (Liver tumour = 2)")
    ap.add_argument("--min-voxels", type=int, default=10)
    ap.add_argument("--min-diam", type=float, default=3.0, help="mm")
    args = ap.parse_args()

    labels_dir = RAW / args.dataset / "labelsTr"
    files = sorted(labels_dir.glob("*.nii.gz"))
    assert files, f"No label files found in {labels_dir}"
    OUT_DIR.mkdir(exist_ok=True)

    lesion_rows, case_rows = [], []
    for i, f in enumerate(files, 1):
        img = sitk.ReadImage(str(f))
        arr = sitk.GetArrayFromImage(img) == args.label     # z, y, x
        spacing = img.GetSpacing()                          # x, y, z (mm)
        voxel_mm3 = float(np.prod(spacing))
        lab, n = ndimage.label(arr, structure=STRUCTURE)
        sizes = ndimage.sum(arr, lab, index=range(1, n + 1)) if n else []
        case = f.name.replace(".nii.gz", "")
        kept = 0
        for k, s in enumerate(sizes, start=1):
            vol = float(s) * voxel_mm3
            diam = (6 * vol / np.pi) ** (1 / 3)
            keep = int(s >= args.min_voxels and diam >= args.min_diam)
            kept += keep
            lesion_rows.append({"case": case, "lesion_id": k, "voxels": int(s), "volume_mm3": round(vol, 1),
                                "diameter_mm": round(diam, 1), "size_group": group_of(diam), "kept": keep})
        case_rows.append({"case": case, "n_regions": n, "n_lesions_kept": kept,
                          "spacing_x_mm": round(spacing[0], 3), "spacing_z_mm": round(spacing[2], 3),
                          "shape_zyx": "x".join(map(str, arr.shape))})
        if i % 20 == 0:
            print(f"  read {i}/{len(files)}")

    tag = args.dataset
    for name, rows in [(f"gt_lesions_{tag}.csv", lesion_rows), (f"gt_cases_{tag}.csv", case_rows)]:
        if rows:
            with open(OUT_DIR / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    kept_rows = [r for r in lesion_rows if r["kept"]]
    per_case = np.array([r["n_lesions_kept"] for r in case_rows])
    print(f"\n{tag}, label {args.label}: {len(case_rows)} cases")
    print(f"Regions: {len(lesion_rows)}   annotation specks removed (<{args.min_voxels} voxels or "
          f"<{args.min_diam} mm): {len(lesion_rows) - len(kept_rows)}   lesions kept: {len(kept_rows)}")
    print("Cases by number of kept lesions:", dict(sorted(Counter(per_case.tolist()).items())))
    if kept_rows:
        d = np.array([r["diameter_mm"] for r in kept_rows])
        print(f"Kept lesion diameter (mm): min {d.min():.1f}, median {np.median(d):.1f}, max {d.max():.1f}")
    print("Kept lesions per size group:")
    for name, _, _ in GROUPS:
        print(f"  {name:<9} {sum(r['size_group'] == name for r in kept_rows)}")
    print(f"\nSaved: {OUT_DIR / f'gt_lesions_{tag}.csv'}\n       {OUT_DIR / f'gt_cases_{tag}.csv'}")


if __name__ == "__main__":
    main()
