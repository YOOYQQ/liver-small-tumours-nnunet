"""
Lesion-level evaluation of nnU-Net 3D predictions (5-fold cross-validation), per tumour size group.

For every configuration (default 3d_lowres and 3d_fullres) and fold, reads the validation predictions that
nnU-Net saved during training and compares them with the ground truth in nnUNet_raw/<dataset>/labelsTr.

Definitions (same as lesion_stats.py):
  - lesion        = connected region of the label (26-connectivity in 3D)
  - size          = equivalent sphere diameter (mm), from voxel count and voxel spacing
  - specks        = GT regions < --min-voxels or < --min-diam: not counted as lesions; a prediction that
                    touches only a speck is ignored (neither hit nor false positive)
  - detected_any  = a GT lesion touched by at least one predicted voxel
  - detected_iou50= IoU between the GT lesion and all predicted regions touching it >= 0.5
  - false positive= predicted region of >= --min-pred-voxels that touches no GT tumour voxel

Usage (nnU-Net environment active):
    python lesion_eval_3d.py
    python lesion_eval_3d.py --configs 3d_lowres 3d_fullres --folds 0 1 2 3 4

Writes to results/:
    liver_eval_per_lesion.csv   one row per GT lesion per configuration
    liver_eval_per_case.csv     one row per case per configuration
    liver_eval_summary.csv      sensitivity and FP per configuration and size group (pooled and fold mean/SD)
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage, stats

RAW = Path(r"D:/nnUNet/nnUNet_raw")
RESULTS = Path(r"D:/nnUNet/nnUNet_results")
OUT_DIR = Path(__file__).resolve().parent / "results"
STRUCTURE = np.ones((3, 3, 3), dtype=int)  # 26-connectivity
GROUPS = [("<10 mm", 0, 10), ("10-20 mm", 10, 20), ("20-30 mm", 20, 30), (">=30 mm", 30, 1e9)]
GROUP_NAMES = [g[0] for g in GROUPS] + ["all"]


def group_of(d):
    for name, lo, hi in GROUPS:
        if lo <= d < hi:
            return name


def read(path, label):
    img = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(img) == label, img.GetSpacing()  # array z,y,x ; spacing x,y,z


def eval_case(gt, pred, spacing, args):
    """Returns (list of GT lesion dicts, number of FP regions)."""
    voxel_mm3 = float(np.prod(spacing))
    both = gt | pred
    if not both.any():
        return [], 0
    # crop to the box holding all tumour voxels (GT or predicted): same result, much faster
    box = ndimage.find_objects(both.astype(np.uint8))[0]
    offset = [s.start for s in box]
    gt, pred = gt[box], pred[box]

    gt_lab, n = ndimage.label(gt, structure=STRUCTURE)
    pr_lab, m = ndimage.label(pred, structure=STRUCTURE)
    gt_size = np.bincount(gt_lab.ravel(), minlength=n + 1)
    pr_size = np.bincount(pr_lab.ravel(), minlength=m + 1)

    # overlap of every (GT region, predicted region) pair
    ov = (gt_lab > 0) & (pr_lab > 0)
    key = gt_lab[ov].astype(np.int64) * (m + 1) + pr_lab[ov]
    pairs, counts = np.unique(key, return_counts=True)
    g_idx, p_idx = pairs // (m + 1), pairs % (m + 1)
    inter = np.bincount(g_idx, weights=counts, minlength=n + 1)
    pred_touch = np.bincount(g_idx, weights=pr_size[p_idx], minlength=n + 1)

    lesions = []
    boxes = ndimage.find_objects(gt_lab)
    for k in range(1, n + 1):
        vol = gt_size[k] * voxel_mm3
        diam = (6 * vol / np.pi) ** (1 / 3)
        if gt_size[k] < args.min_voxels or diam < args.min_diam:
            continue  # annotation speck
        union = gt_size[k] + pred_touch[k] - inter[k]
        iou = inter[k] / union if union else 0.0
        b = boxes[k - 1]
        lesions.append({
            "lesion_key": "-".join(str(b[a].start + offset[a]) for a in range(3)),  # bbox corner, full volume
            "voxels": int(gt_size[k]), "diameter_mm": round(diam, 1), "size_group": group_of(diam),
            "detected_any": int(inter[k] > 0), "iou": round(float(iou), 3), "detected_iou50": int(iou >= 0.5)})

    touching = set(p_idx.tolist())  # predicted regions touching any GT tumour voxel (specks included)
    n_fp = sum(1 for p in range(1, m + 1) if p not in touching and pr_size[p] >= args.min_pred_voxels)
    return lesions, n_fp


def mean_sd(vals):
    v = np.array([x for x in vals if not np.isnan(x)])
    if len(v) == 0:
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset003_Liver")
    ap.add_argument("--label", type=int, default=2, help="tumour label (Liver: 2)")
    ap.add_argument("--configs", nargs="+", default=["3d_lowres", "3d_fullres"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--min-voxels", type=int, default=10)
    ap.add_argument("--min-diam", type=float, default=3.0)
    ap.add_argument("--min-pred-voxels", type=int, default=10)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args()

    gt_dir = args.raw / args.dataset / "labelsTr"
    OUT_DIR.mkdir(exist_ok=True)
    lesion_rows, case_rows = [], []
    gt_cache = {}  # GT read once per case, reused for the second configuration
    t0 = time.time()

    for cfg in args.configs:
        for fold in args.folds:
            vdir = args.results / args.dataset / f"{args.trainer}__{args.plans}__{cfg}" / f"fold_{fold}" / "validation"
            files = sorted(vdir.glob("*.nii.gz"))
            assert files, f"No predictions in {vdir}"
            for f in files:
                case = f.name.replace(".nii.gz", "")
                if case not in gt_cache:
                    gt_cache.clear()  # keep memory low: only the current case
                    gt_cache[case] = read(gt_dir / f.name, args.label)
                gt, spacing = gt_cache[case]
                pred, _ = read(f, args.label)
                assert pred.shape == gt.shape, f"Shape mismatch {case}: {pred.shape} vs {gt.shape}"
                lesions, n_fp = eval_case(gt, pred, spacing, args)
                for L in lesions:
                    lesion_rows.append({"config": cfg, "fold": fold, "case": case, **L})
                case_rows.append({"config": cfg, "fold": fold, "case": case, "n_gt_lesions": len(lesions),
                                  "n_detected_any": sum(L["detected_any"] for L in lesions),
                                  "n_detected_iou50": sum(L["detected_iou50"] for L in lesions),
                                  "n_fp": n_fp})
            print(f"  {cfg} fold {fold}: {len(files)} cases  ({time.time() - t0:.0f} s)")

    # ---------- summary ----------
    summary = []
    for cfg in args.configs:
        L_cfg = [r for r in lesion_rows if r["config"] == cfg]
        C_cfg = [r for r in case_rows if r["config"] == cfg]
        for g in GROUP_NAMES:
            L = [r for r in L_cfg if g == "all" or r["size_group"] == g]
            fold_any, fold_iou = [], []
            for fold in args.folds:
                Lf = [r for r in L if r["fold"] == fold]
                fold_any.append(np.mean([r["detected_any"] for r in Lf]) if Lf else np.nan)
                fold_iou.append(np.mean([r["detected_iou50"] for r in Lf]) if Lf else np.nan)
            m_any, s_any = mean_sd(fold_any)
            m_iou, s_iou = mean_sd(fold_iou)
            row = {"config": cfg, "size_group": g, "n_lesions": len(L),
                   "n_cases": len({r["case"] for r in L}),
                   "sens_any_pooled": round(np.mean([r["detected_any"] for r in L]), 4) if L else "",
                   "sens_any_fold_mean": round(m_any, 4), "sens_any_fold_sd": round(s_any, 4),
                   "sens_iou50_pooled": round(np.mean([r["detected_iou50"] for r in L]), 4) if L else "",
                   "sens_iou50_fold_mean": round(m_iou, 4), "sens_iou50_fold_sd": round(s_iou, 4)}
            if g == "all":
                fp_fold = [np.mean([r["n_fp"] for r in C_cfg if r["fold"] == f]) for f in args.folds]
                m_fp, s_fp = mean_sd(fp_fold)
                row.update({"fp_per_case_fold_mean": round(m_fp, 3), "fp_per_case_fold_sd": round(s_fp, 3)})
            summary.append(row)

    for name, rows in [("liver_eval_per_lesion.csv", lesion_rows), ("liver_eval_per_case.csv", case_rows),
                       ("liver_eval_summary.csv", summary)]:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT_DIR / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    # ---------- print ----------
    print(f"\nGT lesions kept per configuration: "
          f"{sum(1 for r in lesion_rows if r['config'] == args.configs[0])} "
          f"(compare with the kept count of lesion_stats.py)")
    print(f"\n{'config':<11} {'group':<9} {'n':>4} {'cases':>5}  {'sens_any (fold mean±SD)':<24} {'sens_IoU50':<18}")
    for r in summary:
        print(f"{r['config']:<11} {r['size_group']:<9} {r['n_lesions']:>4} {r['n_cases']:>5}  "
              f"{r['sens_any_fold_mean']:.3f} ± {r['sens_any_fold_sd']:.3f}{'':<10} "
              f"{r['sens_iou50_fold_mean']:.3f} ± {r['sens_iou50_fold_sd']:.3f}")
    for r in summary:
        if r["size_group"] == "all":
            print(f"FP regions per case, {r['config']}: {r['fp_per_case_fold_mean']:.2f} ± {r['fp_per_case_fold_sd']:.2f}")

    # paired comparison on the same lesions (first two configurations)
    if len(args.configs) >= 2:
        a, b = args.configs[:2]
        det = defaultdict(dict)
        for r in lesion_rows:
            det[(r["case"], r["lesion_key"])][r["config"]] = (r["detected_any"], r["size_group"])
        print(f"\nPaired lesions (detected_any): only {a} / only {b}, exact binomial p")
        for g in GROUP_NAMES:
            only_a = only_b = 0
            for v in det.values():
                if a in v and b in v and (g == "all" or v[a][1] == g):
                    only_a += v[a][0] and not v[b][0]
                    only_b += v[b][0] and not v[a][0]
            n = only_a + only_b
            p = stats.binomtest(min(only_a, only_b), n, 0.5).pvalue if n else float("nan")
            print(f"  {g:<9} only {a}: {only_a:>3}   only {b}: {only_b:>3}   p = {p:.3f}")
        print("  (lesions in the same case are not independent: read p as a guide, not a proof)")

    print(f"\nSaved to {OUT_DIR}  (total {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
