"""
Sensitivity vs false positives when small predicted regions are removed (post-processing).

For each configuration, predicted tumour regions smaller than a volume threshold (mm^3) are deleted, then
lesion sensitivity (any overlap, by size group) and false-positive regions per case are recomputed.
Threshold 0 = no post-processing and reproduces the numbers of lesion_eval_3d.py (a built-in check).

Same definitions as lesion_eval_3d.py: 26-connectivity, GT specks (<10 voxels or <3 mm) not counted,
FP = predicted region of >= 10 voxels touching no GT tumour voxel.
Thresholds are in mm^3, not voxels, because voxel size differs between scans.
Equivalent diameters: 25 mm^3 ~ 3.6 mm, 50 ~ 4.6 mm, 100 ~ 5.8 mm, 200 ~ 7.3 mm, 500 ~ 9.8 mm.

Usage (nnU-Net environment active, in the same folder as lesion_eval_3d.py):
    python fp_tradeoff.py
    python fp_tradeoff.py --thresholds 0 25 50 100 200 500

Writes results/liver_fp_tradeoff.csv and results/liver_fp_tradeoff.png
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

from lesion_eval_3d import RAW, RESULTS, OUT_DIR, STRUCTURE, GROUPS, group_of, read

GROUP_NAMES = [g[0] for g in GROUPS] + ["all"]
MIN_FP_VOXELS = 10


def eval_case(gt, pred, spacing, thresholds, args):
    """Per threshold: (detected per group, total per group, n_fp)."""
    voxel_mm3 = float(np.prod(spacing))
    out = {T: (defaultdict(int), defaultdict(int), 0) for T in thresholds}
    both = gt | pred
    if not both.any():
        return out
    box = ndimage.find_objects(both.astype(np.uint8))[0]
    gt, pred = gt[box], pred[box]
    gt_lab, n = ndimage.label(gt, structure=STRUCTURE)
    pr_lab, m = ndimage.label(pred, structure=STRUCTURE)
    gt_size = np.bincount(gt_lab.ravel(), minlength=n + 1)
    pr_size = np.bincount(pr_lab.ravel(), minlength=m + 1)
    pr_vol = pr_size * voxel_mm3
    ov = (gt_lab > 0) & (pr_lab > 0)
    key = gt_lab[ov].astype(np.int64) * (m + 1) + pr_lab[ov]
    pairs = np.unique(key)
    g_idx, p_idx = pairs // (m + 1), pairs % (m + 1)
    touching = np.zeros(m + 1, bool)
    touching[p_idx] = True

    kept = []  # (label, group) of GT lesions that count
    for k in range(1, n + 1):
        diam = (6 * gt_size[k] * voxel_mm3 / np.pi) ** (1 / 3)
        if gt_size[k] >= args.min_voxels and diam >= args.min_diam:
            kept.append((k, group_of(diam)))

    for T in thresholds:
        keep_p = pr_vol >= T
        keep_p[0] = False
        det = np.bincount(g_idx[keep_p[p_idx]], minlength=n + 1) > 0
        d, t = defaultdict(int), defaultdict(int)
        for k, g in kept:
            for name in (g, "all"):
                t[name] += 1
                d[name] += int(det[k])
        n_fp = int((keep_p & ~touching & (pr_size >= MIN_FP_VOXELS)).sum())
        out[T] = (d, t, n_fp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset003_Liver")
    ap.add_argument("--label", type=int, default=2)
    ap.add_argument("--configs", nargs="+", default=["3d_lowres", "3d_fullres"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0, 25, 50, 100, 200, 500])
    ap.add_argument("--min-voxels", type=int, default=10)
    ap.add_argument("--min-diam", type=float, default=3.0)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args()
    T_list = sorted(args.thresholds)
    gt_dir = args.raw / args.dataset / "labelsTr"
    OUT_DIR.mkdir(exist_ok=True)

    # acc[cfg][T][fold] = [detected per group, total per group, fp sum, n cases]
    acc = {c: {T: {f: [defaultdict(int), defaultdict(int), 0, 0] for f in args.folds} for T in T_list}
           for c in args.configs}
    t0 = time.time()
    gt_cache = {}
    for cfg in args.configs:
        for fold in args.folds:
            vdir = args.results / args.dataset / f"{args.trainer}__{args.plans}__{cfg}" / f"fold_{fold}" / "validation"
            files = sorted(vdir.glob("*.nii.gz"))
            assert files, f"No predictions in {vdir}"
            for f in files:
                case = f.name.replace(".nii.gz", "")
                if case not in gt_cache:
                    gt_cache.clear()
                    gt_cache[case] = read(gt_dir / f.name, args.label)
                gt, spacing = gt_cache[case]
                pred, _ = read(f, args.label)
                for T, (d, t, n_fp) in eval_case(gt, pred, spacing, T_list, args).items():
                    a = acc[cfg][T][fold]
                    for g in t:
                        a[0][g] += d[g]
                        a[1][g] += t[g]
                    a[2] += n_fp
                    a[3] += 1
            print(f"  {cfg} fold {fold}: {len(files)} cases  ({time.time() - t0:.0f} s)")

    rows = []
    for cfg in args.configs:
        for T in T_list:
            row = {"config": cfg, "min_region_mm3": T}
            for g in GROUP_NAMES:
                v = [acc[cfg][T][f][0][g] / acc[cfg][T][f][1][g] for f in args.folds if acc[cfg][T][f][1][g]]
                row[f"sens_{g}_mean"] = round(float(np.mean(v)), 4) if v else float("nan")
                row[f"sens_{g}_sd"] = round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0
            fp = [acc[cfg][T][f][2] / acc[cfg][T][f][3] for f in args.folds]
            row["fp_per_case_mean"] = round(float(np.mean(fp)), 3)
            row["fp_per_case_sd"] = round(float(np.std(fp, ddof=1)), 3) if len(fp) > 1 else 0.0
            rows.append(row)
    with open(OUT_DIR / "liver_fp_tradeoff.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'config':<11} {'min mm3':>7}  {'sens <10mm':>14}  {'sens all':>14}  {'FP/case':>12}")
    for r in rows:
        print(f"{r['config']:<11} {r['min_region_mm3']:>7.0f}  "
              f"{r['sens_<10 mm_mean']:.3f} ± {r['sens_<10 mm_sd']:.3f}  "
              f"{r['sens_all_mean']:.3f} ± {r['sens_all_sd']:.3f}  "
              f"{r['fp_per_case_mean']:.2f} ± {r['fp_per_case_sd']:.2f}")

    # key question: fullres with post-processing at (about) the FP rate of lowres without it
    if {"3d_lowres", "3d_fullres"} <= set(args.configs):
        base = next(r for r in rows if r["config"] == "3d_lowres" and r["min_region_mm3"] == T_list[0])
        full = [r for r in rows if r["config"] == "3d_fullres"]
        ok = [r for r in full if r["fp_per_case_mean"] <= base["fp_per_case_mean"]]
        print(f"\n3d_lowres without post-processing: sens <10 mm {base['sens_<10 mm_mean']:.3f}, "
              f"FP/case {base['fp_per_case_mean']:.2f}")
        if ok:
            r = ok[0]
            print(f"3d_fullres, smallest threshold reaching that FP rate: {r['min_region_mm3']:.0f} mm3 -> "
                  f"sens <10 mm {r['sens_<10 mm_mean']:.3f}, all {r['sens_all_mean']:.3f}, "
                  f"FP/case {r['fp_per_case_mean']:.2f}")
        else:
            print("3d_fullres does not reach the lowres FP rate with these thresholds; try larger ones.")

    # figure: sensitivity vs FP per case, one point per threshold
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    colours = {"3d_lowres": "#7f8fa6", "3d_fullres": "#c0392b"}
    for ax, g, title in [(axes[0], "<10 mm", "Tumours < 10 mm"), (axes[1], "all", "All tumours")]:
        for cfg in args.configs:
            R = [r for r in rows if r["config"] == cfg]
            x = [r["fp_per_case_mean"] for r in R]
            y = [r[f"sens_{g}_mean"] for r in R]
            ax.plot(x, y, "o-", color=colours.get(cfg), label=cfg)
            for r, xi, yi in zip(R, x, y):
                ax.annotate(f"{r['min_region_mm3']:.0f}", (xi, yi), textcoords="offset points", xytext=(4, 4),
                            fontsize=7, color=colours.get(cfg))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("False-positive regions per case")
        ax.set_ylim(0, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Lesion sensitivity (any overlap)")
    axes[0].legend(frameon=False)
    fig.suptitle("Removing predicted regions below a volume threshold (labels: threshold in mm³)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "liver_fp_tradeoff.png", dpi=200)
    print(f"\nSaved: {OUT_DIR / 'liver_fp_tradeoff.csv'}\n       {OUT_DIR / 'liver_fp_tradeoff.png'}"
          f"  (total {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
