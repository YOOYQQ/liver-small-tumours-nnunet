"""
Final table for the Liver pilot: tumour Dice (5 folds), lesion sensitivity by size, false positives,
peak VRAM and inference time, for 3d_lowres vs 3d_fullres. Run after lesion_eval_3d.py.

Reads:
    nnUNet_results/<dataset>/<trainer>__nnUNetPlans__<cfg>/fold_*/validation/summary.json
    results/liver_eval_summary.csv          (from lesion_eval_3d.py)
    logs/vram.csv, logs/predict_time.txt    (downloaded from the rented machine; fold 0 only)

Writes results/liver_final_table.csv, results/liver_sensitivity_by_size.png, and prints a Markdown table
that can go straight into the README.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RESULTS = Path(r"D:/nnUNet/nnUNet_results")
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"
LOGS = HERE / "logs"
GPU_OF = {"3d_lowres": 0, "3d_fullres": 1}  # run_parallel.sh: lowres on GPU0, fullres on GPU1 (fold 0)


def fold_dice(args, cfg, label):
    out = []
    for f in args.folds:
        p = args.results / args.dataset / f"{args.trainer}__nnUNetPlans__{cfg}" / f"fold_{f}" / "validation" / "summary.json"
        out.append(json.loads(p.read_text())["mean"][str(label)]["Dice"])
    return np.array(out)


def peak_vram(path):
    """Peak memory.used (MiB) per GPU index from an nvidia-smi CSV log."""
    peak = {}
    if not path.exists():
        return peak
    for line in path.read_text(errors="ignore").splitlines():
        parts = [p.strip() for p in line.split(",")]
        mem = [p for p in parts if "MiB" in p and re.search(r"\d", p)]
        idx = [p for p in parts if re.fullmatch(r"\d", p)]
        if mem and idx:
            v = float(re.search(r"[\d.]+", mem[0]).group())
            i = int(idx[0])
            peak[i] = max(peak.get(i, 0), v)
    return peak


def predict_times(path):
    t = {}
    if path.exists():
        for m in re.finditer(r"(\S+)\s+(\d+)\s*s,\s*(\d+)\s*cases", path.read_text()):
            t[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset003_Liver")
    ap.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    ap.add_argument("--configs", nargs=2, default=["3d_lowres", "3d_fullres"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--logs", type=Path, default=LOGS)
    args = ap.parse_args()
    a, b = args.configs

    dice = {c: {"tumour": fold_dice(args, c, 2), "liver": fold_dice(args, c, 1)} for c in args.configs}
    with open(OUT_DIR / "liver_eval_summary.csv", encoding="utf-8") as fh:
        lesion = {(r["config"], r["size_group"]): r for r in csv.DictReader(fh)}
    vram = peak_vram(args.logs / "vram.csv")
    ptime = predict_times(args.logs / "predict_time.txt")

    print("Tumour Dice per fold:")
    for c in args.configs:
        print(f"  {c:<11} " + "  ".join(f"{x:.4f}" for x in dice[c]["tumour"]))
    diff = dice[b]["tumour"] - dice[a]["tumour"]
    w = stats.wilcoxon(dice[b]["tumour"], dice[a]["tumour"])
    print(f"  {b} - {a}: mean {diff.mean():+.4f}, better in {int((diff > 0).sum())}/{len(diff)} folds, "
          f"Wilcoxon p = {w.pvalue:.4f} (smallest possible with 5 folds: 0.0625)")

    def ms(x):
        return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}"

    rows = [("Tumour Dice (5 folds)", ms(dice[a]["tumour"]), ms(dice[b]["tumour"])),
            ("Liver Dice (5 folds)", ms(dice[a]["liver"]), ms(dice[b]["liver"]))]
    for g in ["<10 mm", "10-20 mm", "20-30 mm", ">=30 mm", "all"]:
        ra, rb = lesion[(a, g)], lesion[(b, g)]
        rows.append((f"Sensitivity {g} (n={ra['n_lesions']})",
                     f"{float(ra['sens_any_fold_mean']):.3f} ± {float(ra['sens_any_fold_sd']):.3f}",
                     f"{float(rb['sens_any_fold_mean']):.3f} ± {float(rb['sens_any_fold_sd']):.3f}"))
    ra, rb = lesion[(a, "all")], lesion[(b, "all")]
    rows.append(("Sensitivity IoU≥0.5, all",
                 f"{float(ra['sens_iou50_fold_mean']):.3f} ± {float(ra['sens_iou50_fold_sd']):.3f}",
                 f"{float(rb['sens_iou50_fold_mean']):.3f} ± {float(rb['sens_iou50_fold_sd']):.3f}"))
    rows.append(("FP regions per case",
                 f"{float(ra['fp_per_case_fold_mean']):.2f} ± {float(ra['fp_per_case_fold_sd']):.2f}",
                 f"{float(rb['fp_per_case_fold_mean']):.2f} ± {float(rb['fp_per_case_fold_sd']):.2f}"))
    if vram:
        rows.append(("Peak VRAM, training (GB, fold 0)",
                     f"{vram.get(GPU_OF[a], float('nan')) / 1024:.1f}", f"{vram.get(GPU_OF[b], float('nan')) / 1024:.1f}"))
    if ptime:
        rows.append(("Inference time per case (s, fold 0)",
                     f"{ptime[a][0] / ptime[a][1]:.1f}", f"{ptime[b][0] / ptime[b][1]:.1f}"))

    with open(OUT_DIR / "liver_final_table.csv", "w", newline="", encoding="utf-8") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["metric", a, b])
        wtr.writerows(rows)

    print(f"\n| Metric | {a} | {b} |\n|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} |")

    # figure: sensitivity by size group, mean ± SD over folds
    groups = ["<10 mm", "10-20 mm", "20-30 mm", ">=30 mm"]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (c, col) in enumerate([(a, "#7f8fa6"), (b, "#c0392b")]):
        m = [float(lesion[(c, g)]["sens_any_fold_mean"]) for g in groups]
        s = [float(lesion[(c, g)]["sens_any_fold_sd"]) for g in groups]
        ax.bar(x + (i - 0.5) * 0.38, m, 0.38, yerr=s, capsize=3, color=col, label=c)
    ax.set_xticks(x, [f"{g}\n(n={lesion[(a, g)]['n_lesions']})" for g in groups])
    ax.set_ylabel("Lesion sensitivity (any overlap)")
    ax.set_xlabel("Tumour diameter")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("MSD Liver tumours: sensitivity by size (mean ± SD over 5 folds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "liver_sensitivity_by_size.png", dpi=200)
    print(f"\nSaved: {OUT_DIR / 'liver_final_table.csv'}\n       {OUT_DIR / 'liver_sensitivity_by_size.png'}")


if __name__ == "__main__":
    main()
