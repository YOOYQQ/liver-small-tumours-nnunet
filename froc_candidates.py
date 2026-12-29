"""
FROC, robustness check: the same question as froc_eval.py + froc_compare.py, with one score per predicted region.

froc_eval.py raises the threshold voxel by voxel, so one large false region can break into many small ones and be
counted many times. Here the regions are fixed once, at a low threshold, and each region gets one score: its highest
tumour probability. Raising the cut-off then removes whole regions, never splits them.

  - candidate      = connected region of tumour probability >= 0.1 (26-connectivity)
  - tumour score   = highest score of the candidates that touch it, 0 if none does
  - false positive = candidate of >= 10 voxels that touches no tumour voxel
Tumours, specks and size groups are the same as in lesion_eval_3d.py. The mean probability is reported as a second score.

It also asks where the cascade's candidates come from: how many of them were already in the 3d_lowres prediction (>= 0.5).

Reads probs/ and the labels in nnUNet_raw. No GPU.
Writes results/liver_candidates.csv, liver_candidate_tumours.csv, liver_froc_candidates.csv and liver_froc_candidates.png

Usage:
    python froc_candidates.py
    python froc_candidates.py --reuse        (tables and figure only, from the two candidate files)
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from froc_compare import GROUPS, STYLE, TITLES
from froc_eval import bounding_box, load_prob
from lesion_eval_3d import OUT_DIR, RAW, STRUCTURE, group_of, read

CONFIGS = ["3d_lowres", "3d_fullres", "3d_cascade_fullres"]
PAIRS = [("3d_fullres", "3d_lowres"), ("3d_cascade_fullres", "3d_lowres"), ("3d_cascade_fullres", "3d_fullres")]
CAND_FILE, TUMOUR_FILE = OUT_DIR / "liver_candidates.csv", OUT_DIR / "liver_candidate_tumours.csv"


def eval_case(gt, probs, spacing, args):
    """Candidates and tumours of one case, for all configurations."""
    box = bounding_box(np.logical_or.reduce([gt] + [p > 0 for p in probs.values()]))
    if box is None:
        return [], []
    gt, probs = gt[box], {c: p[box] for c, p in probs.items()}
    gt_lab, n = ndimage.label(gt, structure=STRUCTURE)
    gt_size = np.bincount(gt_lab.ravel(), minlength=n + 1)
    diam = (6 * gt_size * float(np.prod(spacing)) / np.pi) ** (1 / 3)
    tumours = [k for k in range(1, n + 1) if gt_size[k] >= args.min_voxels and diam[k] >= args.min_diam]
    low = probs["3d_lowres"] >= 0.5 * 65535
    low_found = set(np.unique(gt_lab[low])) - {0}

    cands, found = [], []
    for cfg, p in probs.items():
        lab, m = ndimage.label(p >= args.candidate * 65535, structure=STRUCTURE)
        idx = np.arange(1, m + 1)
        size = np.bincount(lab.ravel(), minlength=m + 1)
        top = np.concatenate([[0], np.atleast_1d(ndimage.maximum(p, lab, idx))]) / 65535 if m else np.zeros(1)
        mean = np.concatenate([[0], np.atleast_1d(ndimage.mean(p, lab, idx))]) / 65535 if m else np.zeros(1)
        hit = np.zeros(m + 1, bool)
        hit[np.unique(lab[gt])] = True                          # touches a tumour or a speck
        in_low = np.zeros(m + 1, bool)
        in_low[np.unique(lab[low])] = True
        for r in range(1, m + 1):
            if hit[r] or size[r] >= args.min_pred_voxels:
                cands.append({"config": cfg, "false_positive": int(not hit[r]), "voxels": int(size[r]),
                              "score_max": round(float(top[r]), 6), "score_mean": round(float(mean[r]), 6),
                              "in_lowres": int(in_low[r])})
        pairs = np.unique(np.stack([gt_lab[gt], lab[gt]]), axis=1) if gt.any() else np.zeros((2, 0), int)
        for k in tumours:
            touching = [r for r in pairs[1, pairs[0] == k] if r > 0]
            found.append({"config": cfg, "tumour": k, "diameter_mm": round(float(diam[k]), 2),
                          "size_group": group_of(diam[k]), "score_max": round(float(max(top[touching], default=0)), 6),
                          "score_mean": round(float(max(mean[touching], default=0)), 6),
                          "found_by_lowres": int(k in low_found)})
    return cands, found


def check_against_froc_eval(cands, tumours, candidate):
    """At the candidate threshold both methods must give the same counts."""
    path = OUT_DIR / "liver_froc_per_case.csv"
    if not path.exists():
        return
    with open(path, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["threshold"]) == candidate]
    for cfg in {r["config"] for r in rows}:
        a = sum(int(r["n_fp"]) for r in rows if r["config"] == cfg)
        b = sum(int(r["false_positive"]) for r in cands if r["config"] == cfg)
        c = sum(int(r["detected all"]) for r in rows if r["config"] == cfg)
        d = sum(float(r["score_max"]) > 0 for r in tumours if r["config"] == cfg)
        assert a == b and c == d, f"{cfg}: froc_eval.py gives {a} FP and {c} tumours, this script {b} and {d}"
        print(f"{cfg}: {b} false-positive candidates, {d} tumours touched, same as froc_eval.py at {candidate}")


class Scores:
    """Scores of one configuration as arrays, for fast resampling of cases."""
    def __init__(self, cfg, cands, tumours, case_no, score):
        fp = [r for r in cands if r["config"] == cfg and int(r["false_positive"])]
        t = [r for r in tumours if r["config"] == cfg]
        s = np.array([float(r[score]) for r in fp])
        order = np.argsort(-s, kind="stable")
        self.fp, self.fp_case = s[order], np.array([case_no[r["case"]] for r in fp], int)[order]
        self.t, self.t_case = np.array([float(r[score]) for r in t]), np.array([case_no[r["case"]] for r in t], int)
        self.group = np.array([r["size_group"] for r in t])

    def sens(self, weights, target, group):
        """Highest sensitivity with at most `target` false positives per case; nan if there are never that many."""
        w = weights[self.fp_case]
        limit = target * weights.sum()
        total = np.cumsum(w)
        if total[-1] < limit:
            return np.nan
        i = int(np.searchsorted(total, limit, side="right"))    # first false positive that is one too many
        cut = self.fp[i] if i < len(self.fp) else 0.0            # keep only what scores higher than it
        chosen = np.ones(len(self.t), bool) if group == "all" else self.group == group
        tw = weights[self.t_case] * chosen
        return float((tw * (self.t > cut)).sum() / tw.sum())

    def curve(self, group, n_cases):
        chosen = np.ones(len(self.t), bool) if group == "all" else self.group == group
        cuts = np.unique(np.concatenate([self.fp, self.t[self.t > 0]]))
        fp = np.array([(self.fp >= c).sum() for c in cuts]) / n_cases
        return fp, np.array([(self.t[chosen] >= c).mean() for c in cuts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset003_Liver")
    ap.add_argument("--label", type=int, default=2)
    ap.add_argument("--candidate", type=float, default=0.1, help="threshold that defines the candidate regions")
    ap.add_argument("--probs", type=Path, default=Path(__file__).resolve().parent / "probs")
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--min-voxels", type=int, default=10)
    ap.add_argument("--min-diam", type=float, default=3.0)
    ap.add_argument("--min-pred-voxels", type=int, default=10)
    ap.add_argument("--targets", nargs="+", type=float, default=[0.5, 0.65, 1, 2], help="FP regions per case")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()

    if args.reuse:
        cands, tumours = [list(csv.DictReader(open(p, encoding="utf-8"))) for p in (CAND_FILE, TUMOUR_FILE)]
        cases = sorted({p.stem for p in args.probs.glob("3d_lowres/fold_*/*.npz")})
    else:
        cands, tumours, cases, t0 = [], [], [], time.time()
        for fold in range(5):
            files = sorted((args.probs / "3d_lowres" / f"fold_{fold}").glob("*.npz"))
            assert files, f"No files in {args.probs / '3d_lowres' / f'fold_{fold}'}"
            for f in files:
                gt, spacing = read(args.raw / args.dataset / "labelsTr" / f"{f.stem}.nii.gz", args.label)
                probs = {c: load_prob(args.probs / c / f"fold_{fold}" / f.name) for c in CONFIGS}
                a, b = eval_case(gt, probs, spacing, args)
                cands += [{"fold": fold, "case": f.stem, **r} for r in a]
                tumours += [{"fold": fold, "case": f.stem, **r} for r in b]
                cases.append(f.stem)
            print(f"  fold {fold}: {len(files)} cases  ({time.time() - t0:.0f} s)", flush=True)
        for path, rows in ((CAND_FILE, cands), (TUMOUR_FILE, tumours)):
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        check_against_froc_eval(cands, tumours, args.candidate)

    # ---------- sensitivity at the same FP rate ----------
    case_no = {c: i for i, c in enumerate(sorted(cases))}
    n = len(case_no)
    ones = np.ones(n)
    resamples = np.random.default_rng(0).multinomial(n, ones / n, size=args.n_boot).astype(float)
    out = []
    for score in ("score_max", "score_mean"):
        data = {c: Scores(c, cands, tumours, case_no, score) for c in CONFIGS}
        for g in GROUPS:
            for target in args.targets:
                value = {c: data[c].sens(ones, target, g) for c in CONFIGS}
                boot = {c: np.array([data[c].sens(w, target, g) for w in resamples]) for c in CONFIGS}
                for a, b in PAIRS:
                    row = {"score": score[6:], "size_group": g, "fp_per_case": target, "a": a, "b": b,
                           "sens_a": round(value[a], 3), "sens_b": round(value[b], 3),
                           "a_minus_b": round(value[a] - value[b], 3), "ci_low": "", "ci_high": ""}
                    d = boot[a] - boot[b]
                    d = d[~np.isnan(d)]
                    if len(d) > 0.95 * args.n_boot:
                        row["ci_low"], row["ci_high"] = (round(float(x), 3) for x in np.percentile(d, [2.5, 97.5]))
                    out.append(row)
    with open(OUT_DIR / "liver_froc_candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("\n| Score | Tumours | FP per case | A | B | Sens. A | Sens. B | A - B | 95% CI |\n|---|---|---|---|---|---|---|---|---|")
    for r in out:
        if r["fp_per_case"] in (0.65, 1) and not np.isnan(r["a_minus_b"]):      # the rest is in the file
            ci = f"{r['ci_low']:+.3f} to {r['ci_high']:+.3f}" if r["ci_low"] != "" else ""
            print(f"| {r['score']} | {r['size_group']} | {r['fp_per_case']:g} | {r['a'][3:]} | {r['b'][3:]} | {r['sens_a']} | "
                  f"{r['sens_b']} | {r['a_minus_b']:+.3f} | {ci} |")

    # ---------- were the candidates already in the low-resolution prediction? ----------
    print("\n| Configuration | What | Number | Already in 3d_lowres | Median score if yes | Median score if no |\n|---|---|---|---|---|---|")
    for c in CONFIGS[1:]:
        fp = [r for r in cands if r["config"] == c and int(r["false_positive"])]
        hit = [r for r in tumours if r["config"] == c and float(r["score_max"]) > 0]
        small = [r for r in hit if r["size_group"] == "<10 mm"]
        for what, rows, key in (("false positives", fp, "in_lowres"), ("tumours found", hit, "found_by_lowres"),
                                ("tumours <10 mm found", small, "found_by_lowres")):
            yes = [float(r["score_max"]) for r in rows if int(r[key])]
            no = [float(r["score_max"]) for r in rows if not int(r[key])]
            med = [f"{np.median(x):.4f}" if x else "" for x in (yes, no)]
            print(f"| {c} | {what} | {len(rows)} | {len(yes)} ({100 * len(yes) / max(len(rows), 1):.0f}%) | {med[0]} | {med[1]} |")

    # ---------- figure ----------
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    data = {c: Scores(c, cands, tumours, case_no, "score_max") for c in CONFIGS}
    for ax, g in zip(axes, GROUPS):
        for c in CONFIGS:
            colour, _, line = STYLE[c]
            fp, s = data[c].curve(g, n)
            ax.plot(fp[fp > 0], s[fp > 0], color=colour, ls=line, lw=1.6, label=c)
        ax.axvline(0.65, color="0.6", lw=0.8, ls=":", zorder=0)
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        ticks = [t for t in (0.01, 0.03, 0.1, 0.3, 1, 3, 10) if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(TITLES[g], fontsize=10, loc="left")
        ax.set_xlabel("False-positive regions per case")
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Tumour sensitivity (any overlap)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT_DIR / "liver_froc_candidates.png", dpi=200)
    print(f"\nDotted line = 0.65 false positives per case\nSaved in {OUT_DIR}: liver_candidates.csv, liver_candidate_tumours.csv, "
          "liver_froc_candidates.csv, liver_froc_candidates.png")


if __name__ == "__main__":
    main()
