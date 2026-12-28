"""
FROC, step 2: curves, and sensitivity at the same false-positive rate with patient-level intervals. Seconds, no GPU.

Reads results/liver_froc_per_case.csv (from froc_eval.py).
Writes results/liver_froc.png, results/liver_froc_curve.csv and results/liver_froc_matched.csv

Sensitivity at a target false-positive rate is read off the curve by linear interpolation. The 95% interval
resamples cases (both configurations keep the same cases in each resample) and rebuilds both curves each time.

At very low thresholds neighbouring regions merge into one large region, so the number of false positives falls
again while every tumour counts as touched. These points say nothing about detection: each curve therefore stops
at the threshold with the most false positives ("used" = 0 below it in liver_froc_curve.csv).

Usage:
    python froc_compare.py
    python froc_compare.py --configs 3d_lowres 3d_fullres 3d_cascade_fullres --reference 3d_lowres
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "results"
GROUPS = ["<10 mm", "all"]
TITLES = {"<10 mm": "Tumours < 10 mm", "all": "All tumours"}
STYLE = {"3d_lowres": ("#6B6B6B", "s", "--"), "3d_fullres": ("#D55E00", "o", "-"),
         "3d_cascade_fullres": ("#0072B2", "^", "-.")}


def load(cfg, rows, cases, thresholds):
    """Arrays [case, threshold]: false positives, and detected / total tumours per size group."""
    c_of, t_of = {c: i for i, c in enumerate(cases)}, {t: i for i, t in enumerate(thresholds)}
    names = ["n_fp"] + [f"{kind} {g}" for g in GROUPS for kind in ("detected", "n")]
    data = {name: np.full((len(cases), len(thresholds)), np.nan) for name in names}
    for r in rows:
        if r["config"] == cfg:
            for name in names:
                data[name][c_of[r["case"]], t_of[r["threshold"]]] = float(r[name])
    assert not np.isnan(data["n_fp"]).any(), f"{cfg}: some cases or thresholds are missing"
    return data


def curve(data, group, weights):
    """Pooled FP per case and sensitivity at every threshold; weights = how often each case is counted."""
    fp = weights @ data["n_fp"] / weights.sum()
    sens = (weights @ data[f"detected {group}"]) / (weights @ data[f"n {group}"])
    return fp, sens


def sens_at(fp, sens, target):
    """Sensitivity at a target FP rate, or nan where the curve does not reach it."""
    order = np.argsort(fp, kind="stable")
    return np.interp(target, fp[order], sens[order], left=np.nan, right=np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["3d_lowres", "3d_fullres"])
    ap.add_argument("--reference", default="3d_lowres")
    ap.add_argument("--targets", nargs="+", type=float, default=[0.5, 0.65, 1, 2], help="FP regions per case")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    with open(OUT_DIR / "liver_froc_per_case.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["config"] in args.configs]
    cases = sorted({r["case"] for r in rows})
    thresholds = sorted({r["threshold"] for r in rows}, key=float)
    data = {c: load(c, rows, cases, thresholds) for c in args.configs}
    ones = np.ones(len(cases))
    first = {c: int(np.argmax(curve(data[c], "all", ones)[0])) for c in args.configs}     # lowest threshold used
    for c in args.configs:
        if first[c] > 0:
            print(f"{c}: thresholds below {thresholds[first[c]]} left out, regions merge there")
    full = data
    data = {c: {name: x[:, first[c]:] for name, x in full[c].items()} for c in args.configs}
    rng = np.random.default_rng(0)
    resamples = rng.multinomial(len(cases), ones / len(cases), size=args.n_boot).astype(float)

    # ---------- curves ----------
    with open(OUT_DIR / "liver_froc_curve.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "threshold", "fp_per_case"] + [f"sensitivity {g}" for g in GROUPS] + ["used"])
        for c in args.configs:
            fp = curve(full[c], "all", ones)[0]
            s = [curve(full[c], g, ones)[1] for g in GROUPS]
            for i, t in enumerate(thresholds):
                w.writerow([c, t, round(fp[i], 3)] + [round(x[i], 4) for x in s] + [int(i >= first[c])])

    # ---------- sensitivity at the same FP rate ----------
    out = []
    for g in GROUPS:
        for target in args.targets:
            ref_boot = np.array([sens_at(*curve(data[args.reference], g, w), target) for w in resamples])
            ref = sens_at(*curve(data[args.reference], g, ones), target)
            for c in args.configs:
                value = sens_at(*curve(data[c], g, ones), target)
                row = {"size_group": g, "fp_per_case": target, "config": c,
                       "sensitivity": "not reached" if np.isnan(value) else round(float(value), 3),
                       "minus_reference": "", "ci_low": "", "ci_high": "", "resamples_used": ""}
                if c != args.reference and not np.isnan(value - ref):
                    d = np.array([sens_at(*curve(data[c], g, w), target) for w in resamples]) - ref_boot
                    ok = d[~np.isnan(d)]
                    row["minus_reference"] = round(float(value - ref), 3)
                    if len(ok) > 0.95 * args.n_boot:        # otherwise the target lies at the edge of a curve
                        row["ci_low"], row["ci_high"] = (round(float(x), 3) for x in np.percentile(ok, [2.5, 97.5]))
                    row["resamples_used"] = len(ok)
                out.append(row)
    with open(OUT_DIR / "liver_froc_matched.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"Sensitivity at the same false-positive rate (difference to {args.reference}, 95% CI over cases)\n")
    print("| Tumours | FP per case | Configuration | Sensitivity | Difference | 95% CI |\n|---|---|---|---|---|---|")
    for r in out:
        ci = f"{r['ci_low']:+.3f} to {r['ci_high']:+.3f}" if r["ci_low"] != "" else ""
        diff = f"{r['minus_reference']:+.3f}" if r["minus_reference"] != "" else ""
        print(f"| {r['size_group']} | {r['fp_per_case']:g} | {r['config']} | {r['sensitivity']} | {diff} | {ci} |")

    # ---------- figure ----------
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, g in zip(axes, GROUPS):
        for c in args.configs:
            colour, marker, line = STYLE.get(c, ("black", "D", ":"))
            fp, s = curve(data[c], g, ones)
            shown = fp > 0                                  # a log axis cannot show 0
            ax.plot(fp[shown], s[shown], color=colour, marker=marker, ls=line, ms=4, lw=1.4, label=c)
            half = thresholds.index("0.5") - first[c]           # position of threshold 0.5 on this curve
            if half >= 0 and shown[half]:
                ax.plot(fp[half], s[half], marker=marker, ms=9, mfc="none", mec=colour, mew=1.4, ls="none")
        ax.set_xscale("log")
        ticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
        lo, hi = ax.get_xlim()
        ax.set_xticks([t for t in ticks if lo <= t <= hi])
        ax.set_xticklabels([f"{t:g}" for t in ticks if lo <= t <= hi])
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
    fig.savefig(OUT_DIR / "liver_froc.png", dpi=200)
    print(f"\nLarge open marker = threshold 0.5\nSaved in {OUT_DIR}: liver_froc.png, liver_froc_curve.csv, liver_froc_matched.csv")


if __name__ == "__main__":
    main()
