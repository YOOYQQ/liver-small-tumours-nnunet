"""
95% confidence intervals for the paired difference between two configurations, resampling patients.

Several tumours sit in the same scan, so they are not independent. Here whole cases are resampled with
replacement (cluster bootstrap): a case enters with all its tumours, for both configurations at once.

Reads (written by lesion_eval_3d.py):
    results/liver_eval_per_lesion.csv
    results/liver_eval_per_case.csv
Writes:
    results/liver_bootstrap_ci.csv

Usage:
    python bootstrap_by_case.py
    python bootstrap_by_case.py --a 3d_fullres --b 3d_cascade_fullres
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "results"
GROUPS = ["<10 mm", "10-20 mm", "20-30 mm", ">=30 mm", "all"]


def read_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def ci_of_ratio(num, den, n_boot, rng):
    """Point estimate and 95% interval of sum(num) / sum(den) when cases are resampled."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    pick = rng.integers(0, len(num), size=(n_boot, len(num)))      # one row = one resampled set of cases
    values = num[pick].sum(1) / den[pick].sum(1)
    return num.sum() / den.sum(), np.percentile(values, 2.5), np.percentile(values, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="3d_fullres")
    ap.add_argument("--b", default="3d_lowres")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    lesions = read_csv(OUT_DIR / "liver_eval_per_lesion.csv")
    cases = read_csv(OUT_DIR / "liver_eval_per_case.csv")
    rows = []

    for g in GROUPS:
        # per case: detections of a minus detections of b, and the number of tumours
        diff, count = defaultdict(int), defaultdict(int)
        for r in lesions:
            if g != "all" and r["size_group"] != g:
                continue
            if r["config"] == args.a:
                diff[r["case"]] += int(r["detected_any"])
                count[r["case"]] += 1
            elif r["config"] == args.b:
                diff[r["case"]] -= int(r["detected_any"])
        names = sorted(count)
        if not names:                                   # no tumour of this size in the data
            continue
        est, lo, hi = ci_of_ratio([diff[c] for c in names], [count[c] for c in names], args.n_boot, rng)
        rows.append({"measure": f"sensitivity {g}", "n_cases": len(names), "n_lesions": sum(count.values()),
                     "difference": round(est, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})

    fp = defaultdict(dict)
    for r in cases:
        fp[r["case"]][r["config"]] = int(r["n_fp"])
    names = sorted(c for c in fp if args.a in fp[c] and args.b in fp[c])
    est, lo, hi = ci_of_ratio([fp[c][args.a] - fp[c][args.b] for c in names], np.ones(len(names)), args.n_boot, rng)
    rows.append({"measure": "false-positive regions per case", "n_cases": len(names), "n_lesions": "",
                 "difference": round(est, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})

    with open(OUT_DIR / "liver_bootstrap_ci.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Difference = {args.a} minus {args.b}, pooled over tumours; {args.n_boot} resamples of cases\n")
    print("| Measure | Cases | Tumours | Difference | 95% CI |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['measure']} | {r['n_cases']} | {r['n_lesions']} | {r['difference']:+.3f} | "
              f"{r['ci_low']:+.3f} to {r['ci_high']:+.3f} |")
    print(f"\nSaved: {OUT_DIR / 'liver_bootstrap_ci.csv'}")


if __name__ == "__main__":
    main()
