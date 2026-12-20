"""Compare two Kaggle submission files soil by soil (no labels needed).

Inputs:  two submission CSVs (sample_id + 11 cumulative % passing, config.SIEVES order).
Output:  per_soil.csv with, per test soil, the log-weighted EMD (left form, Eq. 1)
         between the two files and the signed difference (A minus B) at each sieve.
         Prints the table and the mean EMD.

Usage: python compare_submissions.py A.csv B.csv OUT_DIR
Used for the progress report: A = Nov 28 upload (46.62 public / 75.60 private; it was later
found to be ens_phone with soil crop v1, not pure_b: see results.csv kaggle_20261128/ens_phone_soilcrop_v1),
B = runs/20261130_003051_submission_pure_b (45.32 / 60.95).
"""
import csv
import math
import sys
from pathlib import Path

SIEVES_MM = [0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200]
WIDTHS = [math.log10(SIEVES_MM[i + 1]) - math.log10(SIEVES_MM[i]) for i in range(10)]


def load(path):
    """Return {sample_id: [11 floats]} from a submission CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return {r[0]: [float(v) for v in r[1:]] for r in rows[1:] if r}


def emd(p, q):
    """Left-endpoint log-weighted EMD between two curves of 11 % values."""
    return sum(abs(p[i] - q[i]) * WIDTHS[i] for i in range(10))


def main(a_path, b_path, out_dir):
    a, b = load(a_path), load(b_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ["sample_id", "emd_a_vs_b"] + [f"diff_{s}" for s in SIEVES_MM]
    rows = []
    for sid in a:
        d = [a[sid][i] - b[sid][i] for i in range(11)]
        rows.append([sid, round(emd(a[sid], b[sid]), 2)] + [round(v, 2) for v in d])
    with open(out_dir / "per_soil.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    for r in rows:
        print(f"{r[0]:28s} {r[1]:7.2f}   diff@0.063 {r[5]:7.2f}  diff@2 {r[8]:7.2f}")
    print(f"mean EMD between files: {sum(r[1] for r in rows) / len(rows):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
