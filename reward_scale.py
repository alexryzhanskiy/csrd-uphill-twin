"""Article 3: scale of the two CSRD rewards on the fixed plan (decision of 8 Dec 2026).

Each reward is divided by the sum of its weights (universal (8): 0.5 + 0.1 = 0.6; topographic (9):
1.5 + 0.5 + 0.7 + 0.7 = 3.4), so both keep the relative weights of article 1 and have a mean near -1 on the
fixed plan. Reads the per-step components of `classic.py scaling` (out/<tag>/scaling) and the divisors
(results/<tag>/csrd_scaling.csv); prints and writes results/<tag>/reward_scale.csv: mean, percentiles and the
share of steps outside +-b for b in 3, 5, 8, 10, 15, per reward and load.

Run:  python reward_scale.py --tag krauss|kps
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANES = 12
WEIGHTS = {"CSRD-U": {"E": 0.5, "W": 0.1}, "CSRD-T": {"W": 1.5, "Q": 0.5, "N_start": 0.7, "N_stop": 0.7}}
BOUNDS = (3, 5, 8, 10, 15)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    res = HERE / "results" / a.tag
    d = {r["component"]: float(r["divisor_d"]) for r in csv.DictReader((res / "csrd_scaling.csv").open())}
    rows = []
    for load in ("x10", "x12"):
        steps = [c for p in glob.glob(str(HERE / "out" / a.tag / "scaling" / "uphill" / load / "fixed" / "*.json"))
                 for c in json.load(open(p))["components"]]
        for name, w in WEIGHTS.items():
            for norm in ("raw", "weight_sum"):
                k = sum(w.values()) if norm == "weight_sum" else 1.0
                r = sorted(-sum(wj * c[j] / (LANES * d[j]) for j, wj in w.items()) / k for c in steps)
                n = len(r)
                row = {"reward": name, "normalization": norm, "load": load, "steps": n,
                       "mean": round(sum(r) / n, 3), "p01": round(r[n // 100], 3), "p50": round(r[n // 2], 3),
                       "min": round(r[0], 3)}
                row.update({f"clipped_pct_b{b}": round(100 * sum(x < -b or x > b for x in r) / n, 2) for b in BOUNDS})
                rows.append(row)
                print(" ".join(f"{k}={v}" for k, v in row.items()))
    with (res / "reward_scale.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written", res / "reward_scale.csv")


if __name__ == "__main__":
    main()
