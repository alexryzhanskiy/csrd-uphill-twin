"""Article 3: training curves in blocks of 20 episodes (one pass over the 20 training files of a load).

  python curves.py   -> results/analysis_curves.csv

Per configuration, load and block: mean over the 5 runs of the served share (arrived by the end of the training
episode / demand: 1500 s at x1.0, 1800 s at x1.2, as the training maps of article 2), CO2 per vehicle of demand,
uphill stops, and the served share of every run, to show whether the trained configurations still improve at
episode 100. Reads results/rl/training_curves.csv and results/diag/training_curves.csv (IDQN-wait, exploratory).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
BLOCK = 20


def main() -> None:
    rows = []
    for p in ("results/rl/training_curves.csv", "results/diag/training_curves.csv"):
        if (HERE / p).is_file():
            rows += list(csv.DictReader((HERE / p).open(encoding="utf-8")))
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        arr = r["arrived_1500"] if r["load"] == "x1.0" else r["arrived_1800"]
        b = (int(r["episode"]) - 1) // BLOCK
        g[(r["config"], r["load"], b)][r["run"]].append({"served": 100 * float(arr) / float(r["demand"]),
                                                       "co2": float(r["co2_per_veh_g"] or "nan"),
                                                       "stops": float(r["uphill_stops"] or "nan")})
    out = []
    order = ["MPLight", "IDQN-wait", "CSRD-U", "CSRD-T"]
    for (cfg, load, b), runs in sorted(g.items(), key=lambda kv: (kv[0][1], order.index(kv[0][0]), kv[0][2])):
        per_run = {k: mean(e["served"] for e in v) for k, v in sorted(runs.items())}
        allv = [e for v in runs.values() for e in v]
        out.append({"config": cfg, "load": load, "episodes": f"{b * BLOCK + 1}-{(b + 1) * BLOCK}",
                    "served_pct": round(mean(e["served"] for e in allv), 1),
                    "co2_per_veh_g": round(mean(e["co2"] for e in allv), 1),
                    "uphill_stops": round(mean(e["stops"] for e in allv), 1),
                    **{f"served_run{k}": round(v, 1) for k, v in per_run.items()}})
    dst = HERE / "results" / "analysis_curves.csv"
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in out for k in r)))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
