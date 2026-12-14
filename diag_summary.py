"""Article 3, exploratory summary of the validation episodes (DEVIATIONS.md, 8 Dec 2026; not a protocol measure).

One row per controller and load on the uphill twin: served share (arrived by 1800 s / demand), inserted share,
CO2 per demand vehicle (the protocol measure), per inserted and per arrived vehicle, mean delay, uphill starts
and stops; for the trained configurations also the range of the served share over the runs. Reads
results/krauss/classical_validation.csv, results/rl/episodes_val.csv and, if present, results/diag/episodes_val.csv;
writes results/diag/summary_val.csv and, one row per trained run, results/diag/runs_val.csv.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "diag" / "summary_val.csv"
CLASSIC = {"fixed": "Fixed plan", "mp_field": "MaxPressure", "mp_rt_field": "MaxPressure-RT"}
LOAD = {"x10": "x1.0", "x12": "x1.2", "x1.0": "x1.0", "x1.2": "x1.2"}


def rows():
    for r in csv.DictReader((HERE / "results/krauss/classical_validation.csv").open(encoding="utf-8")):
        if r["stage"] == "validation" and r["net"] == "uphill":
            yield CLASSIC[r["controller"].rsplit("_h", 1)[0]], LOAD[r["load"]], "", r
    for p in ("results/rl/episodes_val.csv", "results/diag/episodes_val.csv"):
        if (HERE / p).is_file():
            for r in csv.DictReader((HERE / p).open(encoding="utf-8")):
                yield r["config"], LOAD[r["load"]], r["run"], r


def main() -> None:
    groups = defaultdict(list)
    for ctl, load, run, r in rows():
        groups[(ctl, load)].append((run, r))
    out = []
    for (ctl, load), eps in groups.items():
        f = lambda k: [float(r[k]) for _, r in eps]    # noqa: E731
        dem, ent, arr, co2 = f("demand"), f("entries"), f("arrived_1800"), f("co2_total_kg")
        row = {"controller": ctl, "load": load, "episodes": len(eps),
               "served_pct": round(100 * sum(arr) / sum(dem), 1), "inserted_pct": round(100 * sum(ent) / sum(dem), 1),
               "co2_per_demand_g": round(mean(c * 1000 / d for c, d in zip(co2, dem)), 1),
               "co2_per_inserted_g": round(mean(c * 1000 / e for c, e in zip(co2, ent)), 1),
               "co2_per_arrived_g": round(mean(c * 1000 / a for c, a in zip(co2, arr)), 1),
               "mean_delay_s": round(mean(f("mean_delay_s")), 1),
               "uphill_starts": round(mean(f("uphill_starts")), 1), "uphill_stops": round(mean(f("uphill_stops")), 1),
               "deadlocks": int(sum(f("deadlock")))}
        runs = defaultdict(lambda: [0.0, 0.0])
        for run, r in eps:
            if run:
                runs[run][0] += float(r["arrived_1800"])
                runs[run][1] += float(r["demand"])
        if runs:
            s = [100 * a / d for a, d in runs.values()]
            row.update(served_run_min=round(min(s), 1), served_run_max=round(max(s), 1))
        out.append(row)
    order = ["Fixed plan", "MaxPressure", "MaxPressure-RT", "MPLight", "IDQN-wait", "CSRD-U", "CSRD-T"]
    out.sort(key=lambda r: (r["load"], order.index(r["controller"])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in out for k in r))
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)
    per_run(groups)


def per_run(groups) -> None:
    """results/diag/runs_val.csv: one row per trained run; served minus the fixed plan on the same files, in % of
    demand (the H2 quantity, computed here on validation), and the run means of the other measures."""
    out = []
    for (ctl, load), eps in groups.items():
        if not eps[0][0]:
            continue
        fixed = {r["file_id"]: float(r["arrived_1800"]) for _, r in groups[("Fixed plan", load)]}
        runs = defaultdict(list)
        for run, r in eps:
            runs[run].append(r)
        for run, rs in sorted(runs.items()):
            f = lambda k: [float(r[k]) for r in rs]    # noqa: E731
            dem, arr, co2 = f("demand"), f("arrived_1800"), f("co2_total_kg")
            out.append({"controller": ctl, "load": load, "run": run, "files": len(rs),
                        "served_pct": round(100 * sum(arr) / sum(dem), 1),
                        "served_minus_fixed_pct": round(100 * mean(a - fixed[r["file_id"]] for a, r in zip(arr, rs))
                                                        / mean(dem), 1),
                        "co2_per_demand_g": round(mean(c * 1000 / d for c, d in zip(co2, dem)), 1),
                        "co2_per_arrived_g": round(mean(c * 1000 / a for c, a in zip(co2, arr)), 1),
                        "mean_delay_s": round(mean(f("mean_delay_s")), 1),
                        "uphill_stops": round(mean(f("uphill_stops")), 1), "deadlocks": int(sum(f("deadlock")))})
    order = ["MPLight", "IDQN-wait", "CSRD-U", "CSRD-T"]
    out.sort(key=lambda r: (r["load"], order.index(r["controller"]), r["run"]))
    with (OUT.parent / "runs_val.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("written", OUT, "and runs_val.csv")


if __name__ == "__main__":
    main()
