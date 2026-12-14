"""Article 3: hypothesis tests of protocol section 1 and the exploratory comparisons.

Written on 10 Dec 2026, before the test run, and checked on the validation set first. Needs scipy (the system
Python 3.12 of this machine).

  python analysis.py --set validation|test

Inputs: results/rl/episodes_val|test.csv (MPLight, CSRD-U, CSRD-T), results/krauss/classical_<set>.csv (fixed plan,
MaxPressure, MaxPressure-RT), results/diag/episodes_val|test.csv (IDQN-wait, exploratory, if present).
Outputs in results/analysis_<set>/:
  hypotheses.csv   H1 and H2 exactly as in protocol section 1
  runs.csv         one row per trained run and load: the run means over the files of every measure
  summary.csv      one row per controller and load: mean, 95 % t-interval over runs (trained) and the served share
  comparisons.csv  CSRD-T against every other controller: mean difference, 95 % t-interval, runs better / worse;
                   paired by file against the classical controllers, Welch against the trained ones

The unit of analysis is a run: a measure is first averaged over the 10 files of a load. Exploratory measures
(DEVIATIONS.md): co2_per_arrived_g = CO2 / vehicles arrived by 1800 s, co2_per_vkm_g = CO2 / distance driven
(both over the whole episode, unfinished vehicles included).
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy import stats

HERE = Path(__file__).resolve().parent
CLASSIC = {"fixed": "Fixed plan", "mp_field": "MaxPressure", "mp_rt_field": "MaxPressure-RT"}
LOAD = {"x10": "x1.0", "x12": "x1.2", "x1.0": "x1.0", "x1.2": "x1.2"}
ORDER = ["Fixed plan", "MaxPressure", "MaxPressure-RT", "MPLight", "IDQN-wait", "CSRD-U", "CSRD-T"]
# measure: True if higher is better
MEASURES = {"served_pct": True, "co2_per_veh_g": False, "co2_per_arrived_g": False, "co2_per_vkm_g": False,
            "mean_delay_s": False, "total_delay_vehh": False, "uphill_starts": False, "uphill_stops": False,
            "co2_cars_kg": False, "co2_hdv_kg": False, "mean_queue_veh": False}
ALPHA_H1, ALPHA_H2, MARGIN = 0.05, 0.025, -1.0


def episodes(set_name: str) -> list[dict]:
    out = []
    for r in csv.DictReader((HERE / f"results/krauss/classical_{set_name}.csv").open(encoding="utf-8")):
        if r["net"] == "uphill":
            out.append({**r, "controller": CLASSIC[r["controller"].rsplit("_h", 1)[0]], "run": ""})
    short = {"validation": "val", "test": "test"}[set_name]    # rl.py / diag_wait.py file names
    for p in (f"results/rl/episodes_{short}.csv", f"results/diag/episodes_{short}.csv"):
        if (HERE / p).is_file():
            out += [{**r, "controller": r["config"]} for r in csv.DictReader((HERE / p).open(encoding="utf-8"))]
    for r in out:
        r["load"] = LOAD[r["load"]]
        dem, arr, co2 = float(r["demand"]), float(r["arrived_1800"]), float(r["co2_total_kg"])
        r["served_pct"] = 100 * arr / dem
        r["co2_per_arrived_g"] = co2 * 1000 / arr if arr else ""
        km = r.get("distance_km")
        r["co2_per_vkm_g"] = co2 * 1000 / float(km) if km not in (None, "") and float(km) else ""
    return out


def run_means(eps: list[dict]) -> dict:
    """(controller, load) -> {run: {measure: mean over files}}, plus the per-file rows for pairing."""
    g = defaultdict(lambda: defaultdict(list))
    for r in eps:
        g[(r["controller"], r["load"])][r["run"]].append(r)
    out = {}
    for key, runs in g.items():
        out[key] = {}
        for run, rs in runs.items():
            m = {k: mean(float(r[k]) for r in rs) if all(r.get(k) not in (None, "") for r in rs) else None
                 for k in MEASURES}
            m.update(files=len(rs), deadlocks=sum(int(float(r["deadlock"])) for r in rs),
                     demand=mean(float(r["demand"]) for r in rs), by_file={r["file_id"]: r for r in rs})
            out[key][run] = m
    return out


def ci(xs: list[float]) -> tuple[float, float, float]:
    m = mean(xs)
    if len(xs) < 2:
        return m, m, m
    h = stats.t.ppf(0.975, len(xs) - 1) * stdev(xs) / len(xs) ** 0.5
    return m, m - h, m + h


def holm(ps: list[float], alpha: float) -> list[bool]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej, ok = [False] * len(ps), True
    for rank, i in enumerate(order):
        ok = ok and ps[i] <= alpha / (len(ps) - rank)
        rej[i] = ok
    return rej


def hypotheses(R: dict) -> list[dict]:
    rows = []
    h1 = []
    for load in ("x1.0", "x1.2"):
        t = [m["co2_per_veh_g"] for m in R[("CSRD-T", load)].values()]
        u = [m["co2_per_veh_g"] for m in R[("CSRD-U", load)].values()]
        res = stats.ttest_ind(t, u, equal_var=False)
        h1.append({"hypothesis": "H1", "load": load, "n_runs": f"{len(t)}+{len(u)}", "measure": "co2_per_veh_g",
                   "csrd_t_mean": round(mean(t), 2), "other_mean": round(mean(u), 2),
                   "difference": round(mean(t) - mean(u), 2), "statistic": round(res.statistic, 3),
                   "p": round(res.pvalue, 4), "test": "Welch two-sided, T vs U"})
    for r, rej in zip(h1, holm([r["p"] for r in h1], ALPHA_H1)):
        r["holm_reject"] = rej
        r["supported"] = rej and r["difference"] < 0
    h2 = []
    for load in ("x1.0", "x1.2"):
        fixed = next(iter(R[("Fixed plan", load)].values()))["by_file"]
        d, dl = [], 0
        for m in R[("CSRD-T", load)].values():
            diffs = [float(r["arrived_1800"]) - float(fixed[f]["arrived_1800"]) for f, r in m["by_file"].items()]
            d.append(100 * mean(diffs) / m["demand"])
            dl += m["deadlocks"]
        res = stats.ttest_1samp(d, MARGIN, alternative="greater")
        h2.append({"hypothesis": "H2", "load": load, "n_runs": len(d), "measure": "arrived_1800, CSRD-T - fixed, % demand",
                   "csrd_t_mean": round(mean(d), 2), "other_mean": "", "difference": round(mean(d), 2),
                   "statistic": round(res.statistic, 3), "p": round(res.pvalue, 4),
                   "test": "one-sided t, mean > -1 %", "runs_values": "; ".join(f"{x:.1f}" for x in d),
                   "csrd_t_deadlocks": dl})
    rej = holm([r["p"] for r in h2], ALPHA_H2)
    for r, j in zip(h2, rej):
        r["holm_reject"] = j
        r["supported"] = all(rej) and all(x["csrd_t_deadlocks"] == 0 for x in h2)
    return h1 + h2


def summary(R: dict) -> tuple[list[dict], list[dict]]:
    runs_rows, summ = [], []
    for (ctl, load), runs in sorted(R.items(), key=lambda kv: (kv[0][1], ORDER.index(kv[0][0]))):
        row = {"controller": ctl, "load": load, "runs": len(runs) if next(iter(runs)) else 0,
               "files": sum(m["files"] for m in runs.values()), "deadlocks": sum(m["deadlocks"] for m in runs.values())}
        for k in MEASURES:
            xs = [m[k] for m in runs.values() if m[k] is not None]
            if xs:
                c = ci(xs)
                row[k] = round(c[0], 2)
                if len(xs) > 1:
                    row[k + "_lo"], row[k + "_hi"] = round(c[1], 2), round(c[2], 2)
        summ.append(row)
        for run, m in sorted(runs.items()):
            if run:
                runs_rows.append({"controller": ctl, "load": load, "run": run, "files": m["files"],
                                  "deadlocks": m["deadlocks"],
                                  **{k: round(m[k], 2) for k in MEASURES if m[k] is not None}})
    return runs_rows, summ


def comparisons(R: dict) -> list[dict]:
    out = []
    for load in ("x1.0", "x1.2"):
        T = R[("CSRD-T", load)]
        for other in ORDER:
            if other == "CSRD-T" or (other, load) not in R:
                continue
            O = R[(other, load)]
            classical = list(O) == [""]
            for k, higher in MEASURES.items():
                if any(m[k] is None for m in T.values()) or any(m[k] is None for m in O.values()):
                    continue
                row = {"load": load, "csrd_t_vs": other, "measure": k, "higher_is_better": higher}
                if classical:
                    of = O[""]["by_file"]
                    d = []
                    for m in T.values():
                        val = lambda r: float(r[k]) if k in r and r[k] != "" else None    # noqa: E731
                        pairs = [(val(r), val(of[f])) for f, r in m["by_file"].items()]
                        d.append(mean(a - b for a, b in pairs) if all(a is not None and b is not None for a, b in pairs)
                                 else m[k] - O[""][k])
                    c = ci(d)
                    row.update(method="paired by file, t-interval over CSRD-T runs", difference=round(c[0], 2),
                               lo=round(c[1], 2), hi=round(c[2], 2),
                               runs_better=sum((x > 0) == higher and x != 0 for x in d),
                               runs_worse=sum((x < 0) == higher and x != 0 for x in d))
                else:
                    a, b = [m[k] for m in T.values()], [m[k] for m in O.values()]
                    diff = mean(a) - mean(b)
                    va, vb = stdev(a) ** 2 / len(a), stdev(b) ** 2 / len(b)
                    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb else 1
                    h = stats.t.ppf(0.975, df) * (va + vb) ** 0.5
                    om = mean(b)
                    row.update(method="Welch t-interval of the difference of run means", difference=round(diff, 2),
                               lo=round(diff - h, 2), hi=round(diff + h, 2),
                               runs_better=sum((x > om) == higher and x != om for x in a),
                               runs_worse=sum((x < om) == higher and x != om for x in a))
                out.append(row)
    return out


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=["validation", "test"], required=True)
    a = ap.parse_args()
    R = run_means(episodes(a.set))
    out = HERE / "results" / f"analysis_{a.set}"
    hyp = hypotheses(R)
    runs_rows, summ = summary(R)
    write(out / "hypotheses.csv", hyp)
    write(out / "runs.csv", runs_rows)
    write(out / "summary.csv", summ)
    write(out / "comparisons.csv", comparisons(R))
    for r in hyp:
        print({k: r[k] for k in ("hypothesis", "load", "csrd_t_mean", "other_mean", "difference", "p", "holm_reject",
                                 "supported")})
    print("written", out)


if __name__ == "__main__":
    main()
