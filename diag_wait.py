"""Article 3, exploratory diagnostic (DEVIATIONS.md, 8 Dec 2026; not part of the frozen protocol).

Article 2's IDQN-wait (RESCO agent `IDQN`: observation states.drq_norm1, reward rewards.wait_norm, the
article-2 IDQN hyperparameters) trained and validated on the same uphill twin with 20 % heavy vehicles, the
same design L2, the same training files, seeds and episode count as the three protocol configurations. It
separates the effect of the scenario (slope, heavy vehicles) from the effect of the CSRD rewards. Uses the
functions of rl.py unchanged; the runs go to runs_diag/, the results to results/diag/. On 10 Dec 2026, before
the test run, it was decided to evaluate IDQN-wait on the test set too, as an exploratory configuration
(DEVIATIONS.md).

Commands (.venv\\Scripts\\python.exe diag_wait.py ...):
  smoke              2 training episodes and 1 validation episode (runs_diag_smoke/)
  train [--jobs N]   x1.0 and x1.2, runs k = 1..5, 100 episodes
  eval --set validation|test [--jobs N]
                     every file of the set
  collect            results/diag/training_curves.csv, episodes_val.csv, episodes_test.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rl  # noqa: E402

CFG, AGENT = "IDQN-wait", "IDQN"
rl.CONFIGS = {CFG: AGENT}    # rl.train_job / eval_job look the agent up here; rl.py itself is unchanged
RUNS, RESULTS = HERE / "runs_diag", HERE / "results" / "diag"


def cmd_smoke(a) -> int:
    rl.check_maps()
    runs = HERE / "runs_diag_smoke"
    if runs.exists():
        shutil.rmtree(runs)
    t = rl.train_job(CFG, "x10", 1, runs, 2)
    print(t["status"])
    if t["status"] != "done":
        return 1
    v = rl.eval_job(CFG, "x10", 1, "validation", runs, 1)
    print(v["status"], {k: v["episodes"][0].get(k) for k in ("arrived_1800", "demand", "deadlock", "co2_per_veh_g")})
    return 0 if v["status"] == "done" else 1


def cmd_train(a) -> int:
    rl.check_maps()
    rl.E13.keep_awake()
    jobs = [(f"{CFG}_{ld}_k{k}", (lambda ld=ld, k=k: rl.train_job(CFG, ld, k, RUNS, rl.EPISODES)))
            for k in rl.RUNS_K for ld in ("x12", "x10")]
    bad = [i for i in rl.pool(jobs, a.jobs, "diag train", RUNS) if i["status"] not in ("done", "already done")]
    return 1 if bad else 0


def cmd_eval(a) -> int:
    rl.check_maps()
    rl.E13.keep_awake()
    jobs = [(f"{a.set} {CFG}_{ld}_k{k}", (lambda ld=ld, k=k: rl.eval_job(CFG, ld, k, a.set, RUNS)))
            for k in rl.RUNS_K for ld in rl.LOADS]
    bad = [i for i in rl.pool(jobs, a.jobs, f"diag eval {a.set}", RUNS) if i["status"] not in ("done", "already done")]
    return 1 if bad else 0


def cmd_collect(a) -> int:
    curves = [r for p in sorted((RUNS / "train").glob("*/episodes.csv")) for r in csv.DictReader(p.open(encoding="utf-8"))]
    if curves:
        rl.write_csv(RESULTS / "training_curves.csv", curves)
    for s, name in (("validation", "episodes_val.csv"), ("test", "episodes_test.csv")):
        rows = [r for p in sorted((RUNS / "eval" / s).glob("*/eval.json"))
                for r in json.loads(p.read_text(encoding="utf-8"))["episodes"]]
        if rows:
            rl.write_csv(RESULTS / name, rows)
    print("written", RESULTS)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
        if name == "eval":
            p.add_argument("--set", choices=["validation", "test"], default="validation")
    sub.add_parser("collect")
    a = ap.parse_args()
    return {"smoke": cmd_smoke, "train": cmd_train, "eval": cmd_eval, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
