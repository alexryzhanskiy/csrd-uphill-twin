"""Article 3: training and frozen evaluation of the three trained configurations (protocol sections 4-6).

The RESCO copy is article 2's E13 copy (upstream RESCO fc65e91 + release_v2/code/kit/resco_integration/
resco_e13.patch, applied by its apply_to_resco.py) plus the article-3 changes marked `# A3` (CSRD observation
states.drq_norm1_pt_csrd, rewards rewards.csrd_u / csrd_t, agents IDQN_CSRD_U / IDQN_CSRD_T, the per-second
probe of csrd.py in MultiSignal, the maps prybuzka_a3*). Every run uses the final article-2 design L2:

  --mode field --min_green 12 --max_green 60 --allred_mode street --mplight_phase fixed --allred 4
  --undeparted, plus --a3 (per-second CSRD probe; per-episode a3_<e>.json)

Commands (run with the environment of this folder: .venv\\Scripts\\python.exe rl.py ...):
  setup              map folders resco/resco_benchmark/environments/prybuzka_a3*: the uphill twin and the
                     demand sets, every file checked against demand/<set>/SHA256SUMS; writes rl_maps.json
  smoke              every configuration, 2 episodes on the x1.0 training map and 1 validation episode
                     (runs_smoke/); checks the observation size, rewards and the probe files
  train [--jobs N]   3 configurations x 2 loads x 5 runs of 100 episodes; run k: --tr k --seed 42+k (SUMO
                     seed 42+k+episode); training files in turn; per-episode measures in episodes.csv
  eval --set validation|test [--jobs N]
                     every trained policy, greedy among the admissible actions, one 1800-s episode per file,
                     SUMO seed 1000+e (--tr 958); test needs --confirm-test, a frozen protocol
                     (protocol.sha256) and a complete validation run
  collect            results/rl/training_curves.csv, episodes_val.csv, episodes_test.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a3lib as L  # noqa: E402

E13 = L.e13
RESCO = HERE / "resco"
BENCH = RESCO / "resco_benchmark"
CONFIGS = {"MPLight": "MPLight", "CSRD-U": "IDQN_CSRD_U", "CSRD-T": "IDQN_CSRD_T"}
LOADS = {"x10": "x1.0", "x12": "x1.2"}
SET_KEY = {"train": "tr", "validation": "va", "test": "te"}
MAPS = {(s, ld): f"prybuzka_a3{k}{ld[1:]}" for s, k in SET_KEY.items() for ld in LOADS}
MAP_END = {"prybuzka_a3tr10": 1500.0}    # every other map: 1800 s
FLAGS = ["--mode", "field", "--min_green", "12", "--max_green", "60", "--allred_mode", "street",
         "--mplight_phase", "fixed", "--allred", "4", "--undeparted", "--a3"]
GLOBAL_SEED, EVAL_TRIAL, EVAL_SEED0 = 42, 958, 1000    # eval: SUMO seed 42 + 958 + e = 1000 + e
RUNS_K, EPISODES = range(1, 6), 100
RESULTS = HERE / "results" / "rl"


def log(msg: str, runs: Path) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / "rl.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def child_env() -> dict:
    import sumo    # the eclipse-sumo wheel of this environment
    env = os.environ.copy()
    env.update(PYTHONPATH=str(RESCO), SUMO_HOME=sumo.SUMO_HOME, LIBSUMO_AS_TRACI="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", RESCO_NO_BEEP="1", CUDA_VISIBLE_DEVICES="")
    return env


def routes_of(map_name: str) -> list[Path]:
    """MultiSignal.reset(): episode e uses sorted(glob(routes/*.rou.xml))[(e - 1) % n]."""
    return sorted((BENCH / "environments" / map_name / "routes").glob("*.rou.xml"))


# ------------------------------------------------------------------ setup
def cmd_setup(a) -> int:
    net = L.NETS["uphill"]
    record = {"net_source": str(net.relative_to(HERE)), "net_sha256": sha256(net), "maps": {}}
    for (set_name, load), m in MAPS.items():
        sums = HERE / "demand" / set_name / "SHA256SUMS"
        if not sums.is_file():
            sys.exit(f"{sums} missing: make the demand set first")
        files = sorted((ln.split()[1], ln.split()[0]) for ln in sums.read_text().splitlines()
                       if ln.split()[1].startswith(load + "/"))
        d = BENCH / "environments" / m
        (d / "routes").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(net, d / "intersection.net.xml")
        entries = []
        for i, (relpath, want) in enumerate(files, 1):
            src = HERE / "demand" / set_name / relpath
            if sha256(src) != want:
                sys.exit(f"{src}: SHA-256 differs from {sums}")
            seed = src.name.rsplit("_s", 1)[1].split(".")[0]
            name = "gen_1.rou.xml" if i == 1 else f"gen_1_r{i:02d}_s{seed}.rou.xml"    # article-2 naming
            dst = d / "routes" / name
            if not dst.is_file() or sha256(dst) != want:
                if dst.exists():
                    os.chmod(dst, 0o666)
                shutil.copyfile(src, dst)
            entries.append({"file": f"routes/{name}", "source": f"demand/{set_name}/{relpath}", "sha256": want})
        extra = [p.name for p in (d / "routes").glob("*.rou.xml") if f"routes/{p.name}" not in {e["file"] for e in entries}]
        if extra:
            sys.exit(f"{d / 'routes'}: unexpected files {extra}")
        if [p.name for p in routes_of(m)] != [e["file"].split("/")[1] for e in entries]:
            sys.exit(f"{m}: episode order differs from the demand file order")
        record["maps"][m] = {"set": set_name, "load": load, "files": entries}
        print(f"{m}: {len(entries)} route files")
    (HERE / "rl_maps.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print("written rl_maps.json")
    return 0


def check_maps() -> None:
    rec = json.loads((HERE / "rl_maps.json").read_text(encoding="utf-8"))
    for m, info in rec["maps"].items():
        d = BENCH / "environments" / m
        if sha256(d / "intersection.net.xml") != rec["net_sha256"]:
            sys.exit(f"{m}: network differs from rl_maps.json (run setup)")
        if len(routes_of(m)) != len(info["files"]):
            sys.exit(f"{m}: route files differ from rl_maps.json (run setup)")


# ------------------------------------------------------------------ runs
def main_cmd(agent: str, map_name: str, trial: int, eps: int, log_dir: Path, extra: list[str]) -> list[str]:
    return [sys.executable, "main.py", "--agent", agent, "--map", map_name, "--tr", str(trial), "--eps", str(eps),
            "--procs", "1", "--libsumo", "True", "--log_dir", str(log_dir) + os.sep, *FLAGS, *extra]


def run_main(cmd: list[str], log_dir: Path) -> int:
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "main.log").open("w", encoding="utf-8") as f:
        return subprocess.run(cmd, cwd=BENCH, env=child_env(), stdout=f, stderr=subprocess.STDOUT).returncode


def episode_measures(folder: Path, e: int, route: Path, end: float) -> dict:
    """Protocol section 7: article 2's episode metrics, CO2 by class, the per-second measures of the probe."""
    trip, mcsv, a3 = folder / f"tripinfo_{e}.xml", folder / f"metrics_{e}.csv", folder / f"a3_{e}.json"
    m = E13.safe_metrics(trip, route, end, mcsv if mcsv.is_file() else None, False)
    row = {**m, "demand_veh": m.get("demand"), "total_delay_vehh": m.get("total_delay_vh"),
           "phase_changes": m.get("switches")}
    if m.get("tripinfo_ok"):
        co2 = L.co2_by_class(trip)
        row.update(co2, co2_per_veh_g=round(co2["co2_total_kg"] * 1000 / m["demand"], 2) if m.get("demand") else "")
    if a3.is_file():
        row.update(json.loads(a3.read_text(encoding="utf-8"))["summary"])
    return row


def train_job(cfg: str, load: str, k: int, runs: Path, eps: int) -> dict:
    job = runs / "train" / f"{cfg}_{load}_k{k}"
    if (job / "done.json").is_file():
        return {"status": "already done", "job": job.name}
    if job.exists():
        shutil.rmtree(job)
    m = MAPS[("train", load)]
    seed = GLOBAL_SEED + k
    t0, started = time.time(), datetime.now().isoformat(timespec="seconds")
    rc = run_main(main_cmd(CONFIGS[cfg], m, k, eps, job, ["--seed", str(seed), "--save_freq", str(eps)]), job)
    folder = E13.run_folder(job)
    n = E13.episodes_in(folder)
    mm = E13.RUN_RE.match(folder.name) if folder else None
    ckpt = E13.checkpoint_of(folder, mm["alg"]) if mm else None
    routes, end = routes_of(m), MAP_END.get(m, 1800.0)
    rows = []
    for e in range(1, n + 1):
        route = routes[(e - 1) % len(routes)]
        rows.append({"config": cfg, "load": LOADS[load], "run": k, "episode": e, "route_file": route.name,
                     "sumo_seed": GLOBAL_SEED + k + e, **episode_measures(folder, e, route, end)})
    write_csv(job / "episodes.csv", rows)
    ok = rc == 0 and n == eps and ckpt is not None and ckpt.is_file()
    info = {"status": "done" if ok else f"FAILED (exit {rc}, {n} episodes; see {job / 'main.log'})",
            "config": cfg, "agent": CONFIGS[cfg], "load": LOADS[load], "map": m, "run": k, "episodes": n,
            "seed": seed, "sumo_seeds": f"{seed + 1}-{seed + eps}", "flags": FLAGS, "returncode": rc,
            "minutes": round((time.time() - t0) / 60, 2), "started": started,
            "run_folder": str(folder.relative_to(HERE)) if folder else "",
            "checkpoint": str(ckpt.relative_to(HERE)) if ckpt else "",
            "checkpoint_sha256": sha256(ckpt) if ok else ""}
    (job / ("done.json" if ok else "failed.json")).write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def eval_job(cfg: str, load: str, k: int, set_name: str, runs: Path, n_eps: int | None = None) -> dict:
    d = runs / "eval" / set_name / f"{cfg}_{load}_k{k}"
    out = d / "eval.json"
    if out.is_file() and json.loads(out.read_text(encoding="utf-8"))["status"] == "done":
        return {"status": "already done", "job": d.name}
    tr = json.loads((runs / "train" / f"{cfg}_{load}_k{k}" / "done.json").read_text(encoding="utf-8"))
    ckpt = HERE / tr["checkpoint"]
    if sha256(ckpt) != tr["checkpoint_sha256"]:
        sys.exit(f"{ckpt}: checkpoint changed after training")
    if d.exists():
        shutil.rmtree(d)
    m = MAPS[(set_name, load)]
    routes = routes_of(m)
    eps = n_eps or len(routes)
    t0 = time.time()
    rc = run_main(main_cmd(CONFIGS[cfg], m, EVAL_TRIAL, eps, d, ["--ckpt", str(ckpt)]), d)
    folder = E13.run_folder(d)
    rows = []
    for e in range(1, eps + 1):
        rows.append({"config": cfg, "load": LOADS[load], "run": k, "set": set_name, "file_id": e,
                     "route_file": routes[e - 1].name, "sumo_seed": EVAL_SEED0 + e,
                     **(episode_measures(folder, e, routes[e - 1], 1800.0) if folder else {"tripinfo_ok": 0})})
    ok = rc == 0 and all(r.get("tripinfo_ok") for r in rows)
    info = {"status": "done" if ok else f"FAILED (exit {rc}; see {d / 'main.log'})", "config": cfg,
            "load": LOADS[load], "run": k, "set": set_name, "map": m, "trial": EVAL_TRIAL,
            "checkpoint": tr["checkpoint"], "checkpoint_sha256": tr["checkpoint_sha256"],
            "minutes": round((time.time() - t0) / 60, 2), "episodes": rows}
    d.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def pool(jobs: list, workers: int, what: str, runs: Path) -> list[dict]:
    log(f"{what}: {len(jobs)} jobs on {workers} processes", runs)
    infos, t0 = [], time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn): name for name, fn in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            info = f.result()
            infos.append(info)
            el = (time.time() - t0) / 60
            log(f"  {i}/{len(jobs)} {futs[f]}: {info['status']} ({info.get('minutes', 0)} min; {el:.0f} min "
                f"elapsed)", runs)
    return infos


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ commands
def cmd_train(a) -> int:
    check_maps()
    runs = HERE / "runs"
    E13.keep_awake()
    jobs = [(f"{c}_{ld}_k{k}", (lambda c=c, ld=ld, k=k: train_job(c, ld, k, runs, EPISODES)))
            for k in RUNS_K for ld in ("x12", "x10") for c in CONFIGS]    # x1.2 first: the longer episodes
    infos = pool(jobs, a.jobs, "train", runs)
    bad = [i for i in infos if i["status"] not in ("done", "already done")]
    log(f"train: finished, {len(bad)} failed" + (" (run again to retry them)" if bad else ""), runs)
    return 1 if bad else 0


def cmd_eval(a) -> int:
    check_maps()
    runs = HERE / "runs"
    if a.set == "test":
        if not a.confirm_test:
            sys.exit("the locked test runs once, after validation: add --confirm-test")
        ph = HERE / "protocol.sha256"
        if not ph.is_file() or ph.read_text().split()[0] != sha256(HERE / "protocol.md"):
            sys.exit("protocol.md is not frozen (protocol.sha256 missing or different)")
        val = [runs / "eval" / "validation" / f"{c}_{ld}_k{k}" / "eval.json"
               for c in CONFIGS for ld in LOADS for k in RUNS_K]
        if not all(p.is_file() and json.loads(p.read_text(encoding="utf-8"))["status"] == "done" for p in val):
            sys.exit("validation is not complete")
    E13.keep_awake()
    jobs = [(f"{a.set} {c}_{ld}_k{k}", (lambda c=c, ld=ld, k=k: eval_job(c, ld, k, a.set, runs)))
            for k in RUNS_K for ld in LOADS for c in CONFIGS]
    infos = pool(jobs, a.jobs, f"eval {a.set}", runs)
    bad = [i for i in infos if i["status"] not in ("done", "already done")]
    log(f"eval {a.set}: finished, {len(bad)} failed", runs)
    return 1 if bad else 0


def cmd_collect(a) -> int:
    runs = HERE / "runs"
    curves = [r for p in sorted((runs / "train").glob("*/episodes.csv")) for r in csv.DictReader(p.open(encoding="utf-8"))]
    if curves:
        write_csv(RESULTS / "training_curves.csv", curves)
    for s, name in (("validation", "episodes_val.csv"), ("test", "episodes_test.csv")):
        rows = [r for p in sorted((runs / "eval" / s).glob("*/eval.json"))
                for r in json.loads(p.read_text(encoding="utf-8"))["episodes"]]
        if rows:
            write_csv(RESULTS / name, rows)
    print("written", RESULTS)
    return 0


def cmd_smoke(a) -> int:
    check_maps()
    runs = HERE / "runs_smoke"
    if runs.exists():
        shutil.rmtree(runs)
    infos = pool([(c, (lambda c=c: train_job(c, "x10", 1, runs, 2))) for c in CONFIGS], a.jobs, "smoke train", runs)
    problems = [f"{i['config']}: {i['status']}" for i in infos if i["status"] != "done"]
    if not problems:
        infos = pool([(c, (lambda c=c: eval_job(c, "x10", 1, "validation", runs, 1))) for c in CONFIGS], a.jobs,
                     "smoke eval", runs)
        problems += [f"{i['config']} eval: {i['status']}" for i in infos if i["status"] != "done"]
    for c in CONFIGS:
        job = runs / "train" / f"{c}_x10_k1"
        folder = E13.run_folder(job)
        for e in (1, 2):
            p = folder / f"a3_{e}.json" if folder else None
            if not p or not p.is_file():
                problems.append(f"{c}: a3_{e}.json missing")
                continue
            s = json.loads(p.read_text(encoding="utf-8"))
            summ = s["summary"]
            if c != "MPLight" and summ["reward_steps"] == 0:
                problems.append(f"{c}: no CSRD reward logged")
            if not 1500 <= summ["seconds"] <= 1509:    # RESCO ends with the step that reaches 1500 s
                problems.append(f"{c}: probe saw {summ['seconds']} s, not 1500-1509")
            log(f"smoke {c} episode {e}: {summ}", runs)
        rows = list(csv.DictReader((job / "episodes.csv").open(encoding="utf-8")))
        for r in rows:
            log(f"smoke {c} episode {r['episode']}: arrived_1500 {r['arrived_1500']}/{r['demand']}, deadlock "
                f"{r['deadlock']}, co2_per_veh_g {r.get('co2_per_veh_g')}, uphill stops {r.get('uphill_stops')}", runs)
    log("smoke: " + ("passed" if not problems else "PROBLEMS: " + "; ".join(problems)), runs)
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    for name in ("smoke", "train"):
        p = sub.add_parser(name)
        p.add_argument("--jobs", type=int, default=3 if name == "smoke" else max(1, (os.cpu_count() or 2) - 2))
    p = sub.add_parser("eval")
    p.add_argument("--set", choices=["validation", "test"], required=True)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--confirm-test", action="store_true")
    sub.add_parser("collect")
    a = ap.parse_args()
    return {"setup": cmd_setup, "smoke": cmd_smoke, "train": cmd_train, "eval": cmd_eval,
            "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
