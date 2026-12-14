#!/usr/bin/env python3
"""Article 3: the classical controllers (fixed plan, tuned MaxPressure, tuned MaxPressure with right turns)
and the checks that need no training (brief, sections 4, 6 and 7).

    python classic.py regress           reproduce article-2 episodes (fixed plan, tuned MaxPressure) on the
                                        article-2 twin and demand: the copied code must give the same metrics
    python classic.py tune [--loads x10 x12]
                                        MaxPressure and MaxPressure-RT, grid h in {0,2,4,6,8,12} x {free, field},
                                        on the 20 training files per load of the uphill twin, SUMO seeds
                                        1042 + k + e (k = 1..5, file index e), paired fixed plan; score and
                                        ranking of article 2 (rule 5.1: e13.rank); writes out/tune/tuned.json
                                        and mp_tuning.csv
    python classic.py scaling           check 7.3: fixed plan on the training files (seed 1000 + e), CSRD
                                        components per 5-s step; writes csrd_scaling.csv
    python classic.py check74           check 7.4: fixed plan and both tuned MaxPressure variants on the flat
                                        and the uphill twin, validation files, seed 1000 + e; sanity_slope.csv
    python classic.py eval --set validation|test [--locked-ok]
                                        the three classical controllers on the uphill twin, one episode per
                                        file, SUMO seed 1000 + e (the same for every controller and run)

Options: --jobs N (parallel SUMO processes, default: CPU threads - 1); --demand DIR (default ./demand; ./demand_kps
holds the KraussPS sets) and --tag NAME (results in results/NAME, episodes in out/NAME) to run the
car-following variants side by side. One JSON per
episode in out/; a restart skips finished episodes. SUMO through libsumo (version printed per episode).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a3lib as L  # noqa: E402

H_GRID, VARIANTS, KS = (0, 2, 4, 6, 8, 12), ("free", "field"), range(1, 6)
LOADS = {"x10": "x1.0", "x12": "x1.2"}
DEMAND = HERE / "demand"
RESULTS = HERE / "results"
EVAL_SEED0 = 1000


# ------------------------------------------------------------------ jobs
def files(set_name: str, load: str) -> list[tuple[int, Path]]:
    fs = sorted((DEMAND / set_name / load).glob("*.rou.xml"))
    return list(enumerate(fs, 1))


def run_job(job: dict) -> tuple[str, str, float]:
    dest = Path(job["dest"])
    if dest.is_file():
        return job["id"], "skip", 0.0
    tc, bname = L.backend()
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="a3_") as w:
        trip, mcsv = Path(w) / "tripinfo.xml", None
        tc.start(L.sumo_cmd(Path(job["net"]), Path(job["route"]), job["seed"], trip))
        try:
            ep = L.Episode(tc, components=job.get("components", False))
            rows = None
            if job["ctrl"] in ("mp", "mp_rt"):
                mov = L.movements(Path(job["net"]), right_turns=job["ctrl"] == "mp_rt")
                rows = L.run_mp(tc, ep, mov, job["variant"], job["h"])
            ep.to_end()
            version = tc.getVersion()[1]
        finally:
            tc.close()
        if rows is not None:
            mcsv = Path(w) / "metrics.csv"
            L.resco_metrics_csv(mcsv, rows)
        row = {**job["row"], **L.episode_row(trip, Path(job["route"]), ep, mcsv)}
        res = {"job": job["id"], "row": row, "seconds": round(time.time() - t0, 2), "sumo": version,
               "backend": bname, "records_sha256": L.e13.records_hash(trip)}
        if ep.comp is not None:
            res["components"] = ep.comp
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(res), encoding="utf-8")
    os.replace(tmp, dest)
    return job["id"], "done", res["seconds"]


def run_pool(jobs: list[dict], n: int) -> None:
    todo = [j for j in jobs if not Path(j["dest"]).is_file()]
    print(f"{len(jobs)} episodes, {len(jobs) - len(todo)} done, {len(todo)} to run on {n} processes", flush=True)
    if not todo:
        return
    t0, done = time.time(), 0
    with Pool(n) as p:
        for jid, status, sec in p.imap_unordered(run_job, todo):
            done += 1
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"  {done}/{len(todo)}  {el / 60:.1f} min, about {el / done * (len(todo) - done) / 60:.0f} min "
                      f"left", flush=True)


def job(out: Path, stage: str, ctrl: str, net: str, route: Path, seed: int, e: int, k, load: str,
        variant: str = "", h="", components: bool = False) -> dict:
    name = ctrl if ctrl == "fixed" else f"{ctrl}_{variant}_h{h}"
    dest = out / stage / net / load / name / f"k{k}_e{e}.json"
    return {"id": f"{stage}/{net}/{load}/{name}/k{k}_e{e}", "dest": str(dest), "ctrl": ctrl, "variant": variant,
            "h": h, "net": str(L.NETS[net]), "route": str(route), "seed": seed, "components": components,
            "row": {"stage": stage, "controller": name, "net": net, "load": load, "run": k, "file_id": e,
                    "route_file": route.name, "sumo_seed": seed}}


def rows_of(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.rglob("*.json"))]


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print("written", path)


# ------------------------------------------------------------------ commands
def cmd_regress(a) -> int:
    """Fixed plan and MaxPressure (tuned for x1.0: free, h = 8) on the article-2 validation x1.0 file 1, run
    k = 1 (seed 1044), against release_v2/results (e13/baseline_episodes.csv, s2c/eval_episodes.csv)."""
    rel = L.RELEASE
    maps = json.loads((rel / "code/kit/resco_integration/maps_e13.json").read_text(encoding="utf-8"))["maps"]
    src = next(f["source"] for f in maps["prybuzka_va10"]["files"] if f["target"] == "routes/gen_1.rou.xml")
    route = rel / src
    ref_f = next(r for r in csv.DictReader((rel / "results/e13/baseline_episodes.csv").open(encoding="utf-8"))
                 if r["policy"] == "Fixed plan" and r["map"] == "prybuzka_va10" and r["episode"] == "1"
                 and r["training_run"] == "1")
    ref_m = next(r for r in csv.DictReader((rel / "results/s2c/eval_episodes.csv").open(encoding="utf-8"))
                 if r["map"] == "prybuzka_va10" and r["episode"] == "1" and r["training_run"] == "1")
    seed = int(ref_f["sumo_seed"])
    jobs = [job(a.out, "regress", "fixed", "article2", route, seed, 1, 1, "x10"),
            job(a.out, "regress", "mp", "article2", route, seed, 1, 1, "x10", "free", 8)]
    run_pool(jobs, min(a.jobs, 2))
    keys = ["demand", "entries", "arrived_1500", "arrived_1800", "unfinished", "not_inserted", "deadlock",
            "longest_no_arrival_s", "total_delay_vh", "mean_delay_s", "switches", "clearance_s"]
    ok = True
    for j, ref in zip(jobs, (ref_f, ref_m)):
        got = json.loads(Path(j["dest"]).read_text(encoding="utf-8"))["row"]
        diff = {k: (ref[k], got[k]) for k in keys if k in ref and str(ref[k]) != str(got[k]) and
                not (ref[k] == "" and got[k] in ("", None))}
        print(f"{j['ctrl']}: {'identical' if not diff else diff}  (route {src}, seed {seed})")
        ok &= not diff
    ref_mov = json.loads((rel / "results/s2c_rt/movements.json").read_text(encoding="utf-8"))
    for key, rt in (("pre_registered", False), ("right_turn", True)):
        mine = {str(p): v for p, v in L.movements(L.NETS["article2"], right_turns=rt).items()}
        same = json.dumps(mine, sort_keys=True) == json.dumps(ref_mov[key], sort_keys=True)
        print(f"movement map {key}: {'identical' if same else 'DIFFERENT'} (results/s2c_rt/movements.json)")
        ok &= same
    (a.out / "regress" / "result.json").write_text(json.dumps({"identical": ok}), encoding="utf-8")
    return 0 if ok else 1


def cmd_tune(a) -> int:
    jobs = []
    for load in a.loads:
        for e, route in files("train", load):
            for k in KS:
                seed = L.e13.GLOBAL_SEED + L.e13.TRIAL_OFFSET + k + e
                jobs.append(job(a.out, "tune", "fixed", "uphill", route, seed, e, k, load))
                for ctrl in ("mp", "mp_rt"):
                    for v in VARIANTS:
                        for h in H_GRID:
                            jobs.append(job(a.out, "tune", ctrl, "uphill", route, seed, e, k, load, v, h))
    run_pool(jobs, a.jobs)
    tuned, table = {"rule": "article 2, rule 5.1 (e13.rank) on the 20 training files x 5 seeds per load"}, []
    for load in a.loads:
        base = a.out / "tune" / "uphill" / load
        fixed = {(r["row"]["file_id"], r["row"]["run"]): r["row"] for r in rows_of(base / "fixed")}
        for ctrl in ("mp", "mp_rt"):
            cands = []
            for v in VARIANTS:
                for h in H_GRID:
                    mine = [r["row"] for r in rows_of(base / f"{ctrl}_{v}_h{h}")]
                    pairs = [(r, fixed[(r["file_id"], r["run"])]) for r in mine]
                    dem = st.mean(r["demand"] for r, _ in pairs)
                    dl = sum(r["deadlock"] for r, _ in pairs)
                    cands.append({"variant": v, "h": h, "episodes": len(pairs), "demand": round(dem, 2),
                                  "score": round(100 * st.mean(r["arrived_1800"] - f["arrived_1800"]
                                                               for r, f in pairs) / dem, 4),
                                  "deadlocks": dl, "deadlock": int(dl > 0),
                                  "delay": round(st.mean(r["mean_delay_s"] for r, _ in pairs), 2)})
            ranked = L.e13.rank(cands)
            tuned[f"{ctrl}/{load}"] = ranked[0]
            table += [{"variant": "MaxPressure" if ctrl == "mp" else "MaxPressure-RT", "load": LOADS[load],
                       "phase_order": c["variant"], "eta": c["h"], "score": c["score"], "rank": c["rank"],
                       "deadlocks": c["deadlocks"], "mean_delay_s": c["delay"], "episodes": c["episodes"]}
                      for c in ranked]
    (a.out / "tune" / "tuned.json").write_text(json.dumps(tuned, indent=1), encoding="utf-8")
    write_csv(RESULTS / "mp_tuning.csv", table)
    print(json.dumps(tuned, indent=1))
    return 0


def tuned(a, ctrl: str, load: str) -> tuple[str, int]:
    t = json.loads((a.out / "tune" / "tuned.json").read_text(encoding="utf-8"))[f"{ctrl}/{load}"]
    return t["variant"], t["h"]


def classical_jobs(a, stage: str, set_name: str, nets: list[str]) -> list[dict]:
    jobs = []
    for load in ("x10", "x12"):
        for e, route in files(set_name, load):
            for net in nets:
                seed = EVAL_SEED0 + e
                jobs.append(job(a.out, stage, "fixed", net, route, seed, e, "NA", load))
                for ctrl in ("mp", "mp_rt"):
                    v, h = tuned(a, ctrl, load)
                    jobs.append(job(a.out, stage, ctrl, net, route, seed, e, "NA", load, v, h))
    return jobs


def cmd_scaling(a) -> int:
    jobs = [job(a.out, "scaling", "fixed", "uphill", route, EVAL_SEED0 + e, e, "NA", load, components=True)
            for load in ("x10", "x12") for e, route in files("train", load)]
    run_pool(jobs, a.jobs)
    comp = {}
    for load in ("x10", "x12"):
        for r in rows_of(a.out / "scaling" / "uphill" / load):
            for c in r["components"]:
                for k, v in c.items():
                    comp.setdefault((load, k), []).append(v)
    n_lanes, out = len(L.INBOUND), []
    for k in ("E", "W", "Q", "N_start", "N_stop", "N_start_h", "N_stop_h"):
        pooled = comp[("x10", k)] + comp[("x12", k)]
        m, sd = st.mean(pooled), st.pstdev(pooled)
        d = float(f"{m / n_lanes:.2g}") if m > 0 else ""
        out.append({"component": k, "mean_per_step": round(m, 4), "sd_per_step": round(sd, 4), "divisor_d": d,
                    "divisor_rule": "d = mean / |L| (2 significant digits), |L| = 12: X / (|L| d) has mean 1",
                    "mean_x10": round(st.mean(comp[("x10", k)]), 4), "mean_x12": round(st.mean(comp[("x12", k)]), 4),
                    "steps": len(pooled)})
    write_csv(RESULTS / "csrd_scaling.csv", out)
    for r in out:
        print(r["component"], r["mean_per_step"], r["sd_per_step"], r["divisor_d"])
    return 0


def cmd_check74(a) -> int:
    jobs = classical_jobs(a, "check74", "validation", ["flat", "uphill"])
    run_pool(jobs, a.jobs)
    rows = []
    for r in rows_of(a.out / "check74"):
        x = r["row"]
        rows.append({"controller": x["controller"], "slope_deg": 3.8 if x["net"] == "uphill" else 0.0,
                     "load": LOADS[x["load"]], "file_id": x["file_id"], "co2_total_kg": x["co2_total_kg"],
                     "total_delay_vehh": x["total_delay_vehh"], "co2_cars_kg": x["co2_cars_kg"],
                     "co2_hdv_kg": x["co2_hdv_kg"], "arrived_1800": x["arrived_1800"], "demand_veh": x["demand_veh"],
                     "deadlock": x["deadlock"], "uphill_starts": x["uphill_starts"], "uphill_stops": x["uphill_stops"],
                     "uphill_starts_h": x["uphill_starts_h"], "uphill_stops_h": x["uphill_stops_h"],
                     "sumo_seed": x["sumo_seed"]})
    rows.sort(key=lambda r: (r["controller"], r["load"], r["slope_deg"], r["file_id"]))
    write_csv(RESULTS / "sanity_slope.csv", rows)
    print("controller load: CO2 flat -> uphill (S_beta), served flat / uphill")
    for ctrl in ("fixed", "mp_", "mp_rt_"):
        for load in ("x1.0", "x1.2"):
            mine = [r for r in rows if r["load"] == load and (r["controller"] == ctrl if ctrl == "fixed" else
                    r["controller"].startswith(ctrl) and not (ctrl == "mp_" and r["controller"].startswith("mp_rt")))]
            f = [r for r in mine if r["slope_deg"] == 0]
            u = [r for r in mine if r["slope_deg"] > 0]
            cf, cu = st.mean(r["co2_total_kg"] for r in f), st.mean(r["co2_total_kg"] for r in u)
            sf = 100 * sum(r["arrived_1800"] for r in f) / sum(r["demand_veh"] for r in f)
            su = 100 * sum(r["arrived_1800"] for r in u) / sum(r["demand_veh"] for r in u)
            print(f"  {mine[0]['controller']:18s} {load}: {cf:7.1f} -> {cu:7.1f} kg ({100 * (cu / cf - 1):+.2f} %), "
                  f"served {sf:.1f} / {su:.1f} %")
    return 0


def cmd_eval(a) -> int:
    if a.set == "test" and not a.locked_ok:
        sys.exit("the test set is locked: run once, with --locked-ok, after all training is finished")
    run_pool(classical_jobs(a, a.set, a.set, ["uphill"]), a.jobs)
    write_csv(RESULTS / f"classical_{a.set}.csv", [r["row"] for r in rows_of(a.out / a.set)])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["regress", "tune", "scaling", "check74", "eval"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--demand", type=Path, default=HERE / "demand")
    ap.add_argument("--tag", default="")
    ap.add_argument("--loads", nargs="+", default=["x10", "x12"])
    ap.add_argument("--set", choices=["validation", "test"])
    ap.add_argument("--locked-ok", action="store_true")
    a = ap.parse_args()
    global DEMAND, RESULTS
    DEMAND = a.demand.resolve()
    RESULTS = HERE / "results" / a.tag if a.tag else HERE / "results"
    a.out = a.out or (HERE / "out" / a.tag if a.tag else HERE / "out")
    RESULTS.mkdir(parents=True, exist_ok=True)
    return {"regress": cmd_regress, "tune": cmd_tune, "scaling": cmd_scaling, "check74": cmd_check74,
            "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
