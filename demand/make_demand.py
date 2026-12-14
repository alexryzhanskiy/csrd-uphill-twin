"""Article 3, step 2: demand sets with heavy vehicles (brief, sections 3.2-3.3 and check 7.2).

1. routeSampler realizations of the article-2 turn counts (x1.0: counts/turn_counts_edges.xml, x1.2:
   counts/turn_counts_12.xml), made exactly like the article-2 files (release_v2/code/tools/demandlib.py:
   `routeSampler -r network/candidate.rou.xml -t <counts> -o <out> --seed <s>`, default options otherwise,
   time stamp removed). New seeds, checked to be disjoint from every seed in the article-2 generation logs:

     set         x1.0         x1.2         files
     train       8001-8020    8101-8120    20 + 20
     validation  8201-8210    8301-8310    10 + 10
     test        8401-8410    8501-8510    10 + 10   (locked: SHA-256 in test/SHA256SUMS; never simulated
                                                     before the final run)

2. Vehicle class. In every file and every movement (route), round(0.2 n) of the n vehicles become heavy
   vehicles (Python round, ties to even); which ones is drawn with random.Random(<routeSampler seed>), so the
   share is 20 % per movement and the assignment is fixed by the file's seed. The class is written into the
   file (`type="car"` / `type="hdv"`) with the two vType definitions, so SUMO's seed does not change it. Classes
   of Table A4 of article 1: car HBEFA4/PC_petrol_Euro-4, 1850 kg, otherwise SUMO's default passenger car
   (as in article 2); heavy vehicle vClass truck, HBEFA4/RT_gt7_5-12t_Euro-IV_EGR, 9000 kg, length 7.5 m,
   accel 0.9 m/s2, decel 3.0 m/s2 (article-1 code). Car-following model: SUMO's default (Krauss), as in
   article 2; --cf KraussPS sets the slope-aware model for both classes. Every vehicle gets
   departSpeed="max" (the article-2 files used SUMO's default 0): vehicles inserted at the start of the
   ascent edge would otherwise accelerate from rest there whatever the controller does.

3. Check 7.2: per file, the vehicles per (5-min interval, movement) equal the turn counts after the classes
   are assigned (check_7_2_<sets>.csv; the script stops on a mismatch). The interval of a vehicle is the one
   routeSampler drew it for (its id prefix): a depart rounded to 0.01 s can fall on the interval's end.
   Heavy-vehicle shares per movement: hdv_share_<sets>.csv.

Run:  python make_demand.py [--release <release_v2>] [--cf Krauss|KraussPS] [--sets train,validation,test]
                            [--out DIR]   (default: this folder; e.g. ../demand_kps for the KraussPS sets)
      (SUMO 1.26.0, SUMO_HOME set; writes train/, validation/, test/ next to this script and refuses to
      overwrite an existing test set)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
HDV_SHARE = 0.2
SETS = {"train": {"x10": range(8001, 8021), "x12": range(8101, 8121)},
        "validation": {"x10": range(8201, 8211), "x12": range(8301, 8311)},
        "test": {"x10": range(8401, 8411), "x12": range(8501, 8511)}}
COUNTS = {"x10": "counts/turn_counts_edges.xml", "x12": "counts/turn_counts_12.xml"}
VTYPES = ('    <vType id="car" emissionClass="HBEFA4/PC_petrol_Euro-4" mass="1850"{cf}/>\n'
          '    <vType id="hdv" vClass="truck" emissionClass="HBEFA4/RT_gt7_5-12t_Euro-IV_EGR" mass="9000" '
          'length="7.5" accel="0.9" decel="3.0"{cf}/>\n')


def used_seeds(release: Path) -> set[int]:
    seeds = set()
    for p in release.rglob("generation_log.json"):
        for v in json.loads(p.read_text(encoding="utf-8")).values():
            if isinstance(v, dict):
                seeds.update(v.get("seeds", []))
    return seeds


def assign_classes(raw: Path, out: Path, seed: int, cf: str) -> dict[str, tuple[int, int]]:
    """Writes `out` with type="car"/"hdv" per vehicle; returns {movement: (vehicles, hdv)}."""
    text = raw.read_text(encoding="utf-8")
    vehicles = re.findall(r'<vehicle id="([^"]+)" depart="[^"]+">\s*<route edges="([^"]+)"/>', text)
    if len(vehicles) != text.count("<vehicle "):
        sys.exit(f"{raw}: unexpected vehicle layout")
    by_move = defaultdict(list)
    for vid, edges in vehicles:
        by_move[edges].append(vid)
    rng, hdv, shares = random.Random(seed), set(), {}
    for move in sorted(by_move):
        ids = by_move[move]
        k = round(HDV_SHARE * len(ids))
        hdv.update(rng.sample(ids, k))
        shares[move] = (len(ids), k)
    text = re.sub(r'<vehicle id="([^"]+)" depart=',
                  lambda m: f'<vehicle id="{m.group(1)}" type="{"hdv" if m.group(1) in hdv else "car"}" '
                                f'departSpeed="max" depart=',
                  text)
    cf_attr = "" if cf == "Krauss" else f' carFollowModel="{cf}"'
    text = re.sub(r"(<routes [^>]*>\n)", lambda m: m.group(1) + VTYPES.format(cf=cf_attr), text, count=1)
    out.write_text(text, encoding="utf-8", newline="\n")
    return shares


def check_counts(path: Path, counts: list, dl) -> list[list]:
    """Vehicles per (interval, from, to) against the turn counts; returns mismatching rows."""
    got = Counter()
    by_begin = {float(iv.begin): (float(iv.end), iv.id) for iv in counts}
    for v in dl.read_routes(path):
        # routeSampler names a vehicle <interval begin>_<n>; the depart is rounded to 0.01 s, so a vehicle of
        # [300, 600) may depart at 600.00 (as noted for article 2). The interval comes from the id.
        begin, t = float(v.id.split("_")[0]), float(v.depart_str)
        end, iv = by_begin[begin]
        if not begin <= t <= end:
            return [[path.name, iv, v.id, "depart", v.depart_str, "outside interval"]]
        f, to = v.edges.split()[0], v.edges.split()[-1]
        got[(iv, f, to)] += 1
    want = {(iv.id, f, t): c for iv in counts for f, t, c in iv.relations}
    keys = set(want) | set(got)
    return [[path.name, *k, want.get(k, 0), got.get(k, 0)] for k in sorted(keys) if want.get(k, 0) != got.get(k, 0)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[2] / "video-to-sumo-rl" / "release_v2")
    ap.add_argument("--cf", choices=["Krauss", "KraussPS"], default="Krauss")
    ap.add_argument("--sets", default="train,validation,test", help="comma-separated subset of the sets")
    ap.add_argument("--out", type=Path, help="output root (default: this folder)")
    a = ap.parse_args()
    todo = a.sets.split(",")
    root = (a.out or HERE).resolve()
    rel = a.release.resolve()
    sys.path.insert(0, str(rel / "code" / "tools"))
    import demandlib as dl                                                      # noqa: E402

    new = {s for loads in SETS.values() for r in loads.values() for s in r}
    clash = new & used_seeds(rel)
    if clash:
        sys.exit(f"seeds already used in article 2: {sorted(clash)}")
    if "test" in todo and (root / "test").exists():
        sys.exit("test/ exists: the locked test set is never regenerated")
    sumo_home = dl.find_sumo_home(None)
    version = dl.sumo_version(sumo_home)
    candidate = rel / "network" / "candidate.rou.xml"
    log_path = root / "generation_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
    share_rows, check_rows, n_files = [], [], 0
    for name, loads in SETS.items():
        if name not in todo:
            continue
        if any(v.get("car_following") != a.cf for v in log.values()):
            sys.exit("the existing sets were made with another --cf")
        sums = []
        for load, seeds in loads.items():
            counts_path = rel / COUNTS[load]
            counts = dl.read_counts(counts_path)
            for seed in seeds:
                raw = root / "work" / name / load / f"{name}_{load}_s{seed}.rou.xml"
                out = root / name / load / raw.name
                out.parent.mkdir(parents=True, exist_ok=True)
                cmd = dl.routesampler_cmd(sys.executable, sumo_home, candidate, counts_path, raw, seed)
                dl.run_routesampler(cmd, sumo_home, raw)
                shares = assign_classes(raw, out, seed, a.cf)
                bad = check_counts(out, counts, dl)
                check_rows += bad or [[out.name, "all", "", "", "equal", "equal"]]
                if bad:
                    sys.exit(f"check 7.2 failed for {out}: {bad[:5]}")
                n = sum(v for v, _ in shares.values())
                k = sum(h for _, h in shares.values())
                share_rows += [[out.name, m, v, h, round(100 * h / v, 1)] for m, (v, h) in shares.items()]
                log[f"{name}/{load}/{out.name}"] = {
                    "set": name, "load": load, "seeds": [seed], "counts_file": COUNTS[load],
                    "expected_total": dl.counts_total(counts), "vehicles": n, "hdv": k,
                    "hdv_rule": "round(0.2 n) per movement, random.Random(seed)", "car_following": a.cf,
                    "sumo_version": version, "command": dl.display_cmd(cmd, sumo_home),
                    "raw_sha256": dl.sha256(raw), "sha256": dl.sha256(out), "created_utc": dl.utc_now()}
                sums.append(f"{dl.sha256(out)}  {load}/{out.name}")
                n_files += 1
                print(f"{name}/{load}/{out.name}: {n} vehicles, {k} hdv ({100 * k / n:.1f} %)")
        (root / name / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    log_path.write_text(json.dumps(log, indent=1), encoding="utf-8")
    for fname, head, rows in ((f"hdv_share_{'_'.join(todo)}.csv", ["file", "movement", "vehicles", "hdv", "share_pct"], share_rows),
                              (f"check_7_2_{'_'.join(todo)}.csv", ["file", "interval", "from", "to", "counts", "vehicles"], check_rows)):
        with (root / fname).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head] + rows)
    print(f"{n_files} files; check 7.2 passed for all")


if __name__ == "__main__":
    main()
