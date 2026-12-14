"""Heavy-vehicle share in the video counts (question «20 % or the real share» of the article-3 brief).

Reads the per-class turning-movement tables of both recordings of 31 Mar 2025 (08:24 and 09:38 windows) and
writes the share of trucks and buses, overall and per approach. Classes are those of the detector (YOLO);
its «truck» also takes vans and pickups, so the share of HBEFA heavy vehicles is at most this value.

Run:  python hdv_share.py
"""
import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]          # TrafficVideos_RL2/data
OUT = Path(__file__).resolve().parent / "hdv_share.csv"
FILES = {"08:24": DATA / "movements_matrix.csv", "09:38": DATA / "movements_matrix_0938.csv"}
HDV = {"truck", "bus"}

rows = []
for window, path in FILES.items():
    tot, hdv, cls = defaultdict(int), defaultdict(int), defaultdict(int)
    for r in csv.DictReader(path.open(encoding="utf-8")):
        n = int(r["count"])
        for key in (r["entry"], "all"):
            tot[key] += n
            hdv[key] += n * (r["cls"] in HDV)
        cls[r["cls"]] += n
    for key in sorted(tot, key=lambda k: (k != "all", k)):
        rows.append([window, key, tot[key], hdv[key], round(100 * hdv[key] / tot[key], 1),
                     cls["truck"] if key == "all" else "", cls["bus"] if key == "all" else ""])
with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["window", "approach", "vehicles", "trucks_buses", "share_pct", "trucks_all", "buses_all"])
    w.writerows(rows)
for r in rows:
    print(*r)
print("written", OUT)
