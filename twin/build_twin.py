"""Article 3, step 1: the flat and the uphill twin of the Svobody - Prybuzka intersection.

Both nets are built with netconvert from the article-2 sources (release_v2/network: nodes, edges, connections,
signal program) and the article-2 options (--no-turnarounds). The uphill net differs only in the elevation of
node nN: z = -tan(3.8 deg) * L, with L the length of the northern edges in the flat net (106.40 m: the
120 m between node centres minus the junction), as the brief puts it (dz = 0.0664 L). The inbound lanes of the northern approach (nN_nC) climb to the
intersection and the outbound lanes (nC_nN) descend from it. SUMO measures lane length in 3D, so both edges of
the northern arm get an explicit length equal to their flat length; the two twins then differ in z only.

Checks (written to twin_checks.json, the script stops on a failure):
  1. the rebuilt flat net equals release_v2/network/intersection.net.xml (header comment ignored);
  2. the uphill net has the same edges, lanes, connections and signal program, the same lane lengths, and
     differs from the flat net in z coordinates only;
  3. TraCI: getSlope of a vehicle on every inbound lane of nN_nC is 3.8 deg (+-0.05), 0 on the other approaches.

Run:  python build_twin.py [--src <release_v2/network>]      (SUMO 1.26.0: netconvert and sumo on PATH,
                                                              SUMO_HOME set for traci)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOPE_DEG = 3.8
NORTH = ("nN_nC", "nC_nN")
SOURCES = ("nodes.nod.xml", "edges.edg.xml", "conn.con.xml", "tls.tll.xml")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def netconvert(d: Path, nodes: Path, edges: Path, out: Path) -> None:
    subprocess.run(["netconvert", "-n", str(nodes), "-e", str(edges), "-x", str(d / "conn.con.xml"),
                    "-i", str(d / "tls.tll.xml"), "-o", str(out), "--no-turnarounds"], check=True,
                   capture_output=True)


def body(p: Path) -> str:
    """Net file without the generator comment (it holds paths and a time stamp)."""
    return re.sub(r"<!--.*?-->", "", p.read_text(encoding="utf-8"), count=1, flags=re.S).strip()


def strip_z(text: str) -> str:
    """Drop the third coordinate of every x,y,z triple and every z= attribute, for a z-blind comparison."""
    text = re.sub(r"(-?\d+\.\d+),(-?\d+\.\d+),(-?\d+\.\d+)", r"\1,\2", text)
    text = re.sub(r'(<edge id="(?:nN_nC|nC_nN)"[^>]*?) length="[^"]*"', r"\1", text)   # the explicit length
    return re.sub(r' z="[^"]*"', "", text)


def lane_lengths(net: Path) -> dict[str, float]:
    return {ln.get("id"): float(ln.get("length")) for ln in ET.parse(net).getroot().iter("lane")}


def traci_slopes(net: Path, tmp: Path) -> dict[str, float]:
    """One vehicle per inbound lane, held 60 m before the stop line; returns getSlope per lane."""
    sys.path.append(str(Path(os.environ["SUMO_HOME"]) / "tools"))
    import traci                                                            # noqa: E402
    root = ET.parse(net).getroot()
    inbound = [ln for e in root.iter("edge") if e.get("id", "").endswith("_nC") for ln in e.iter("lane")]
    routes = ["<routes>"]
    for i, ln in enumerate(inbound):
        edge = ln.get("id").rsplit("_", 1)[0]
        routes += [f'<route id="r{i}" edges="{edge}"/>',
                   f'<vehicle id="v{i}" route="r{i}" depart="0" departLane="{ln.get("index")}" departPos="20">'
                   f'<stop lane="{ln.get("id")}" endPos="{float(ln.get("length")) - 60:.1f}" duration="100"/>'
                   f"</vehicle>"]
    (tmp / "slope.rou.xml").write_text("\n".join(routes + ["</routes>"]))
    traci.start(["sumo", "-n", str(net), "-r", str(tmp / "slope.rou.xml"), "--no-step-log", "--seed", "1"])
    try:
        for _ in range(30):
            traci.simulationStep()
        return {traci.vehicle.getLaneID(v): round(traci.vehicle.getSlope(v), 3) for v in traci.vehicle.getIDList()}
    finally:
        traci.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=Path(__file__).resolve().parents[2] / "video-to-sumo-rl" / "release_v2" / "network")
    a = ap.parse_args()
    src = a.src.resolve()
    out = {"source": str(src), "source_sha256": {f: sha256(src / f) for f in SOURCES}, "slope_deg": SLOPE_DEG}
    out["sumo"] = subprocess.run(["sumo", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    flat, slope = HERE / "flat.net.xml", HERE / "uphill.net.xml"
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for f in SOURCES:
            shutil.copy(src / f, tmp / f)
        netconvert(tmp, tmp / "nodes.nod.xml", tmp / "edges.edg.xml", flat)

        # check 1: the flat rebuild equals the article-2 net
        same = body(flat) == body(src / "intersection.net.xml")
        out["check1_flat_equals_release"] = same
        if not same:
            sys.exit("check 1 failed: the rebuilt flat net differs from release_v2/network/intersection.net.xml")

        # uphill sources: z of nN from the flat edge length, explicit 2D length of the northern edges
        flat_len = lane_lengths(flat)
        north_len = {flat_len[f"nN_nC_{i}"] for i in range(3)} | {flat_len[f"nC_nN_{i}"] for i in range(3)}
        if len(north_len) != 1:
            sys.exit(f"lanes of the northern arm differ in flat length: {north_len}")
        length = north_len.pop()
        dz = -round(math.tan(math.radians(SLOPE_DEG)) * length, 3)
        out["edge_length_m"], out["dz_nN_m"] = length, dz
        nodes = ET.parse(tmp / "nodes.nod.xml")
        for n in nodes.getroot().iter("node"):
            n.set("z", f"{dz:.3f}" if n.get("id") == "nN" else "0")
        nodes.write(tmp / "nodes_uphill.nod.xml", encoding="UTF-8", xml_declaration=True)
        edges = ET.parse(tmp / "edges.edg.xml")
        for e in edges.getroot().iter("edge"):
            if e.get("id") in NORTH:
                e.set("length", f"{length:.2f}")
        edges.write(tmp / "edges_uphill.edg.xml", encoding="UTF-8", xml_declaration=True)
        netconvert(tmp, tmp / "nodes_uphill.nod.xml", tmp / "edges_uphill.edg.xml", slope)

        # check 2: same structure, same lengths, differences in z only
        up_len = lane_lengths(slope)
        out["check2_same_lane_lengths"] = up_len == flat_len
        out["check2_z_only"] = strip_z(body(flat)) == strip_z(body(slope))
        if not out["check2_same_lane_lengths"]:
            diff = {k: (flat_len[k], up_len.get(k)) for k in flat_len if up_len.get(k) != flat_len[k]}
            sys.exit(f"check 2 failed, lane lengths differ: {diff}")
        if not out["check2_z_only"]:
            a_, b_ = strip_z(body(flat)).splitlines(), strip_z(body(slope)).splitlines()
            bad = [(x, y) for x, y in zip(a_, b_) if x != y][:5]
            sys.exit(f"check 2 failed, nets differ beyond z: {bad}")

        # check 3: TraCI slope per inbound lane
        s_up, s_flat = traci_slopes(slope, tmp), traci_slopes(flat, tmp)
        out["check3_slope_uphill"], out["check3_slope_flat"] = s_up, s_flat
        ok = all(abs(v - SLOPE_DEG) <= 0.05 if k.startswith("nN_nC") else abs(v) <= 0.05 for k, v in s_up.items())
        ok &= all(abs(v) <= 0.05 for v in s_flat.values()) and len(s_up) == 12
        out["check3_ok"] = ok
        if not ok:
            sys.exit(f"check 3 failed: {s_up}")
    out["sha256"] = {flat.name: sha256(flat), slope.name: sha256(slope)}
    (HERE / "twin_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
