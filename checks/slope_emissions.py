"""Check 7.1 of the article-3 brief: does SUMO's emission model react to the road slope?

One vehicle of each class starts from rest on a 300 m single-lane edge, stops for 20 s at 150 m and drives
on to the end. The same run is made on a flat edge and on a 3.8 deg ascent (slope set through the z of the
end node, dz = tan(3.8 deg) * 300 m). Output: CO2 per vehicle and the uphill increase.

Run:  python slope_emissions.py            (needs SUMO_HOME; SUMO 1.26.0 was used)
"""
import csv
import math
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent / "slope_emissions.csv"
BIN = Path(os.environ["SUMO_HOME"]) / "bin"
LENGTH, SLOPES = 300.0, (0.0, 3.8)
# class id: (vClass, emissionClass, mass kg or None); cars/trucks as in Table A4 of article 1
TYPES = {
    "car_HBEFA4": ("passenger", "HBEFA4/PC_petrol_Euro-4", 1850),
    "truck_HBEFA4": ("truck", "HBEFA4/RT_gt7_5-12t_Euro-IV_EGR", 9000),
    "truck_HBEFA3": ("truck", "HBEFA3/HDV_D_EU4", None),
    "sumo_default": (None, None, None),
}


def run(tmp: Path, slope: float) -> dict:
    z = math.tan(math.radians(slope)) * LENGTH
    (tmp / "n.nod.xml").write_text(f'<nodes><node id="A" x="0" y="0" z="0"/>'
                                   f'<node id="B" x="{LENGTH}" y="0" z="{z:.3f}"/></nodes>')
    (tmp / "n.edg.xml").write_text('<edges><edge id="AB" from="A" to="B" numLanes="1" speed="13.9"/></edges>')
    net = tmp / f"net_{slope}.net.xml"
    subprocess.run([str(BIN / "netconvert"), "-n", str(tmp / "n.nod.xml"), "-e", str(tmp / "n.edg.xml"),
                    "-o", str(net), "--no-turnarounds"], check=True, capture_output=True)
    lines = ["<routes>", '<route id="r" edges="AB"/>']
    for i, (tid, (vclass, ecls, mass)) in enumerate(TYPES.items()):
        attrs = "".join(f' {k}="{v}"' for k, v in (("vClass", vclass), ("emissionClass", ecls), ("mass", mass)) if v)
        lines += [f'<vType id="{tid}"{attrs}/>',
                  f'<vehicle id="{tid}" type="{tid}" route="r" depart="{200 * i}" departSpeed="0" departPos="10">'
                  '<stop lane="AB_0" endPos="150" duration="20"/></vehicle>']
    (tmp / "r.rou.xml").write_text("\n".join(lines + ["</routes>"]))
    ti = tmp / f"ti_{slope}.xml"
    subprocess.run([str(BIN / "sumo"), "-n", str(net), "-r", str(tmp / "r.rou.xml"), "--device.emissions.probability",
                    "1", "--tripinfo-output", str(ti), "--no-step-log", "--seed", "1"], check=True, capture_output=True)
    return {t.get("id"): (float(t.find("emissions").get("CO2_abs")) / 1000, float(t.get("duration")))
            for t in ET.parse(ti).getroot()}


version = subprocess.run([str(BIN / "sumo"), "--version"], capture_output=True, text=True).stdout.splitlines()[0]
with tempfile.TemporaryDirectory() as d:
    res = {s: run(Path(d), s) for s in SLOPES}
with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["vehicle_type", "emission_class", "co2_flat_g", "co2_uphill_g", "increase_pct", "duration_flat_s",
                "duration_uphill_s", "sumo_version"])
    for tid, (_, ecls, _) in TYPES.items():
        (a, da), (b, db) = res[0.0][tid], res[3.8][tid]
        w.writerow([tid, ecls or "SUMO default", round(a, 1), round(b, 1), round(100 * (b / a - 1), 1), da, db, version])
        print(f"{tid:13s} flat {a:7.1f} g  uphill {b:7.1f} g  {100 * (b / a - 1):+5.1f} %")
print("written", OUT)
