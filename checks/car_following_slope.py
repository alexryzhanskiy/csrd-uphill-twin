"""Car-following model on a 3.8 deg ascent: Krauss (article 2 twin) vs KraussPS (article-1 code).

Same test as slope_emissions.py: start from rest on a 300 m edge, 20 s stop at 150 m, drive on. Trucks with the
article-1 parameters (HBEFA4 RT 7.5-12 t, 9000 kg, length 7.5 m, accel 0.9, decel 3.0), cars HBEFA4 PC Euro-4.
Prints travel time and CO2 per vehicle on the flat and on the ascent.

Run:  python car_following_slope.py <empty temp folder>     (sumo and netconvert on PATH; SUMO 1.26.0 was used)
"""
import math, subprocess, sys, xml.etree.ElementTree as ET
from pathlib import Path
tmp = Path(sys.argv[1]); L = 300.0
T = {"truck_krauss": 'vClass="truck" emissionClass="HBEFA4/RT_gt7_5-12t_Euro-IV_EGR" mass="9000" length="7.5" accel="0.9" decel="3.0"',
     "truck_kraussPS": 'vClass="truck" carFollowModel="KraussPS" emissionClass="HBEFA4/RT_gt7_5-12t_Euro-IV_EGR" mass="9000" length="7.5" accel="0.9" decel="3.0"',
     "car_krauss": 'emissionClass="HBEFA4/PC_petrol_Euro-4" mass="1850"',
     "car_kraussPS": 'carFollowModel="KraussPS" emissionClass="HBEFA4/PC_petrol_Euro-4" mass="1850"'}
for slope in (0.0, 3.8):
    z = math.tan(math.radians(slope)) * L
    (tmp/"n.nod.xml").write_text(f'<nodes><node id="A" x="0" y="0" z="0"/><node id="B" x="{L}" y="0" z="{z:.3f}"/></nodes>')
    (tmp/"n.edg.xml").write_text('<edges><edge id="AB" from="A" to="B" numLanes="1" speed="13.9"/></edges>')
    subprocess.run(["netconvert","-n",str(tmp/"n.nod.xml"),"-e",str(tmp/"n.edg.xml"),"-o",str(tmp/"n.net.xml"),"--no-turnarounds"],check=True,capture_output=True)
    lines=["<routes>",'<route id="r" edges="AB"/>']
    for i,(k,a) in enumerate(T.items()):
        lines+= [f'<vType id="{k}" {a}/>', f'<vehicle id="{k}" type="{k}" route="r" depart="{200*i}" departSpeed="0" departPos="10"><stop lane="AB_0" endPos="150" duration="20"/></vehicle>']
    (tmp/"r.rou.xml").write_text("\n".join(lines+["</routes>"]))
    subprocess.run(["sumo","-n",str(tmp/"n.net.xml"),"-r",str(tmp/"r.rou.xml"),"--device.emissions.probability","1","--tripinfo-output",str(tmp/"ti.xml"),"--no-step-log","--seed","1"],check=True,capture_output=True)
    for t in ET.parse(tmp/"ti.xml").getroot():
        print(f'{slope:3.1f} {t.get("id"):15s} dur {t.get("duration"):>6s} s  CO2 {float(t.find("emissions").get("CO2_abs"))/1000:7.1f} g')
