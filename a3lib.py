"""Article 3: shared code of the classical controllers and the CSRD measures.

Everything that article 2 already defines is taken from it unchanged:
  * episode metrics (arrivals, deadlock, total delay with unserved vehicles): e13.episode_metrics, imported
    read-only from release_v2/code/kit/e13/e13.py;
  * SUMO options of a baseline episode, the decision loop of MaxPressure (decision every 5 s, 3-s yellow,
    4-s all-red at a street change, green 12-60 s, threshold h, free/field order) and its movement map:
    copied verbatim from release_v2/code/s2c/s2c.py (yellow_state, mp_decide, run_mp, sumo_cmd) and
    s2c_rt.py (right turns in the movement map). `classic.py regress` reproduces article-2 episodes with them.

New for article 3 (definitions as agreed with the authors on 3 Dec 2026, decisions.md):
  * UphillCounter (csrd.py, shared with the RESCO environment): every simulation second, starts and stops on
    the ascent lanes nN_nC_0..2, without and with hysteresis; see csrd.py;
  * mean_queue_veh: halting vehicles (v < 0.1 m/s) on the 12 inbound lanes, every second, averaged;
  * CSRD components per agent step of 5 s (check 7.3): E = CO2 emitted on the inbound lanes during the step
    (g), W and Q = RESCO's waiting-time and queue measures (Signal.observe, 200 m, at the decision instant),
    N_start, N_stop = uphill starts and stops during the step (per-second counting above);
  * CO2 by vehicle class from the tripinfo (unfinished vehicles included).
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RELEASE = Path(os.environ.get("A3_RELEASE", str(HERE.parent / "video-to-sumo-rl" / "release_v2")))
sys.path.insert(0, str(RELEASE / "code" / "kit" / "e13"))
sys.path.insert(0, str(HERE))
import e13  # noqa: E402  (read-only: metric definitions of article 2)

TLS = "nC"
END, DEADLOCK_S = e13.END, e13.DEADLOCK_S
MIN_GREEN, MAX_GREEN, ALLRED_S, YELLOW_S, STEP_S = e13.MIN_GREEN, e13.MAX_GREEN, e13.ALLRED, 3, 5
STREET = e13.STREET
GREEN_STATES = [s for s, _ in sorted(e13.GREENS.items(), key=lambda x: x[1])]
ALLRED_STATE = "srrrsrrrsrrrsrrr"
from csrd import INBOUND, UPHILL, V_STOP, V_START_H, UphillCounter  # noqa: E402,F401  (shared with RESCO)
RESCO_DISTANCE = 200.0
NETS = {"uphill": HERE / "twin" / "uphill.net.xml", "flat": HERE / "twin" / "flat.net.xml",
        "article2": RELEASE / "network" / "intersection.net.xml"}


def backend():
    try:
        import libsumo as tc
        return tc, "libsumo"
    except ImportError:
        sys.path.append(str(Path(os.environ["SUMO_HOME"]) / "tools"))
        import traci as tc
        return tc, "traci"


# ------------------------------------------------------------------ copied from s2c.py (article 2)
def sumo_cmd(net: Path, route: Path, seed: int, trip: Path, end: float = END) -> list[str]:
    """s2c.sumo_cmd (= e13.py baseline_job): the SUMO options of every baseline episode."""
    return ["sumo", "-n", str(net), "-r", str(route), "--begin", "0", "--end", str(int(end)), "--seed", str(seed),
            "--time-to-teleport", "-1", "--tripinfo-output", str(trip), "--tripinfo-output.write-unfinished",
            "--tripinfo-output.write-undeparted", "--device.emissions.probability", "1.0", "--no-step-log", "true",
            "--no-warnings", "true"]


def yellow_state(cur: str, nxt: str) -> str:
    return "".join("y" if a in "Gg" and b in "rs" else a for a, b in zip(cur, nxt))


def movements(net: Path, right_turns: bool) -> dict[int, list[tuple[list[str], list[str]]]]:
    """s2c.movements(): through (s) and left (l) connections green ("G") in each phase, per (approach, exit);
    with right_turns (s2c_rt.py): also the right-turn (r) connections green ("G" or "g") in the phase."""
    mv: dict = {}
    for c in ET.parse(net).getroot().findall("connection"):
        if c.get("tl") != TLS:
            continue
        d = c.get("dir")
        if d not in ("s", "l") and not (right_turns and d == "r"):
            continue
        li = int(c.get("linkIndex"))
        for p, state in enumerate(GREEN_STATES):
            if state[li] == "G" or (d == "r" and state[li] == "g"):
                ins, outs = mv.setdefault((p, c.get("from"), c.get("to")), (set(), set()))
                ins.add(f"{c.get('from')}_{c.get('fromLane')}")
                outs.add(f"{c.get('to')}_{c.get('toLane')}")
    out = {p: [] for p in range(4)}
    for (p, _, _), (ins, outs) in sorted(mv.items()):
        out[p].append((sorted(ins), sorted(outs)))
    return out


def pressures(tc, mov) -> list[int]:
    n = {}

    def cnt(lane):
        if lane not in n:
            n[lane] = tc.lane.getLastStepVehicleNumber(lane)
        return n[lane]
    return [sum(sum(cnt(a) for a in ins) - sum(cnt(b) for b in outs) for ins, outs in mov[p]) for p in range(4)]


def mp_decide(p: list[int], green: int, elapsed: float, variant: str, h: float) -> int:
    if elapsed < MIN_GREEN:
        return green
    forced = elapsed + STEP_S > MAX_GREEN
    if variant == "field":
        nxt = (green + 1) % 4
        return nxt if forced or p[nxt] - p[green] >= h else green
    others = [(green + i) % 4 for i in (1, 2, 3)]
    best = max(others, key=lambda x: p[x])
    return best if forced or p[best] - p[green] >= h else green


def run_mp(tc, ep: "Episode", mov, variant: str, h: float) -> list[tuple[float, int]]:
    green, start, rows = 0, ep.t, []
    tc.trafficlight.setRedYellowGreenState(TLS, GREEN_STATES[0])
    while ep.t < ep.end:
        a = mp_decide(pressures(tc, mov), green, ep.t - start, variant, h)
        if a != green:
            tc.trafficlight.setRedYellowGreenState(TLS, yellow_state(GREEN_STATES[green], GREEN_STATES[a]))
            ep.advance(YELLOW_S)
            if STREET[green] != STREET[a]:
                tc.trafficlight.setRedYellowGreenState(TLS, ALLRED_STATE)
                ep.advance(ALLRED_S)
            if ep.t >= ep.end:
                rows.append((ep.t, green))
                break
            tc.trafficlight.setRedYellowGreenState(TLS, GREEN_STATES[a])
            green, start = a, ep.t
            ep.advance(STEP_S - YELLOW_S)
        else:
            ep.advance(STEP_S)
        rows.append((ep.t, green))
    return rows


def resco_metrics_csv(path: Path, rows: list[tuple[float, int]]) -> None:
    path.write_text("".join(f"{t}, {{}}, {{}}, {{}}, {{'{TLS}': {g}}}, \n" for t, g in rows), encoding="utf-8")


# ------------------------------------------------------------------ new for article 3
class RescoWait:
    """RESCO Signal.observe() waiting time and queue on the inbound lanes within 200 m (as s2c.QueueLog)."""

    def __init__(self, tc, dt: float = STEP_S):
        self.tc, self.dt, self.wait, self.last = tc, dt, {}, None

    def observe(self) -> tuple[float, int]:
        tc, w, q, seen = self.tc, 0.0, 0, set()
        for lane in INBOUND:
            for v in tc.lane.getLastStepVehicleIDs(lane):
                nxt = tc.vehicle.getNextTLS(v)
                if not nxt or nxt[0][2] > RESCO_DISTANCE:
                    continue
                seen.add(v)
                if v in self.wait:
                    self.wait[v] += self.dt
                elif tc.vehicle.getWaitingTime(v) > 0:
                    self.wait[v] = tc.vehicle.getWaitingTime(v)
                if self.wait.get(v, 0) > 0:
                    w += self.wait[v]
                    q += 1
        if self.last is not None:
            for v in self.last - seen:
                self.wait.pop(v, None)
        self.last = seen
        return w, q


class Episode:
    """Steps SUMO one second at a time; after every second updates the uphill counter, the halting sum, the
    green-phase changes and the CO2 on the inbound lanes; every 5 s optionally records the CSRD components."""

    def __init__(self, tc, end: float = END, components: bool = False):
        self.tc, self.end, self.t = tc, end, tc.simulation.getTime()
        self.up = UphillCounter()
        self.halting_sum, self.seconds, self.green, self.changes = 0, 0, None, 0
        self.co2_step, self.comp = 0.0, [] if components else None
        self.rw = RescoWait(tc) if components else None
        self._n0 = dict(self.up.counts)
        if self.rw:
            self.rw.observe()

    def advance(self, n: int) -> None:
        tc = self.tc
        for _ in range(n):
            if self.t >= self.end:
                return
            tc.simulationStep()
            self.t = tc.simulation.getTime()
            self.seconds += 1
            self.up.step(tc)
            self.halting_sum += sum(tc.lane.getLastStepHaltingNumber(ln) for ln in INBOUND)
            g = e13.GREENS.get(tc.trafficlight.getRedYellowGreenState(TLS))
            if g is not None:
                if self.green is not None and g != self.green:
                    self.changes += 1
                self.green = g
            if self.comp is not None:
                self.co2_step += sum(tc.lane.getCO2Emission(ln) for ln in INBOUND) / 1000.0    # mg/s -> g
                if int(self.t) % STEP_S == 0:
                    w, q = self.rw.observe()
                    c = self.up.counts
                    self.comp.append({"E": self.co2_step, "W": w, "Q": q,
                                      "N_start": c["starts"] - self._n0["starts"],
                                      "N_stop": c["stops"] - self._n0["stops"],
                                      "N_start_h": c["starts_h"] - self._n0["starts_h"],
                                      "N_stop_h": c["stops_h"] - self._n0["stops_h"]})
                    self.co2_step, self._n0 = 0.0, dict(c)

    def to_end(self) -> None:
        while self.t < self.end:
            self.advance(1)


def co2_by_class(trip: Path) -> dict[str, float]:
    """CO2 of every tripinfo (unfinished vehicles included) and, for the exploratory CO2 per vehicle-km
    (DEVIATIONS.md, 10 Dec 2026), the distance driven: routeLength, which SUMO writes for an unfinished vehicle as
    the distance driven so far."""
    out = {"co2_total_kg": 0.0, "co2_cars_kg": 0.0, "co2_hdv_kg": 0.0, "distance_km": 0.0}
    for _, el in ET.iterparse(trip):
        if el.tag == "tripinfo":
            out["distance_km"] += float(el.get("routeLength", 0)) / 1000
            em = el.find("emissions")
            if em is not None:
                g = float(em.get("CO2_abs")) / 1e6        # mg -> kg
                out["co2_total_kg"] += g
                out["co2_hdv_kg" if el.get("vType") == "hdv" else "co2_cars_kg"] += g
            el.clear()
    return {k: round(v, 4) for k, v in out.items()}


def episode_row(trip: Path, route: Path, ep: Episode, mcsv: Path | None) -> dict:
    """The brief's section-8 measures plus article 2's episode metrics (e13.episode_metrics, unchanged)."""
    m = e13.safe_metrics(trip, route, END, mcsv, False)
    co2 = co2_by_class(trip)
    c = ep.up.counts
    return {**m, "demand_veh": m.get("demand"), "total_delay_vehh": m.get("total_delay_vh"), **co2,
            "co2_per_veh_g": round(co2["co2_total_kg"] * 1000 / m["demand"], 2) if m.get("demand") else "",
            "uphill_starts": c["starts"], "uphill_stops": c["stops"],
            "uphill_starts_h": c["starts_h"], "uphill_stops_h": c["stops_h"],
            "mean_queue_veh": round(ep.halting_sum / ep.seconds, 3) if ep.seconds else "",
            "phase_changes": ep.changes}
