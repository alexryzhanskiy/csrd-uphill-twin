"""Article 3: the CSRD measures, shared by the classical controllers (a3lib.py, classic.py) and the RESCO
environment (resco/resco_benchmark: states.drq_norm1_pt_csrd, rewards.csrd_u / csrd_t, MultiSignal probe).
No SUMO or article-2 imports, so RESCO can import it as it is.

  * UphillCounter: every simulation second, on the inbound lanes of the ascent (nN_nC_0..2): a stop is a
    vehicle's change from v >= 0.1 m/s to v < 0.1 m/s (SUMO's halting threshold), a start the change back.
    Counted twice: without hysteresis, and with hysteresis (a stopped vehicle starts only above 0.5 m/s). A
    start is counted only after a stop on these lanes, so the acceleration of a vehicle inserted at rest is
    never a start. A vehicle's state is forgotten when it leaves these lanes.
  * Components of an agent step (protocol 4.1): E = CO2 emitted on the 12 inbound lanes during the step (g),
    W and Q = RESCO's waiting time and queue (Signal.observe, 200 m) at the decision instant, N_start and
    N_stop = uphill starts and stops during the step.
  * Rewards (protocol 4.2): component j normalized as X_j / (|L| d_j); universal (8) and topographic (9) of
    article 1, each divided by the sum of its weights, clipped to [-5, 5].
  * StepProbe: the per-second hook of the RESCO environment (MultiSignal.step_sim) that accumulates the above
    per lane and per episode, and the per-episode measures of protocol section 7 (uphill starts and stops,
    mean halting queue on the inbound lanes, clipped steps).
"""
from __future__ import annotations

import json

INBOUND = ["nS_nC_2", "nS_nC_0", "nS_nC_1", "nW_nC_2", "nW_nC_0", "nW_nC_1",
           "nN_nC_2", "nN_nC_0", "nN_nC_1", "nE_nC_2", "nE_nC_0", "nE_nC_1"]    # RESCO Signal.lanes order
UPHILL = ["nN_nC_0", "nN_nC_1", "nN_nC_2"]
V_STOP, V_START_H = 0.1, 0.5
LANES = 12
# check 7.3, results/krauss/csrd_scaling.csv (fixed plan, uphill twin, training files, 8 Dec 2026)
DIVISORS = {"E": 55.0, "W": 680.0, "Q": 6.0, "N_start": 0.20, "N_stop": 0.21}
WEIGHTS = {"csrd_u": {"E": 0.5, "W": 0.1}, "csrd_t": {"W": 1.5, "Q": 0.5, "N_start": 0.7, "N_stop": 0.7}}
CLIP = 5.0


class UphillCounter:
    """Per-second starts and stops on the ascent lanes, without and with hysteresis (see module doc)."""

    def __init__(self, lanes=UPHILL):
        self.lanes = list(lanes)
        self.plain, self.hyst = {}, {}            # vehicle -> stopped?
        self.fresh, self.fresh_h = set(), set()    # first seen stopped (inserted at rest): no start counted
        self.counts = {k: 0 for k in ("starts", "stops", "starts_h", "stops_h")}
        self.per_lane = {ln: {k: 0 for k in self.counts} for ln in self.lanes}

    def step(self, tc) -> None:
        seen = set()
        for ln in self.lanes:
            pl = self.per_lane[ln]
            for v in tc.lane.getLastStepVehicleIDs(ln):
                seen.add(v)
                s = tc.vehicle.getSpeed(v)
                stopped = s < V_STOP
                if v not in self.plain:
                    self.plain[v] = self.hyst[v] = stopped
                    if stopped:
                        self.fresh.add(v)
                        self.fresh_h.add(v)
                    continue
                if self.plain[v] != stopped:
                    if stopped or v not in self.fresh:
                        k = "stops" if stopped else "starts"
                        self.counts[k] += 1
                        pl[k] += 1
                    self.fresh.discard(v)
                self.plain[v] = stopped
                hprev = self.hyst[v]
                hnow = (s < V_START_H) if hprev else (s < V_STOP)
                if hprev != hnow:
                    if hnow or v not in self.fresh_h:
                        k = "stops_h" if hnow else "starts_h"
                        self.counts[k] += 1
                        pl[k] += 1
                    self.fresh_h.discard(v)
                self.hyst[v] = hnow
        for v in set(self.plain) - seen:
            self.plain.pop(v, None)
            self.hyst.pop(v, None)
            self.fresh.discard(v)
            self.fresh_h.discard(v)


def normalized(c: dict) -> dict:
    """X_j / (|L| d_j) for the five components of an agent step."""
    return {j: c[j] / (LANES * d) for j, d in DIVISORS.items()}


def reward(name: str, c: dict) -> tuple[float, float]:
    """(unclipped, clipped) reward `name` (csrd_u or csrd_t) of an agent step with components c."""
    n = normalized(c)
    w = WEIGHTS[name]
    raw = -sum(wj * n[j] for j, wj in w.items()) / sum(w.values())
    return raw, min(CLIP, max(-CLIP, raw))


class StepProbe:
    """Per-second hook of the RESCO environment. second() after every simulation second; take() at every
    decision instant returns the per-lane E, N_start, N_stop since the previous take(); log_reward() records
    the reward of the step; summary() gives the per-episode measures."""

    def __init__(self):
        self.up = UphillCounter()
        self.e_lane = {ln: 0.0 for ln in INBOUND}
        self._n0 = {ln: dict(self.up.per_lane[ln]) for ln in UPHILL}
        self.halting_sum, self.seconds = 0, 0
        self.steps, self.clipped, self.rewards = 0, 0, []

    def second(self, tc) -> None:
        self.seconds += 1
        self.up.step(tc)
        for ln in INBOUND:
            self.e_lane[ln] += tc.lane.getCO2Emission(ln) / 1000.0    # mg/s over 1 s -> g
        self.halting_sum += sum(tc.lane.getLastStepHaltingNumber(ln) for ln in INBOUND)

    def take(self) -> dict:
        lanes = {}
        for ln in INBOUND:
            pl, p0 = self.up.per_lane.get(ln), self._n0.get(ln)
            lanes[ln] = {"e": self.e_lane[ln],
                         "n_start": pl["starts"] - p0["starts"] if pl else 0,
                         "n_stop": pl["stops"] - p0["stops"] if pl else 0}
        self.e_lane = {ln: 0.0 for ln in INBOUND}
        self._n0 = {ln: dict(self.up.per_lane[ln]) for ln in UPHILL}
        return lanes

    def log_reward(self, name: str, c: dict) -> float:
        raw, clipped = reward(name, c)
        self.steps += 1
        self.clipped += raw != clipped
        self.rewards.append({**{k: round(v, 3) for k, v in c.items()}, "raw": round(raw, 4)})
        return clipped

    def summary(self) -> dict:
        c = self.up.counts
        return {"uphill_starts": c["starts"], "uphill_stops": c["stops"], "uphill_starts_h": c["starts_h"],
                "uphill_stops_h": c["stops_h"], "seconds": self.seconds,
                "mean_queue_veh": round(self.halting_sum / self.seconds, 4) if self.seconds else 0.0,
                "reward_steps": self.steps, "clipped_steps": self.clipped,
                "clipped_pct": round(100 * self.clipped / self.steps, 3) if self.steps else 0.0}

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"summary": self.summary(), "steps": self.rewards}, f)
