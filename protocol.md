# Article 3, section 5: experiment protocol

**Status: FROZEN on 8 Dec 2026, before the first training run.** SHA-256 of this file is in `protocol.sha256`.
Every later change goes to `DEVIATIONS.md` with its date and whether it was made before or after the test run.

Sources: the brief «Технічне завдання: експеримент для статті 3 (розділ 5)»; the decisions agreed on
3 Dec 2026 (`../data/outbox_HNU/decisions.md`); article 2 package `release_v2` (repository
`alexryzhanskiy/video-to-sumo-rl`, branch `main`, commit d9c28db); article 1 code (`alexryzhanskiy/RESCO`).

## 1. Hypotheses

The unit of analysis is a training run. For each run, the measure is averaged over the 10 test files of a load.

- **H1 (primary).** CSRD-T (topographic reward) has lower total CO₂ per vehicle of demand (`co2_per_veh_g`) than
  CSRD-U (universal reward) at ×1.0 and at ×1.2. Test: two-sided Welch t-test on the 5 + 5 run means per load,
  Holm correction over the two loads, α = 0.05.
- **H2.** CSRD-T serves no fewer vehicles than the field fixed plan, with a margin of 1 % of demand, at both
  loads. Measure: `arrived_1800`. Per run, the difference CSRD-T − fixed plan is averaged over the test files and
  divided by the mean demand. Test: one-sided t-test of mean difference > −1 % at level 0.025, Holm correction
  over the two loads. H2 also needs no deadlock in any test episode of CSRD-T.

Exploratory comparisons, without tests: delay, uphill starts and stops, CO₂ by vehicle class, and CSRD-T against
MPLight and both MaxPressure variants. They are reported as means with 95 % t-intervals and the number of runs
where CSRD-T is better or worse.

## 2. Digital twin (`twin/build_twin.py`, `twin/twin_checks.json`)

- **Flat twin.** The article-2 net, rebuilt with netconvert 1.26.0 from `release_v2/network` with
  `--no-turnarounds`. Check: it is identical to `release_v2/network/intersection.net.xml`.
- **Uphill twin.** The same sources, plus node elevation z(nN) = −tan 3.8° · L = −7.067 m. L = 106.40 m is the
  length of the northern edges (the 120 m between node centres minus the junction), as the brief puts it
  (Δz = 0.0664 L). The inbound lanes `nN_nC_0..2` climb to the intersection; the outbound lanes `nC_nN_*`
  descend from it. Both northern edges get an explicit length of 106.40 m, because SUMO measures length in 3D.
  Checks: the uphill net has the same edges, lanes, connections, signal program and lane lengths as the flat
  net and differs from it in z only; TraCI `vehicle.getSlope` gives 3.80° on the three ascent lanes and 0° on
  every other inbound lane.
- **Signal program.** The field program, unchanged: 4 green phases, 120-s cycle. Phases 0 and 1 are Svobody
  through and left arrow; phases 2 and 3 are the same for Prybuzka.
- SHA-256: `flat.net.xml` a0c0972d…b8264e, `uphill.net.xml` 4fd8e5aa…a19694 (in full in `twin_checks.json`).

## 3. Demand (`demand/make_demand.py`)

**Route files.** routeSampler realizations of the article-2 turn counts, ×1.0 (1355 vehicles) and ×1.2 (1626
vehicles). They are made exactly like the article-2 files: candidate routes `network/candidate.rou.xml`, default
options, time stamp removed. Seeds are checked to be disjoint from all 167 seeds in the article-2 generation
logs.

| Set | ×1.0 seeds | ×1.2 seeds | Files | Purpose |
|---|---|---|---|---|
| train | 8001–8020 | 8101–8120 | 20 + 20 | training; MaxPressure tuning; divisors (7.3) |
| validation | 8201–8210 | 8301–8310 | 10 + 10 | deadlock check before the test; check 7.4 |
| test (locked) | 8401–8410 | 8501–8510 | 10 + 10 | one run after all training |

**Vehicle classes.** Heavy vehicles are 20 % of every movement: in each file and movement, round(0.2 n) of the
n vehicles (ties to even). The vehicles are drawn with `random.Random(<file seed>)`. The class is written into
the route file, so SUMO's seed does not change it. The brief asked for a `vTypeDistribution` with a fixed seed;
writing the class into the file gives the same fixed assignment, with an exact 20 % per movement. The measured
share in the video is 5–6 %, so 20 % is a "what if" scenario, together with the ascent. Buses are not modelled
separately (0.4 % in the video).

**Insertion speed.** Every vehicle has `departSpeed="max"`, on both twins (article 2 used SUMO's default 0). With
speed 0, a vehicle inserted at the start of the ascent edge would accelerate from rest there whatever the
controller does, and that start would load the uphill counters and emissions. Applied on 8 Dec 2026, before
freezing; the earlier runs with speed 0 are kept in `archive/v1_departspeed0/`.

| Class | vType | Parameters |
|---|---|---|
| Car | `car` | `HBEFA4/PC_petrol_Euro-4`, 1850 kg; otherwise SUMO's default passenger car, as in the article-2 twin |
| Heavy vehicle | `hdv` | `vClass="truck"`, `HBEFA4/RT_gt7_5-12t_Euro-IV_EGR`, 9000 kg, length 7.5 m, accel 0.9 m/s², decel 3.0 m/s² (Table A4 and the code of article 1) |

**Car-following model.** Krauss (SUMO default), as in article 2 and the brief (3.2). Chosen on 8 Dec 2026 by
the agreed rule: KraussPS (slope-aware, used in the article-1 code) would be the main model if, with it, the
fixed plan at ×1.0 on the uphill twin served at least about 95 % of demand without deadlocks; otherwise Krauss
is kept and section 6 of the article states that the slope affects emissions only.
- **KraussPS** (check 7.4 repeated with `demand_kps/`, results in `results/kps/`): the fixed plan serves 86.7 %
  at ×1.0 (lowest file 83.9 %) and 79.1 % at ×1.2, without deadlocks; its delay at ×1.0 doubles, 41.0 → 81.4
  veh·h, against the flat twin. A heavy vehicle takes three times longer to start on the ascent (191 s vs 64 s in
  the test of check 7.1). 86.7 % < 95 %, so KraussPS is not used.
- **Krauss:** the fixed plan serves 98.4 % at ×1.0 (lowest file 96.8 %) and 89.2 % at ×1.2, without deadlocks.
  The slope changes emissions only, not motion: on the same file and seed, arrivals and delay are identical on
  the flat and the uphill twin.

**Check 7.2.** After the classes are assigned, the vehicles per (5-min interval, movement) equal the turn counts
in every file (`demand/check_7_2_*.csv`). The interval of a vehicle is the one routeSampler drew it for, given
by its id prefix: a departure rounded to 0.01 s can fall on the interval's end.

**Hashes.** `demand/<set>/SHA256SUMS` and `demand/generation_log.json`. The test set was generated on
8 Dec 2026, after the car-following model was fixed (Krauss, `departSpeed="max"`; check 7.2 passed), and its
files were made read-only. They are not simulated before the final run. SHA-256 of `demand/test/SHA256SUMS`:
`69bb6e60048a70bdabc309df6f0765e818476606ff967c8feca66ac736ff5d5b`; the 20 file hashes:

```
0196999a45d9da13e09bf46feef9113dc062537fabff470427bfd9943492d7b0  x10/test_x10_s8401.rou.xml
c75699d49aec9e94854b6e3bf2ce453a82ec1cdeb624ca337e47e61f490c347f  x10/test_x10_s8402.rou.xml
1962485a9b4ad603e926ebc5d32cfa96fba309f46e6d4179fd06a74a5c6db3f1  x10/test_x10_s8403.rou.xml
893296cf86a466e30839710425676d0412f9ad32a59cc559bbe9a21f4a88060a  x10/test_x10_s8404.rou.xml
98a3b9d3b8620d4a2ac6cc4dda8ae8182d39302fa0d841ac4581313a33cd611b  x10/test_x10_s8405.rou.xml
906b1b3a4ae9d0e7dc62d3094a1a3be0fd20c4c786febe27d78f6fa472428517  x10/test_x10_s8406.rou.xml
1446b66392a2c2339e0daa07abfbcd66287621c605a2b7083d85947debab9c2d  x10/test_x10_s8407.rou.xml
2766d5dd7a33c4aa61727a987f41c037edbbfa334f97986e919cb2a682751523  x10/test_x10_s8408.rou.xml
8dc802d79a6a151599f2e98844247be05cd757b24b250b11e0021d0fd4ecd467  x10/test_x10_s8409.rou.xml
c67da0a73bacd1adaa1f090ff3f1006e861606e826a5a2b0552d7494c7d4c35d  x10/test_x10_s8410.rou.xml
e758df648fb64b5dd1e57f11d76bae454848169ce0c083061533bac3c3082722  x12/test_x12_s8501.rou.xml
f834bfb02ff98680c7ff9f9730c80a625eb0ab3f85c5d42ddc321682738e0f24  x12/test_x12_s8502.rou.xml
df77f8b734c58b263261132898cda8acb5201c5af297c1f543ccb3484b1bb1b8  x12/test_x12_s8503.rou.xml
cd6f2ea840cd0e0257a6be3a428546da591cf1613469f1a961d5e464bc14aedb  x12/test_x12_s8504.rou.xml
3aeb906915429d403f64fa72c7117b5a67e4dd934b84f7eef93d16d727abafd1  x12/test_x12_s8505.rou.xml
641a9f991dfc86697ecad5eee4c268c4308f2bb721b539b209b1c7cddf4df9ee  x12/test_x12_s8506.rou.xml
f1f423846cfde6eb4e98b4d171ee18061aee9b6a1ebbc52416946061a264f3a8  x12/test_x12_s8507.rou.xml
f292bbb01bfdf5c0de73a434f30a0cd2a6126e9ed2ddc2b03937bc0b895d933a  x12/test_x12_s8508.rou.xml
c5391cc495a7f9ce84bf4e1b25295526318289fbebefc3ead76e7092bb8086c7  x12/test_x12_s8509.rou.xml
a8dce85bc9e6285c1c0fe11ba2b7ab1b784a248633fd43a880e273521f973bdc  x12/test_x12_s8510.rou.xml
```

## 4. Controllers

Every trained agent runs the final article-2 design L2: green 12–60 s, field phase order, 3-s yellow, 4-s
all-red only at a change of street, invalid actions masked, a decision every 5 s.

| Configuration | Model | Observation | Reward | Trained |
|---|---|---|---|---|
| MPLight | MPLight (RESCO), final article-2 design (`--mode field --allred_mode street --mplight_phase fixed`) | as in article 2 | MPLight | yes |
| CSRD-U | IDQN (RESCO) | article-2 L2 observation + per inbound lane e_ℓ, n↑start, n↑stop | universal, (8) of article 1 | yes |
| CSRD-T | IDQN (RESCO) | as CSRD-U | topographic, (9) of article 1 | yes |
| Fixed plan | field program, 120 s | – | – | no |
| MaxPressure | tuned threshold η and phase order | – | – | tuning only |
| MaxPressure-RT | as MaxPressure, right turns in the pressure | – | – | tuning only |

CSRD-U and CSRD-T have the same model, observation and hyperparameters (article 2, SI section S4). They differ
in the reward only.

### 4.1 CSRD components

These are computed per agent step over the 12 inbound lanes (|L| = 12). The code is in `csrd.py`; the RESCO
environment (`StepProbe`, called after every simulation second) and check 7.3 (`a3lib.Episode`) use the same
counter. An agent step lasts 5 s; in RESCO a step that changes the street lasts 9 s, because the 4-s all-red is
inserted into it (article-2 design), and E and N are then summed over the 9 s.

- **E.** CO₂ emitted on the inbound lanes during the step, in g: the sum over the seconds of the step of SUMO's
  `lane.getCO2Emission`. Article-1 code sampled the instantaneous rate at the decision instant. The step
  integral is used here because the counts N are also taken over the whole step.
- **W, Q.** RESCO's waiting-time and queue measures at the decision instant (`Signal.observe`, vehicles within
  200 m), as in articles 1 and 2.
- **N↑start, N↑stop.** Starts and stops on the ascent lanes `nN_nC_0..2` during the step, checked every
  simulation second. A stop is a change from v ≥ 0.1 m/s to v < 0.1 m/s; a start is the change back.
  - A start is counted only after a stop on the ascent, so the acceleration of a vehicle just inserted at the
    start of `nN_nC` is never counted. With `departSpeed="max"` (section 3) such starts are rare; the rule is
    kept as a safeguard. With SUMO's default speed 0 and without the rule, starts exceeded stops by about one
    per step (3.26 vs 2.20).
  - In article-1 code these counts were taken only at decision instants and, through a code path, on every
    inbound lane. Here they are taken on the ascent only, as in the brief.
- **Hysteresis variant.** The counts are also logged with hysteresis: a stopped vehicle counts as started only
  above 0.5 m/s.
  - Check 7.3: on the fixed plan, the hysteresis variant gives 10 % fewer starts and 9 % fewer stops.
  - Check 7.4 (uphill twin, validation files): stops per vehicle of the northern approach are, at ×1.0 / ×1.2,
    fixed plan 1.81 / 2.08 (with hysteresis 1.67 / 1.85), MaxPressure 1.28 / 1.41, MaxPressure-RT 1.26 / 1.56;
    within or at the upper edge of the expected 1–2.
  - Since the two variants are close, the reward uses the counts **without hysteresis**; the hysteresis
    variant is logged only.
- **Observation per lane.** e_ℓ, n↑start,ℓ, n↑stop,ℓ, the per-lane versions of the above. The two counts are 0
  on flat lanes. Each is divided by its divisor d_j from 7.3.
  - Implementation (`states.drq_norm1_pt_csrd`): the article-2 L2 observation `drq_norm1_pt` (13 rows: 12
    inbound lanes × 7 features, plus the row with elapsed green and the green-phase one-hot) unchanged, with
    three columns appended: e_ℓ/d_E, n↑start,ℓ/d_start, n↑stop,ℓ/d_stop (0 in the phase row). Input 13 × 10
    instead of 13 × 7; the IDQN network is otherwise that of article 2.

### 4.2 Rewards

Weights are as in article 1. Divisors d_j come from check 7.3 (`results/krauss/csrd_scaling.csv`): fixed plan
on the uphill twin, 20 + 20 training files, SUMO seed 1000 + e, 14 400 steps.

| Component | Mean per step | SD per step | d_j |
|---|---|---|---|
| E, g | 660.4 | 206.9 | 55 |
| W, s | 8127 | 5307 | 680 |
| Q, veh | 72.40 | 26.91 | 6.0 |
| N↑start | 2.343 | 3.471 | 0.20 |
| N↑stop | 2.497 | 3.160 | 0.21 |

Component j is normalized as
X_j / (|L| · d_j), with d_j = mean_per_step(X_j) / |L| on the fixed plan and the training files, rounded to 2
significant digits. The normalized components then have mean 1.

Each reward is divided by the sum of its weights (decided on 8 Dec 2026), so the relative weights of article 1
are kept and both rewards have a mean near −1 on the fixed plan:

- **CSRD-U (8):** r = (−0.5 · Ẽ − 0.1 · W̃) / 0.6
- **CSRD-T (9):** r = (−1.5 · W̃ − 0.5 · Q̃ − 0.7 · Ñ↑start − 0.7 · Ñ↑stop) / 3.4
- **Scale** (`reward_scale.py`, `results/krauss/reward_scale.csv`; fixed plan, training files, 7200 steps per
  load). Mean per step at ×1.0 / ×1.2: CSRD-U −0.84 / −1.16, CSRD-T −0.81 / −1.17; minimum CSRD-U −1.62 / −1.91,
  CSRD-T −3.92 / −4.34. Without the division, CSRD-T was about 5–6 times larger in magnitude than CSRD-U
  (−2.76 / −3.98 against −0.50 / −0.70).
- **Clipping: [−5; 5]** for both rewards, after the division, by the agreed rule (bounds that clip about 5 % of
  steps or fewer). On the fixed plan it clips 0 % of steps of both rewards at both loads; [−3; 3] would clip
  0.2 % / 1.3 % of CSRD-T steps. The share of clipped steps is logged per run.

### 4.3 MaxPressure tuning (`classic.py tune`)

The rule is that of article 2. Grid: h ∈ {0, 2, 4, 6, 8, 12} × order {free, field}, per variant and per load,
on the uphill twin with the 20 training files × SUMO seeds 1042 + k + e (k = 1..5, e = file index). Score:
mean (arrived_1800 − paired fixed plan) / mean demand, in %. Ranking: `e13.rank`, that is, deadlock-free first,
and within 0.1 percentage points the lower mean delay wins. The decision loop and the movement maps are copied
from article 2 (`s2c.py`, `s2c_rt.py`). `classic.py regress` reproduces article-2 episodes with them exactly.
Results: `results/krauss/mp_tuning.csv`, `out/krauss/tune/tuned.json`. Selected configurations (all
deadlock-free):

| Variant | Load | Order | η | Score, % | Mean delay, s |
|---|---|---|---|---|---|
| MaxPressure | ×1.0 | field | 4 | +1.45 | 66.0 |
| MaxPressure | ×1.2 | field | 2 | +7.45 | 159.2 |
| MaxPressure-RT | ×1.0 | field | 0 | +1.52 | 61.9 |
| MaxPressure-RT | ×1.2 | field | 0 | +2.67 | 178.7 |

### 4.4 RESCO environment (`rl.py`, `resco/`)

- **Code.** Upstream RESCO `fc65e91` with article 2's E13 patch (`release_v2/code/kit/resco_integration`,
  `apply_to_resco.py --variant e13`), plus the article-3 changes marked `# A3`: agents `IDQN_CSRD_U` and
  `IDQN_CSRD_T` (article-2 IDQN hyperparameters), the observation of 4.1, rewards `csrd_u` and `csrd_t` (4.2;
  logged per step with the unclipped value), the per-second probe (`--a3`, one `a3_<episode>.json` per
  episode), and the maps `prybuzka_a3tr10/12`, `a3va10/12`, `a3te10/12`. MPLight is the unchanged article-2
  agent; it runs with the probe too, so its episodes have the same measures.
- **Maps.** `rl.py setup` copies the uphill twin and the route files into the map folders under the article-2
  names (`gen_1.rou.xml`, `gen_1_r02_s<seed>.rou.xml`, …, in the order of the demand files) and checks every
  file against `demand/<set>/SHA256SUMS`; sources and hashes in `rl_maps.json`.
- **Environment.** Python 3.13 with the pinned article-2 kit packages (eclipse-sumo and libsumo 1.26.0, torch
  2.14.1 CPU, pfrl 0.4.0, gym 0.22.0), `.venv/`.
- **Smoke test** (`rl.py smoke`, 8 Dec 2026): each configuration trained 2 episodes on the ×1.0 training map and
  evaluated 1 validation episode; passed. The CSRD network input is 13 × 10 (first layer 6912 = 12 · 9 · 64
  inputs), the rewards have mean −0.88 (CSRD-U) and −0.68 (CSRD-T) per step under early exploration, no step
  clipped.

## 5. Training

- **Runs.** 3 configurations × 2 loads × 5 runs = 30 runs of 100 episodes. Episode length is 1500 s at ×1.0 and
  1800 s at ×1.2.
- **Files and seeds.** Training files are used in turn. Run k: `--tr k --seed 42+k`, so the SUMO seed is
  42 + k + episode.
- **Design flags** (article-2 L2): `--mode field --min_green 12 --max_green 60 --allred_mode street
  --mplight_phase fixed --allred 4 --undeparted`, plus `--a3`. Command: `rl.py train`.
- **After training.** The policy is frozen: greedy choice among the admissible actions. No checkpoint selection.

## 6. Evaluation

- **Order.** Validation set: every policy and baseline, one 1800-s episode per file; deadlocks are checked and
  the results recorded before the test. Then the locked test set, once.
- **Seeds.** SUMO seed 1000 + e (e = file index 1..10; trained policies: `--tr 958`, since RESCO's seed is
  42 + trial + episode). These are the same for every controller and run, so all
  comparisons are paired, and they are disjoint from the training seeds (43–147) and the tuning seeds
  (1044–1067).
- **No selection.** All three trained configurations go to the test. The validation set only checks for
  deadlocks.

## 7. Measures per episode (brief, section 8)

- **From article 2 (e13.episode_metrics, unchanged):** `demand_veh`, `arrived_1800`, `total_delay_vehh` (delay
  before entry plus time loss; never-inserted vehicles get T_e − τ_i), `deadlock` (no arrival for 300 s while
  vehicles are in the network).
- **CO₂:** `co2_total_kg`, `co2_cars_kg`, `co2_hdv_kg` from the tripinfo emissions device, unfinished vehicles
  included; `co2_per_veh_g` = co2_total_kg · 1000 / demand_veh.
- **New per-second measures:**
  - `uphill_starts` and `uphill_stops`, as in 4.1, with `_h` columns for the hysteresis variant;
  - `mean_queue_veh`: halting vehicles (v < 0.1 m/s) on the 12 inbound lanes, averaged over the seconds;
  - `phase_changes`: changes of the green phase.

## 8. Checks before the main run

| Check | Script | Status |
|---|---|---|
| 7.1 Emissions react to the slope | `../data/outbox_HNU/checks/slope_emissions.py` | passed: heavy vehicle +58 %, car +40 % on 3.8° (HBEFA4, SUMO 1.26.0) |
| 7.2 Counts preserved | `demand/make_demand.py` | passed for train, validation and test |
| 7.3 CSRD divisors | `classic.py scaling` → `results/krauss/csrd_scaling.csv` | done (section 4.2) |
| 7.4 Slope sensitivity without training | `classic.py check74` → `results/krauss/sanity_slope.csv` | done: S_β(CO₂) fixed plan +4.1 % (×1.0) / +3.6 % (×1.2), MaxPressure +3.2 / +3.3 %, MaxPressure-RT +3.1 / +3.6 %; served share identical on both twins (Krauss); fixed plan serves 98.4 % (×1.0) and 89.2 % (×1.2), no deadlocks |
| 7.4 with KraussPS (car-following rule) | `classic.py check74 --tag kps` → `results/kps/` | done: fixed plan on the uphill twin serves 86.7 % at ×1.0 (< 95 %), so Krauss is kept (section 3) |
| Twin | `twin/build_twin.py` | passed (section 2) |
| Copied article-2 code | `classic.py regress` | passed: fixed plan and MaxPressure episodes identical to `release_v2/results`, movement maps identical |

## 9. Outputs (brief, section 9)

`episodes_test.csv`, `episodes_val.csv`, `training_curves.csv`, `sanity_slope.csv`, `csrd_scaling.csv`,
`mp_tuning.csv`, this protocol with its hash, `DEVIATIONS.md`, `README.md`. Models and demand files go to an
archive, as in article 2.

## 10. Agreed decisions (3 Dec 2026)

1. 20 % heavy vehicles as a scenario; the measured 5–6 % is stated in the text.
2. Divisors are estimated on the training files.
3. The same clipping [−5; 5] for both rewards, after normalization, with the share of clipped steps logged.
4. Starts and stops are counted every second, with the hysteresis variant logged.
5. The flat twin uses the same flow composition, route files, seeds and MaxPressure settings; the two twins
   differ in node elevation only.
6. No configuration selection; the validation set only checks for deadlocks.

Changes proposed in the reply to these decisions and applied on 8 Dec 2026, before freezing:

7. Car-following model by the rule of section 3 (KraussPS if the fixed plan at ×1.0 serves ≥ ~95 %): Krauss.
8. Each reward divided by the sum of its weights; clipping bounds then set by the rule of decision 3: [−5; 5].
9. `departSpeed="max"` for every vehicle, identically on both twins.

## 11. Freezing

All items were closed before freezing: test set generated and hashed (section 3), RESCO environment and its smoke
test (section 4.4). The protocol hash is in `protocol.sha256`; `rl.py eval --set test` checks it.
