# CSRD rewards on an uphill digital twin: code and results

Code, protocol and results of the experiment of section 5 of the article on the context-oriented (CSRD) rewards
for adaptive traffic signals: the digital twin of the Svobody – Prybuzka intersection (Ukraine) with a
3.8° ascent on the northern approach and 20 % heavy vehicles, three trained configurations (MPLight, CSRD-U,
CSRD-T), the fixed plan, MaxPressure and MaxPressure-RT. The twin, the demand model and the RESCO design L2
come from the companion package of article 2, [video-to-sumo-rl](https://github.com/alexryzhanskiy/video-to-sumo-rl)
(folder `release_v2`).

The repository holds no video and no video frames: the demand comes from the turn counts published in article 2.

## Pre-registration

`protocol.md` was frozen on 8 Dec 2026, before the first training run; its SHA-256 is in `protocol.sha256`
(`sha256sum -c protocol.sha256`). Every later change is in `DEVIATIONS.md`, with its date and whether it was made
before or after the test run. The locked test set was run once, on 10 Dec 2026. Paths `../data/outbox_HNU/checks/…`
in the frozen protocol are the folder `checks/` here.

## Results (test set, 5 training runs per configuration, 10 test files per load)

| Hypothesis | x1.0 | x1.2 | Result |
|---|---|---|---|
| H1: CSRD-T has lower CO₂ per vehicle of demand than CSRD-U | 195.4 vs 194.6 g, p = 0.95 | 186.0 vs 184.2 g, p = 0.76 | not supported |
| H2: CSRD-T serves no fewer vehicles than the fixed plan (margin 1 % of demand) | −10.1 % of demand, p = 0.90 | −5.9 %, p = 0.95 | not supported; no deadlock |

| Controller | Served, x1.0 | Served, x1.2 | CO₂ per arrived vehicle, g, x1.0 | x1.2 | Delay, s/veh, x1.0 | x1.2 |
|---|---|---|---|---|---|---|
| Fixed plan | 98.8 % | 89.4 % | 205.4 | 246.3 | 107.0 | 210.3 |
| MaxPressure | 100.0 % | 97.2 % | 165.3 | 205.6 | 63.2 | 160.2 |
| MaxPressure-RT | 100.0 % | 90.4 % | 165.2 | 236.2 | 62.3 | 197.2 |
| MPLight | 99.9 % | 93.3 % | 171.7 | 200.4 | 70.9 | 185.5 |
| IDQN-wait (exploratory) | 98.0 % | 75.8 % | 190.7 | 262.7 | 122.6 | 361.4 |
| CSRD-U | 94.6 % | 76.1 % | 206.2 | 242.3 | 167.4 | 365.5 |
| CSRD-T | 88.7 % | 83.5 % | 222.7 | 223.4 | 221.1 | 283.0 |

All measures, intervals and comparisons are in `results/analysis_test/`. CO₂ per vehicle of demand (the protocol
measure of H1) is lower when fewer vehicles are inserted; CO₂ per arrived vehicle and per vehicle-km are
exploratory measures added before the test (`DEVIATIONS.md`).

## Contents

| Path | What |
|---|---|
| `protocol.md`, `protocol.sha256` | the frozen protocol and its hash |
| `DEVIATIONS.md` | every change after the freezing |
| `twin/` | `build_twin.py` and the flat and uphill nets with their checks (`twin_checks.json`) |
| `demand/` | `make_demand.py`, the train / validation / test route files with 20 % heavy vehicles and their `SHA256SUMS`, the generation log, check 7.2 |
| `checks/` | check 7.1 (HBEFA4 emissions on the slope), the test of SUMO's car-following models on the ascent, the measured share of heavy vehicles (input: the detections of article 2, not included) |
| `csrd.py` | CSRD measures shared by the classical runs and RESCO: uphill starts and stops, divisors, rewards (8) and (9) divided by the weight sum and clipped to [−5; 5], the per-second probe |
| `a3lib.py` | shared code: article-2 metrics and MaxPressure (imported or copied unchanged), CSRD components of the classical runs |
| `classic.py` | fixed plan, MaxPressure, MaxPressure-RT: `regress`, `tune`, `scaling` (7.3), `check74`, `eval` |
| `reward_scale.py` | reward scale and clipping on the fixed plan |
| `rl.py` | trained configurations (MPLight, CSRD-U, CSRD-T): `setup`, `smoke`, `train`, `eval`, `collect` |
| `diag_wait.py`, `diag_summary.py` | exploratory IDQN-wait on the same twin and its validation summary |
| `analysis.py` | the hypothesis tests of protocol section 1 and the exploratory comparisons |
| `curves.py` | training curves in blocks of 20 episodes |
| `pack_archive.py`, `pack_github.py` | the archive of models and demand files; this repository folder |
| `resco_integration/resco_a3.patch` | changes to RESCO (upstream commit fc65e91): the article-2 E13 patch and the article-3 changes marked `# A3` |
| `models/MODELS.csv` | the 40 trained checkpoints (30 protocol runs, 10 IDQN-wait) with seeds, flags and SHA-256; the checkpoints are in `models.zip` (see below) |
| `results/` | `krauss/` main classical runs (tuning, 7.3, 7.4, validation, test); `kps/` the KraussPS check; `rl/` trained configurations (training curves, validation and test episodes); `diag/` IDQN-wait; `analysis_validation/`, `analysis_test/` hypotheses, summaries, per-run values and comparisons; `analysis_curves.csv` |
| `requirements.txt` | pinned Python packages (those of the article-2 kit) |

## Requirements and setup

SUMO 1.26.0 with libsumo. The classical runs use the system SUMO (`SUMO_HOME` set, Python 3.12 with libsumo
1.26.0); the trained controllers run in a Python 3.13 environment with `requirements.txt` (eclipse-sumo/libsumo
1.26.0, torch 2.14.1, pfrl 0.4.0, gym 0.22.0); `analysis.py` needs scipy. The article-2 package is expected as a
sibling clone, `../video-to-sumo-rl/release_v2` (or set `A3_RELEASE`).

```
git clone https://github.com/alexryzhanskiy/video-to-sumo-rl ../video-to-sumo-rl
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
git clone -c core.longpaths=true https://github.com/Pi-Star-Lab/RESCO.git resco
git -C resco checkout fc65e91
git -C resco apply ../resco_integration/resco_a3.patch
```

RESCO is not redistributed here (its own licence); the patch is applied to a clone of it.

## Run order

```
python twin/build_twin.py
python demand/make_demand.py --sets train,validation
python classic.py regress
python classic.py tune --tag krauss
python classic.py scaling --tag krauss
python classic.py check74 --tag krauss
python reward_scale.py --tag krauss
python demand/make_demand.py --sets test
.venv\Scripts\python.exe rl.py setup
.venv\Scripts\python.exe rl.py smoke
.venv\Scripts\python.exe rl.py train
.venv\Scripts\python.exe rl.py eval --set validation
python classic.py eval --set validation --tag krauss
.venv\Scripts\python.exe diag_wait.py train
.venv\Scripts\python.exe diag_wait.py eval --set validation
.venv\Scripts\python.exe rl.py collect; .venv\Scripts\python.exe diag_wait.py collect; python diag_summary.py
py -3.12 analysis.py --set validation
.venv\Scripts\python.exe rl.py eval --set test --confirm-test
.venv\Scripts\python.exe diag_wait.py eval --set test
python classic.py eval --set test --tag krauss --locked-ok
.venv\Scripts\python.exe rl.py collect; .venv\Scripts\python.exe diag_wait.py collect
py -3.12 analysis.py --set test
py -3.12 curves.py
```

Training: 30 runs of 100 episodes, about 1 h on 10 processes; all evaluations together, a few minutes.

## Notes

- The route and net files keep, in their header comments, the paths of the machine that built them; they are
  left as they are because their SHA-256 are recorded in the protocol, `rl_maps.json` and `SHA256SUMS`.
- The only change to a copied file: the default path of `release_v2` in `a3lib.py`, `twin/build_twin.py` and
  `demand/make_demand.py` points to the sibling clone; everything else is identical to the files that were run.
- The checkpoints are PyTorch pickles written by `torch.save`; load them only with code you trust.

## Licence

Code (every `*.py` file and the patch): MIT, `LICENSE`. Data, results and documentation: CC BY 4.0,
`LICENSE-DATA`. RESCO keeps its own licence; the article-2 package keeps its own.
