# Context-Oriented Rewards for Traffic Signal Control on an Uphill Digital Twin (CSRD-Uphill-Twin)

![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)
![SUMO 1.26.0](https://img.shields.io/badge/SUMO-1.26.0-green)
![Framework: RESCO](https://img.shields.io/badge/Framework-RESCO-orange)
![Status: Research](https://img.shields.io/badge/Status-Active%20Research-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)

*Universal and topographic CSRD rewards for IDQN agents, tested on a video-calibrated SUMO digital twin with a 3.8° ascent and 20 % heavy vehicles.*

------------------------------------------------------------------------

**CSRD-Uphill-Twin** takes the GEH-validated digital twin of a real signalized intersection from
[video-to-sumo-rl](https://github.com/alexryzhanskiy/video-to-sumo-rl). It raises one approach into a 3.8° ascent
and sets the share of heavy vehicles to 20 %. On this twin it trains IDQN agents (in the RESCO framework) with two
context-oriented rewards, **CSRD-U** (universal: CO₂ and waiting) and **CSRD-T** (topographic: waiting, queue,
uphill starts and stops). The agents are compared with MPLight, the field fixed plan and two tuned MaxPressure
controllers.

> **Key Insight:** On the uphill twin, the topographic reward **does not lower CO₂ per vehicle** against the
> universal one. Both CSRD agents also **serve fewer vehicles than the fixed plan**.\
> The analytical **MaxPressure and MPLight** serve the full design load with **16–20 % less CO₂ per arrived
> vehicle** than the fixed plan. Under overload, CSRD-T serves more vehicles than CSRD-U, with fewer uphill stops.

The repository contains no video and no video frames. The demand comes from the turn counts published with
video-to-sumo-rl.

------------------------------------------------------------------------

## Table of Contents

-   [Methodology](#methodology)
-   [Reward Formulation](#reward-formulation)
-   [Repository Structure](#repository-structure)
-   [Installation](#installation)
-   [Usage](#usage)
-   [Experimental Results](#experimental-results)
-   [Statistical Evaluation](#statistical-evaluation)
-   [Conclusion](#conclusion)
-   [Citation](#citation)
-   [License](#license)

------------------------------------------------------------------------

# Methodology

As in video-to-sumo-rl, adaptive signal control is a Markov Decision Process:

$$
\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R)
$$

Where:

-   $\mathcal{S}$ --- the per-lane normalized state of video-to-sumo-rl, design L2 (12 inbound lanes × 7
    features, plus the elapsed green and the current phase). Three per-lane columns are added: CO₂ and uphill
    starts and stops during the last step.
-   $\mathcal{A}$ --- one of four green phases in the field order, with green limited to 12–60 s, 3-s yellow and
    4-s all-red at a change of street. A decision is made every 5 s.
-   $P$ --- SUMO 1.26.0 dynamics through libsumo. Emissions use HBEFA4; car-following is Krauss.
-   $R$ --- the universal or the topographic CSRD reward.

The experiment has five stages:

1.  **Uphill twin** --- the video-to-sumo-rl net with the northern node lowered by 7.07 m. Its three inbound lanes
    climb 3.8° to the stop line, and nothing else changes: same lanes, connections, lane lengths and signal
    program.
2.  **Demand** --- 40 training, 20 validation and 20 test route files at the design load (×1.0) and at ×1.2. They
    are drawn from the video turn counts with `routeSampler`, and 20 % of each movement are heavy vehicles. Every
    file matches the turn counts per 5-min interval and movement.
3.  **Classical baselines** --- the field fixed plan, plus MaxPressure and MaxPressure-RT tuned on the training
    files.
4.  **RL training** --- MPLight, CSRD-U and CSRD-T: 5 runs × 100 episodes per configuration and load.
5.  **Evaluation** --- the frozen greedy policies on the validation set and then, once, on the locked test set.
    SUMO seeds are the same for every controller, so comparisons are paired by file.

------------------------------------------------------------------------

# Reward Formulation

Five components are measured over an agent step on the 12 inbound lanes $L$:

| Component | Meaning | Divisor $d_j$ |
|:---------:|:--------|:-------------:|
| $E$ | CO₂ emitted on the inbound lanes during the step, g | 55 |
| $W$ | waiting time at the decision instant, s | 680 |
| $Q$ | queue at the decision instant, veh | 6.0 |
| $N_{start}$ | uphill starts during the step | 0.20 |
| $N_{stop}$ | uphill stops during the step | 0.21 |

Each component is normalized as $\tilde X_j = X_j / (|L| \, d_j)$. The divisors come from the fixed plan on the
training files, so every normalized component has mean 1 there. A stop is a change of speed below 0.1 m/s on an
ascent lane, and a start is the change back.

## Universal Reward (CSRD-U)

$$
r_U = -\frac{0.5\,\tilde E + 0.1\,\tilde W}{0.6}
$$

## Topographic Reward (CSRD-T)

$$
r_T = -\frac{1.5\,\tilde W + 0.5\,\tilde Q + 0.7\,\tilde N_{start} + 0.7\,\tilde N_{stop}}{3.4}
$$

### Reference Implementation (`csrd.py`)

``` python
DIVISORS = {"E": 55.0, "W": 680.0, "Q": 6.0, "N_start": 0.20, "N_stop": 0.21}
WEIGHTS = {"csrd_u": {"E": 0.5, "W": 0.1}, "csrd_t": {"W": 1.5, "Q": 0.5, "N_start": 0.7, "N_stop": 0.7}}

n = {j: c[j] / (12 * d) for j, d in DIVISORS.items()}
raw = -sum(wj * n[j] for j, wj in WEIGHTS[name].items()) / sum(WEIGHTS[name].values())
rvalue = min(5.0, max(-5.0, raw))
```

## Design Principles

-   The weights are those of the original CSRD formulation. Dividing by their sum keeps both rewards near −1 on
    the fixed plan.
-   The clipping to [−5; 5] does not clip any step of the fixed plan.
-   Uphill starts and stops are counted every simulation second. A vehicle inserted at rest does not count as a
    start.
-   The observation carries the same per-lane CO₂, starts and stops, so the agent can see what it is rewarded
    for.

------------------------------------------------------------------------

# Repository Structure

``` plaintext
.
├── twin/                   # build_twin.py, flat and uphill nets, twin_checks.json
├── demand/                 # make_demand.py, train / validation / test route files (+ SHA256SUMS), check 7.2
├── checks/                 # HBEFA4 emissions on the slope, car-following on the ascent, measured share of heavy vehicles
├── csrd.py                 # CSRD components, uphill start/stop counter, rewards, per-second probe
├── a3lib.py                # shared code: video-to-sumo-rl metrics and MaxPressure, CO₂ by vehicle class
├── classic.py              # fixed plan, MaxPressure, MaxPressure-RT: regress, tune, scaling, check74, eval
├── reward_scale.py         # reward scale and clipping on the fixed plan
├── rl.py                   # MPLight, CSRD-U, CSRD-T: setup, smoke, train, eval, collect
├── diag_wait.py            # IDQN-wait on the same twin (exploratory)
├── diag_summary.py         # its validation summary
├── analysis.py             # hypothesis tests and comparisons
├── curves.py               # training curves in blocks of 20 episodes
├── pack_archive.py         # archive of checkpoints and demand files
├── pack_github.py          # builds this repository folder
├── resco_integration/
│   └── resco_a3.patch      # all changes to RESCO fc65e91 (the video-to-sumo-rl E13 patch + this work, marked # A3)
├── models/MODELS.csv       # the 40 trained checkpoints: seeds, flags, SHA-256
├── results/                # krauss/, kps/, rl/, diag/, analysis_validation/, analysis_test/, analysis_curves.csv
├── rl_maps.json            # RESCO map files and their hashes
├── protocol.md, protocol.sha256, DEVIATIONS.md
└── requirements.txt
```

------------------------------------------------------------------------

# Installation

## Requirements

-   SUMO 1.26.0 with libsumo (`SUMO_HOME` set)
-   Python 3.12 for the classical runs and `analysis.py` (pandas, SciPy)
-   Python 3.13 for the trained controllers: `requirements.txt` (eclipse-sumo / libsumo 1.26.0, torch 2.14.1 CPU,
    pfrl 0.4.0, gym 0.22.0)
-   [video-to-sumo-rl](https://github.com/alexryzhanskiy/video-to-sumo-rl) as a sibling clone. The scripts read
    `../video-to-sumo-rl/release_v2`; set `A3_RELEASE` if it is elsewhere.

``` bash
git clone https://github.com/alexryzhanskiy/video-to-sumo-rl ../video-to-sumo-rl
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run every script from the repository root.

## RL framework

RESCO is not bundled here (it is distributed under CC BY-NC-SA 4.0). Clone it and apply the patch:

``` bash
git clone -c core.longpaths=true https://github.com/Pi-Star-Lab/RESCO.git resco
git -C resco checkout fc65e91
git -C resco apply ../resco_integration/resco_a3.patch
```

The patch contains the E13 design of video-to-sumo-rl and this work's additions: agents `IDQN_CSRD_U` and
`IDQN_CSRD_T`, the observation `drq_norm1_pt_csrd`, rewards `csrd_u` and `csrd_t`, the per-second probe (`--a3`)
and the uphill maps.

The 40 trained checkpoints are not stored in the repository. `models/MODELS.csv` lists their seeds, flags and
SHA-256. They are PyTorch pickles: load them only with code you trust.

------------------------------------------------------------------------

# Usage

## Stage 1 --- Twin, Demand, Checks

``` bash
python twin/build_twin.py                              # flat and uphill nets + checks
python demand/make_demand.py --sets train,validation   # 20 % heavy vehicles, check 7.2
python classic.py regress                              # copied code reproduces video-to-sumo-rl
python classic.py tune --tag krauss                    # MaxPressure / MaxPressure-RT tuning
python classic.py scaling --tag krauss                 # divisors d_j (check 7.3)
python classic.py check74 --tag krauss                 # fixed plan on the uphill twin (check 7.4)
python reward_scale.py --tag krauss                    # reward scale and clipping
python demand/make_demand.py --sets test
```

## Stage 2 --- RL Training

``` bash
.venv\Scripts\python.exe rl.py setup       # RESCO maps, every file checked against SHA256SUMS
.venv\Scripts\python.exe rl.py smoke
.venv\Scripts\python.exe rl.py train       # 30 runs × 100 episodes, about 1 h on 10 processes
.venv\Scripts\python.exe diag_wait.py train
```

Run k uses `--tr k --seed 42+k` with the design L2 flags of video-to-sumo-rl:
`--mode field --min_green 12 --max_green 60 --allred_mode street --mplight_phase fixed --allred 4 --undeparted --a3`.

## Stage 3 --- Evaluation

``` bash
.venv\Scripts\python.exe rl.py eval --set validation
.venv\Scripts\python.exe diag_wait.py eval --set validation
python classic.py eval --set validation --tag krauss
.venv\Scripts\python.exe rl.py eval --set test --confirm-test
.venv\Scripts\python.exe diag_wait.py eval --set test
python classic.py eval --set test --tag krauss --locked-ok
.venv\Scripts\python.exe rl.py collect
.venv\Scripts\python.exe diag_wait.py collect
```

## Stage 4 --- Statistics

``` bash
python diag_summary.py
py -3.12 analysis.py --set validation
py -3.12 analysis.py --set test       # hypotheses, summaries, per-run values, comparisons
py -3.12 curves.py                    # training curves
```

------------------------------------------------------------------------

# Experimental Results

Locked test set: 10 files per load, 1800-s episodes, SUMO seed 1000 + file index. Trained agents are given as
**mean ± σ over 5 training runs**. Classical controllers are deterministic, so they have one value: the mean
over the same 10 files.

## Design Load (×1.0)

| Controller         | served, % | CO₂ per demand veh, g | CO₂ per arrived veh, g | CO₂ per veh·km, g | delay, s/veh | uphill stops |
|:------------------:|:---------:|:---------:|:---------:|:--------:|:----------:|:--------:|
| Fixed plan         | 98.8      | 203.0     | 205.4     | 887      | 107.0      | 719      |
| MaxPressure        | 100.0     | 165.2     | 165.3     | 718      | 63.2       | 530      |
| MaxPressure-RT     | 100.0     | **165.2** | **165.2** | **718**  | **62.3**   | 527      |
| MPLight            | 99.9±0.1  | 171.6±7.6 | 171.7±7.9 | 746±34   | 70.9±11.0  | 525±24   |
| IDQN-wait (expl.)  | 98.0±2.5  | 186.3±8.4 | 190.6±13.8 | 825±57  | 122.6±48.7 | **480±99** |
| CSRD-U             | 94.6±3.7  | 194.6±19.7 | 206.2±22.1 | 890±93 | 167.4±55.2 | 527±89   |
| CSRD-T             | 88.7±13.1 | 195.4±17.0 | 222.7±18.9 | 959±79 | 221.1±114.1 | 513±163 |

## Overload (×1.2)

| Controller         | served, % | CO₂ per demand veh, g | CO₂ per arrived veh, g | CO₂ per veh·km, g | delay, s/veh | uphill stops |
|:------------------:|:---------:|:---------:|:---------:|:--------:|:----------:|:--------:|
| Fixed plan         | 89.4      | 220.2     | 246.3     | 1053     | 210.3      | 1035     |
| MaxPressure        | **97.2**  | 199.8     | 205.6     | 888      | **160.2**  | 756      |
| MaxPressure-RT     | 90.4      | 213.0     | 236.2     | 1010     | 197.2      | 830      |
| MPLight            | 93.4±8.0  | 186.0±3.5 | **200.4±15.4** | **864±63** | 185.5±76.5 | 580±134 |
| IDQN-wait (expl.)  | 75.8±14.9 | 194.2±14.5 | 262.7±40.0 | 1119±164 | 361.4±137.0 | 671±298 |
| CSRD-U             | 76.1±2.6  | **184.2±10.5** | 242.3±6.5 | 1036±25 | 365.5±19.7 | 496±99 |
| CSRD-T             | 83.5±5.3  | 186.0±7.8 | 223.4±13.1 | 957±55 | 283.0±60.9 | **470±110** |

CO₂ per vehicle of demand drops when fewer vehicles enter the network. Look at it together with the served share
and CO₂ per arrived vehicle. IDQN-wait (the waiting-time agent of video-to-sumo-rl, trained on the same twin) is
exploratory: it differs from CSRD-U and CSRD-T only in the reward.

------------------------------------------------------------------------

# Statistical Evaluation

The unit of analysis is a training run: each measure is averaged over the 10 test files of a load.

-   **H1.** CSRD-T has lower CO₂ per vehicle of demand than CSRD-U. Two-sided Welch t-test on the 5 + 5 run means.
-   **H2.** CSRD-T serves no fewer vehicles than the fixed plan, with a margin of 1 % of demand. One-sided t-test of
    the paired per-run difference, and no deadlock is allowed.

Welch statistic:

$$
t = \frac{\bar x_T - \bar x_U}{\sqrt{s_T^2/n_T + s_U^2/n_U}}
$$

Both hypotheses use a Holm correction over the two loads, at α = 0.05 for H1 and 0.025 for H2.

| Hypothesis | ×1.0 | ×1.2 | Result |
|:----------:|:----:|:----:|:------:|
| H1: CO₂ per demand veh, CSRD-T vs CSRD-U | 195.4 vs 194.6 g, p = 0.95 | 186.0 vs 184.2 g, p = 0.76 | not supported |
| H2: served, CSRD-T − fixed plan | −10.1 % of demand, p = 0.90 | −5.9 %, p = 0.95 | not supported; no deadlocks |

Implementation (`analysis.py`):

``` python
t, p = stats.ttest_ind(csrd_t, csrd_u, equal_var=False)               # H1
t, p = stats.ttest_1samp(diff_pct, -1.0, alternative="greater")      # H2
```

The per-run values, 95 % intervals and the paired comparisons with every controller are in
`results/analysis_test/`. On the training curves, both CSRD agents peak at episodes 41–80 and decline over the
last 20 episodes (`results/analysis_curves.csv`).

------------------------------------------------------------------------

# Conclusion

1.  The ascent changes emissions: on 3.8°, CO₂ is +58 % for a heavy vehicle and +40 % for a car. With Krauss
    car-following, it does not change motion.
2.  The topographic reward does not lower CO₂ per vehicle against the universal one, at either load (H1 not
    supported).
3.  Both CSRD agents serve fewer vehicles than the field fixed plan: CSRD-T by 10.1 % of demand at ×1.0 and by
    5.9 % at ×1.2 (H2 not supported), without deadlocks.
4.  Under overload, CSRD-T serves more vehicles than CSRD-U (83.5 % vs 76.1 %). It also has less CO₂ per arrived
    vehicle (223 vs 242 g) and the fewest uphill stops of all controllers.
5.  The analytical MaxPressure and MPLight remain the strongest controllers on the uphill twin. At ×1.0 they
    serve 99.9–100 % of demand with 16–20 % less CO₂ per arrived vehicle than the fixed plan.

------------------------------------------------------------------------

# Citation

``` bibtex
@misc{csrduphilltwin2026,
  title        = {Context-Oriented Rewards for Reinforcement-Learning Traffic Signal Control on an Uphill Digital Twin},
  author       = {<AUTHORS — fill in before publishing>},
  year         = {2026},
  note         = {Submitted for publication}
}
```

------------------------------------------------------------------------

# License

The code (every `*.py` file and the patch) is released under the **MIT License** (see `LICENSE`). Data, results
and documentation are under **CC BY 4.0** (see `LICENSE-DATA`).

[RESCO](https://github.com/Pi-Star-Lab/RESCO), the RL framework used for the experiments, is **not part of this
repository**: it is distributed by its own authors under **CC BY-NC-SA 4.0** and has to be obtained from them.
`resco_integration/` contains only a patch, so nothing here inherits those terms. video-to-sumo-rl keeps its own
licence.
