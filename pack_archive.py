"""Article 3: archive of the trained models and the demand files (protocol section 9), as in article 2.

  python pack_archive.py <out_dir>

Writes to <out_dir>:
  models.zip   models/<config>/<load>/run<k>/<file>: the final checkpoint of each of the 30 protocol training runs
               (MPLight, CSRD-U, CSRD-T x x1.0, x1.2 x 5 runs) and of the 10 exploratory IDQN-wait runs
               (DEVIATIONS.md), plus models/MODELS.csv and models/README.md
  demand.zip   demand/train|validation|test/x10|x12/*.rou.xml with their SHA256SUMS, the generator and its logs
               and checks; twin/ with the flat and uphill nets, their checks and the build script
  MODELS.csv   the model index, also outside the zip
  MANIFEST.sha256  SHA-256 of every file in both zips (paths as inside the zips)

Every checkpoint is checked against the SHA-256 that rl.py recorded after training (done.json), every demand file
against demand/<set>/SHA256SUMS. Nothing in this folder is changed.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = [("runs", "MPLight", "MPLight", 0), ("runs", "CSRD-U", "IDQN_CSRD_U", 0), ("runs", "CSRD-T", "IDQN_CSRD_T", 0),
        ("runs_diag", "IDQN-wait", "IDQN", 1)]
LOADS = {"x10": "x1.0", "x12": "x1.2"}
DEMAND_EXTRA = ["make_demand.py", "generation_log.json", "check_7_2_train_validation.csv", "check_7_2_test.csv",
                "hdv_share_train_validation.csv", "hdv_share_test.csv"]
TWIN = ["build_twin.py", "flat.net.xml", "uphill.net.xml", "twin_checks.json"]

README = """# Trained models, article 3 (section 5)

The final checkpoint of every training run on the uphill twin with 20 % heavy vehicles (protocol.md, sections
4-5): {n_main} protocol runs (MPLight, CSRD-U, CSRD-T; training loads x1.0 and x1.2; runs k = 1..5) and {n_diag}
exploratory runs of article 2's IDQN-wait (`exploratory` = 1; DEVIATIONS.md, 8 and 10 Dec 2026). `MODELS.csv`
lists each one with its configuration, RESCO agent, load, training map, run, seeds, episodes, flags, file, size
and SHA-256.

Paths are `models/<config>/<load>/run<k>/`. File names: `agent_nC.pt` for the IDQN agents (one agent at node
`nC`), `agent.pt` for MPLight. Training run k used `--tr k --seed 42+k` and SUMO seeds 42 + k + episode, 100
episodes on the 20 training files of its load, with the design L2 of article 2 and the per-second CSRD probe:
`{flags}`.

**Loading.** The checkpoints belong to the RESCO copy of the article-3 folder (upstream fc65e91 + the article-2
E13 patch + the changes marked `# A3`), with the agent of their row. Frozen (greedy) evaluation:
`rl.py eval` (protocol configurations) and `diag_wait.py eval` (IDQN-wait), which pass `--ckpt <file>` and
`--tr 958` (SUMO seed 1000 + file index). The files are PyTorch pickles written by `torch.save`; load them only
with code you trust.

**Source and checks.** Copied from `runs/train/` and `runs_diag/train/` of the article-3 folder; the SHA-256 of
each file equals the one `rl.py` recorded right after training (`done.json`, column `sha256`).
"""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest, rows = [], []
    with zipfile.ZipFile(out / "models.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for runs, cfg, agent, expl in JOBS:
            for ld, load in LOADS.items():
                for k in range(1, 6):
                    info = json.loads((HERE / runs / "train" / f"{cfg}_{ld}_k{k}" / "done.json").read_text(encoding="utf-8"))
                    src = HERE / info["checkpoint"]
                    data = src.read_bytes()
                    if sha(data) != info["checkpoint_sha256"] or info["status"] != "done":
                        sys.exit(f"{src}: SHA-256 differs from done.json")
                    name = "agent.pt" if cfg == "MPLight" else "agent_nC.pt"
                    arc = f"models/{cfg}/{load}/run{k}/{name}"
                    z.writestr(arc, data)
                    manifest.append((info["checkpoint_sha256"], arc))
                    rows.append({"config": cfg, "agent": agent, "exploratory": expl, "load": load, "train_map": info["map"],
                                 "run": k, "seed": info["seed"], "sumo_seeds": info["sumo_seeds"],
                                 "episodes": info["episodes"], "flags": " ".join(info["flags"]), "file": arc,
                                 "bytes": len(data), "sha256": info["checkpoint_sha256"],
                                 "source_run_folder": info["run_folder"].replace("\\", "/")})
        buf = io.StringIO()
        w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        index = buf.getvalue().encode("utf-8")
        readme = README.format(n_main=sum(1 for r in rows if not r["exploratory"]),
                               n_diag=sum(1 for r in rows if r["exploratory"]), flags=rows[0]["flags"]).encode("utf-8")
        for arc, data in (("models/MODELS.csv", index), ("models/README.md", readme)):
            z.writestr(arc, data)
            manifest.append((sha(data), arc))
    (out / "MODELS.csv").write_bytes(index)
    print(f"models.zip: {len(rows)} checkpoints")

    n = 0
    with zipfile.ZipFile(out / "demand.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for s in ("train", "validation", "test"):
            sums = HERE / "demand" / s / "SHA256SUMS"
            for ln in sums.read_text().splitlines():
                want, rel = ln.split()
                data = (HERE / "demand" / s / rel).read_bytes()
                if sha(data) != want:
                    sys.exit(f"demand/{s}/{rel}: SHA-256 differs from SHA256SUMS")
                z.writestr(f"demand/{s}/{rel}", data)
                manifest.append((want, f"demand/{s}/{rel}"))
                n += 1
            data = sums.read_bytes()
            z.writestr(f"demand/{s}/SHA256SUMS", data)
            manifest.append((sha(data), f"demand/{s}/SHA256SUMS"))
        for folder, names in (("demand", DEMAND_EXTRA), ("twin", TWIN)):
            for f in names:
                data = (HERE / folder / f).read_bytes()
                z.writestr(f"{folder}/{f}", data)
                manifest.append((sha(data), f"{folder}/{f}"))
    print(f"demand.zip: {n} route files")
    (out / "MANIFEST.sha256").write_bytes("".join(f"{h}  {p}\n" for h, p in manifest).encode("utf-8"))    # LF, for sha256sum -c
    for zname in ("models.zip", "demand.zip"):
        bad = zipfile.ZipFile(out / zname).testzip()
        if bad:
            sys.exit(f"{zname}: {bad} is damaged")
        print(zname, round((out / zname).stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
