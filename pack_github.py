"""Article 3: the public repository folder (code and results; no video, no frames).

  python pack_github.py <out_dir>

Copies the code, the frozen protocol with its hash, the deviation log, the twin nets, the demand files, the checks
and the results of this folder into <out_dir>, adds the RESCO patch (`git diff fc65e91` of resco/, the article-2
E13 patch together with the `# A3` changes), the pinned requirements of the article-2 kit and the repository
README, LICENSE and .gitignore. The model checkpoints are not copied (MODELS.csv lists them; models.zip of
pack_archive.py). The only edits to copied files: the default path of the article-2 package release_v2 in
a3lib.py, twin/build_twin.py and demand/make_demand.py becomes the sibling clone ../video-to-sumo-rl/release_v2
(still overridable with A3_RELEASE, --src, --release). Every other file is byte-identical to this folder.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKS = HERE.parent / "data" / "outbox_HNU" / "checks"
KIT_REQ = Path(r"C:\Work\video-to-sumo-rl_new\release_v2\code\kit\requirements.txt")
LOCAL_RELEASE = r"C:\Work\video-to-sumo-rl_new\release_v2"

CODE = ["a3lib.py", "csrd.py", "classic.py", "reward_scale.py", "rl.py", "diag_wait.py", "diag_summary.py",
        "analysis.py", "curves.py", "pack_archive.py", "pack_github.py", "rl_maps.json",
        "protocol.md", "protocol.sha256", "DEVIATIONS.md"]
TWIN = ["build_twin.py", "flat.net.xml", "uphill.net.xml", "twin_checks.json"]
DEMAND = ["make_demand.py", "generation_log.json", "check_7_2_train_validation.csv", "check_7_2_test.csv",
          "hdv_share_train_validation.csv", "hdv_share_test.csv"]
CHECK_FILES = ["slope_emissions.py", "slope_emissions.csv", "car_following_slope.py", "hdv_share.py", "hdv_share.csv"]
RESULTS = ["krauss", "kps", "rl", "diag", "analysis_validation", "analysis_test", "analysis_curves.csv"]
PATH_EDITS = {
    "a3lib.py": (f'Path(os.environ.get("A3_RELEASE", r"{LOCAL_RELEASE}"))',
                 'Path(os.environ.get("A3_RELEASE", str(HERE.parent / "video-to-sumo-rl" / "release_v2")))'),
    "twin/build_twin.py": (f'default=Path(r"{LOCAL_RELEASE}\\network")',
                           'default=Path(__file__).resolve().parents[2] / "video-to-sumo-rl" / "release_v2" / "network"'),
    "demand/make_demand.py": (f'default=Path(r"{LOCAL_RELEASE}")',
                              'default=Path(__file__).resolve().parents[2] / "video-to-sumo-rl" / "release_v2"'),
}
GITIGNORE = """resco/
.venv/
__pycache__/
runs/
runs_diag/
runs_smoke/
runs_diag_smoke/
out/
demand/work/
*.pt
"""


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copyfile(src, dst)


def main(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    for f in CODE:
        copy(HERE / f, out / f)
    for f in TWIN:
        copy(HERE / "twin" / f, out / "twin" / f)
    for f in DEMAND:
        copy(HERE / "demand" / f, out / "demand" / f)
    for s in ("train", "validation", "test"):
        copy(HERE / "demand" / s, out / "demand" / s)
    for f in CHECK_FILES:
        copy(CHECKS / f, out / "checks" / f)
    for r in RESULTS:
        copy(HERE / "results" / r, out / "results" / r)
    copy(KIT_REQ, out / "requirements.txt")
    (out / "models").mkdir()
    shutil.copyfile(HERE.parent / "data" / "outbox_HNU" / "test_20261210" / "archive" / "MODELS.csv",
                    out / "models" / "MODELS.csv")
    patch = subprocess.run(["git", "-C", str(HERE / "resco"), "diff", "fc65e91", "--", "resco_benchmark"],
                           capture_output=True, check=True).stdout
    (out / "resco_integration").mkdir()
    (out / "resco_integration" / "resco_a3.patch").write_bytes(patch)
    for rel, (old, new) in PATH_EDITS.items():
        p = out / rel
        b = p.read_bytes()
        if b.count(old.encode()) != 1:
            sys.exit(f"{rel}: default path not found once")
        p.write_bytes(b.replace(old.encode(), new.encode()))
    (out / ".gitignore").write_bytes(GITIGNORE.encode())
    for f in out.rglob("*"):
        if f.is_file():
            f.chmod(0o666)    # the test route files are read-only here; the copies need not be
    n = sum(1 for f in out.rglob("*") if f.is_file())
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{out}: {n} files, {size / 1e6:.1f} MB (README.md, LICENSE, LICENSE-DATA written separately)")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
