"""Run each experiment from scratch. Refuse to mix with existing result files."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from hyperrfm.paths import OUTPUT, DATA, FIGURES

ROOT = Path(__file__).resolve().parents[1]
LOG = OUTPUT / "logs"
GROUPS = {
    "weak": ["benchmarks", "benchmarks --hybrid", "benchmarks --guard", "benchmarks --damped sod1", "plot_validation"],
    "lift": ["retest", "retest --refined", "retest --refined --ridge 0 box1 burg1 sod1",
             "retest --refined --ridge 1 box1 burg1 sod1"],
    "dg": ["dg_batch", "dg_report"],
    "modes": ["final_study --full", "mode_report"],
}


def hashes(files):
    return {str(p.relative_to(ROOT if p.is_relative_to(ROOT) else OUTPUT).as_posix()):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files) if p.is_file()}


def now():
    return datetime.now(timezone.utc).isoformat()


def run(item):
    name,commands = item
    with (LOG / (name+".log")).open("w", encoding="utf8") as log:
        for command in commands:
            cmd = [sys.executable, "-u", "-m", "validation."+command.split()[0], *command.split()[1:]]
            print(now(), *cmd, file=log, flush=True)
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(now(), "exit 0", file=log, flush=True)
            print(name,command,"OK",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, choices=range(1,5), default=1)
    jobs = parser.parse_args().jobs
    if any(p.is_file() for base in (DATA,FIGURES,LOG) for p in base.rglob("*")):
        raise SystemExit("Choose a fresh HYPERRFM_OUTPUT directory to avoid overwriting results.")
    LOG.mkdir(parents=True,exist_ok=True)
    manifest = dict(start=now(), jobs=jobs, python=sys.version, platform=platform.platform(),
                    packages={p:version(p) for p in ("numpy","torch","matplotlib","scipy","mpmath")},
                    source=hashes(p for d in ("hyperrfm","pyrfm","validation") for p in (ROOT/d).rglob("*.py")))
    (LOG/"start.json").write_text(json.dumps(manifest,indent=2))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run,GROUPS.items()))
    run(("figures",["plot_retest"]))
    manifest.update(end=now(),files=hashes(p for d in (DATA,FIGURES) for p in d.rglob("*")))
    (LOG/"manifest.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
