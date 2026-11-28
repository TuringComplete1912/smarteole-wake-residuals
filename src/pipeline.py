"""Execute a verified stage of the local SMARTEOLE experiment."""

import argparse
from importlib import import_module
import os
from pathlib import Path
import sys
from time import perf_counter

from .common import DEFAULT_CONFIG, ROOT, Run, digest, write_json


def main():
    stages = {
        "check-env": ("environment", "check_environment"),
        "prepare": ("data", "prepare"),
        "physics-smoke": ("physics", "physics_smoke"),
        "calibrate": ("physics", "calibrate"),
        "train-smoke": ("training", "train_smoke"),
        "train": ("training", "train"),
        "freeze": ("freeze", "freeze"),
        "audit-leakage": ("leakage", "audit_leakage"),
        "score": ("scoring", "score"),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs" / "run-001")
    parser.add_argument("--approve-test", help="User-approved SHA-256 of freeze_manifest.json")
    args = parser.parse_args()

    from filelock import FileLock
    import yaml

    directory = args.run_dir.resolve()
    config_path = args.config.resolve()
    if directory.parent != ROOT / "outputs":
        parser.error("--run-dir must be a direct subdirectory of the project outputs directory")
    if not config_path.is_relative_to(ROOT):
        parser.error("--config must be within the project workspace")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run = Run(config_path, directory, config, args.approve_test)
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

    with FileLock(directory / ".run.lock", timeout=0):
        if run.marker(args.stage).exists():
            run.require(args.stage)
            print(f"{args.stage}: already passed in {directory.name}")
            return
        started = perf_counter()
        module, function = stages[args.stage]
        evidence = getattr(import_module(f".{module}", __package__), function)(run)
        marker = {
            "status": "passed",
            "stage": args.stage,
            "command": ["python", "-m", "src.pipeline", *sys.argv[1:]],
            "elapsed_seconds": round(perf_counter() - started, 3),
            "config_sha256": digest(config_path),
            "evidence": evidence,
        }
        write_json(run.marker(args.stage), marker)
        print(f"{args.stage}: passed ({marker['elapsed_seconds']:.2f}s)")


if __name__ == "__main__":
    main()
