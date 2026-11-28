"""Verify the prescribed Python environment and archived inputs."""

import importlib
from importlib import metadata
import os
import stat
import subprocess
import sys

from .common import ROOT, digest, read_json, write_json


MODULES = {
    "floris": "floris",
    "torch": "torch",
    "scikit-learn": "sklearn",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "pytest": "pytest",
    "PyYAML": "yaml",
}


def archive_integrity(config):
    archive = ROOT / config["archive"]
    actual = {
        "bytes": archive.stat().st_size,
        "md5": digest(archive, "md5"),
        "sha256": digest(archive),
    }
    if any(actual[key] != config[key] for key in actual):
        raise ValueError("Raw dataset integrity check failed.")
    return actual


def check_environment(run):
    expected_python = ROOT / ".venv" / "python.exe"
    if sys.version_info[:2] != (3, 12) or not os.path.samefile(sys.executable, expected_python):
        raise ValueError(f"Use the Python 3.12 interpreter at {expected_python}.")

    inventory = read_json(ROOT / "docs" / "source_inventory.json")
    if len(inventory["attachments"]) != 4:
        raise ValueError("Expected four archived attachments.")
    for entry in inventory["attachments"]:
        path = ROOT / entry["file"]
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Archived attachment failed integrity check: {path.name}")

    dataset = run.config["dataset"]
    raw = ROOT / dataset["archive"]
    raw_checks = archive_integrity(dataset)
    if raw.stat().st_mode & stat.S_IWRITE:
        raise ValueError("The official dataset archive must be marked read-only.")

    for module in MODULES.values():
        importlib.import_module(module)
    import torch

    versions = {name: metadata.version(name) for name in MODULES}
    if versions["floris"] != run.config["physics"]["floris_version"]:
        raise ValueError(f"Unexpected FLORIS version: {versions['floris']}")
    tensor = torch.tensor([2.0, 3.0], device="cpu")
    if torch.version.cuda is not None or tensor.sum().item() != 5.0:
        raise ValueError("The CPU PyTorch check failed.")
    check = subprocess.run(
        [sys.executable, "-s", "-m", "pip", "check"],
        check=True, capture_output=True, text=True,
    )

    packages = {item.metadata["Name"]: item.version for item in metadata.distributions()}
    pip_lock = ROOT / "requirements-lock.txt"
    pip_lock.write_text(
        "# Windows x64, Python 3.12. Install the CPU wheel of torch from its official index.\n"
        + "".join(f"{name}=={packages[name]}\n" for name in sorted(packages, key=str.casefold)),
        encoding="utf-8",
    )
    conda_lock = ROOT / "conda-win-64.lock"
    conda_packages = []
    for record in sorted((expected_python.parent / "conda-meta").glob("*.json")):
        package = read_json(record)
        conda_packages.append(f"{package['url']}#{package['md5']}")
    conda_lock.write_text(
        "# platform: win-64\n@EXPLICIT\n" + "\n".join(conda_packages) + "\n", encoding="utf-8",
    )
    evidence = {
        "python": sys.version.split()[0],
        "interpreter": expected_python.relative_to(ROOT).as_posix(),
        "packages": versions,
        "torch_cpu": True,
        "pip_check": check.stdout.strip(),
        "archived_attachments": len(inventory["attachments"]),
        "dataset": {**raw_checks, "read_only": True},
        "lock_sha256": {path.name: digest(path) for path in (conda_lock, pip_lock)},
    }
    write_json(run.directory / "environment.json", evidence)
    return evidence
