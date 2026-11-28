"""Local experiment paths, integrity checks, and run evidence."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.",
        encoding="utf-8", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


@dataclass(frozen=True)
class Run:
    config_path: Path
    directory: Path
    config: dict
    approval: str | None = None

    @property
    def processed(self):
        return ROOT / "data" / "processed" / self.directory.name

    def marker(self, stage):
        return self.directory / "stages" / f"{stage}.json"

    def require(self, stage):
        marker = self.marker(stage)
        if not marker.is_file():
            raise ValueError(f"Run {stage} and pass its checks first.")
        evidence = read_json(marker)
        if evidence["status"] != "passed" or evidence["config_sha256"] != digest(self.config_path):
            raise ValueError(f"The {stage} record does not match this configuration. Use a fresh run.")
        return evidence
