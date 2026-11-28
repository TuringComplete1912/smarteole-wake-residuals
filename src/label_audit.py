"""Audit label eligibility in isolation, releasing numeric labels only for training and validation."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .common import write_json
from .source_data import parse_minute_keys, read_minutes, write_csv


def audit_labels(archive, candidate_path, output, downstream):
    candidates = pd.read_csv(candidate_path)
    candidates["timestamp"] = parse_minute_keys(candidates["timestamp"], "candidate window list")
    power_column = f"active_power_{downstream}_avg"
    with ZipFile(archive) as bundle:
        power = read_minutes(bundle, "SCADA_1minData.csv", [power_column])
    joined = candidates.merge(
        power.rename(columns={power_column: "observed_kw"}),
        on="timestamp", how="left", indicator=True, validate="one_to_one",
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Some window keys are missing from SCADA during label eligibility audit.")

    audit = {}
    for split in ("train", "validation", "test"):
        rows = joined.loc[joined["split"].eq(split)]
        values = rows["observed_kw"]
        finite = np.isfinite(values)
        negative = finite & values.lt(0.0)
        valid = rows.loc[finite & ~negative, ["timestamp", "observed_kw"]]
        write_csv(valid[["timestamp"]], output / f"valid_{split}.csv")
        if split != "test":
            write_csv(valid, output / f"{split}_labels.csv")
        audit[split] = {
            "candidate": len(rows),
            "missing": int(values.isna().sum()),
            "infinite": int(np.isinf(values).sum()),
            "negative": int(negative.sum()),
            "valid": len(valid),
        }
    write_json(output / "label_eligibility.json", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("candidate_keys", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("downstream", type=int)
    args = parser.parse_args()
    audit_labels(args.archive, args.candidate_keys, args.output, args.downstream)


if __name__ == "__main__":
    main()
