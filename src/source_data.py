"""Read the public archive and validate its minute keys."""

import pandas as pd


TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def read_member(bundle, suffix, columns=None):
    members = [name for name in bundle.namelist() if name.endswith(suffix)]
    if len(members) != 1:
        raise ValueError(f"ZIP needs exactly one member ending in {suffix}, found {len(members)}.")
    with bundle.open(members[0]) as stream:
        return pd.read_csv(stream, usecols=columns)


def parse_minute_keys(values, source):
    timestamps = pd.to_datetime(values, format=TIME_FORMAT, errors="raise")
    if timestamps.isna().any() or timestamps.duplicated().any():
        raise ValueError(f"Missing or duplicate minute keys in {source}.")
    if not timestamps.eq(timestamps.dt.floor("min")).all():
        raise ValueError(f"Non-minute-aligned timestamps in {source}.")
    return timestamps


def read_minutes(bundle, suffix, columns):
    frame = read_member(bundle, suffix, ["time", *columns]).rename(columns={"time": "timestamp"})
    frame["timestamp"] = parse_minute_keys(frame["timestamp"], suffix)
    return frame


def write_csv(frame, path):
    frame.to_csv(path, index=False, date_format=TIME_FORMAT)


def match_keys(left, right, on="timestamp"):
    if len(left) != len(right):
        raise ValueError(f"Tables differ in row count for join on {on}.")
    joined = left.merge(right, on=on, how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Tables do not have exactly the same keys for join on {on}.")
    return joined.drop(columns="_merge")
