"""Build the fixed cohort and nine-minute input windows without exposing test targets."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .common import ROOT, digest, read_json, write_json
from .environment import archive_integrity
from .source_data import read_member, read_minutes, write_csv


OFFSET_FLAGS = ["control_log_offset_active_min", "control_log_offset_active_max"]
FEATURES = ["wind_speed_ms", "relative_wind_deg", "yaw_offset_deg"]
MINUTE = pd.Timedelta(minutes=1)


def history_columns(minutes):
    return [f"history_t_minus_{lag}" for lag in range(minutes, 0, -1)]


def wrap(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def circular_wind_from(directions):
    radians = np.deg2rad(directions)
    direction = np.rad2deg(np.arctan2(np.sin(radians).mean(axis=1), np.cos(radians).mean(axis=1)))
    # Round away floating-point error at exact boundaries, then normalize north.
    return np.round(direction, 12) % 360.0


def consecutive_rows(valid, continuous):
    starts = ~continuous | ~valid | ~valid.shift(fill_value=False)
    lengths = valid.groupby(starts.cumsum(), sort=False).cumcount() + 1
    return lengths.where(valid, 0)


def derive_features(paired, dataset, sampling):
    refs = dataset["reference_turbines"]
    nacelle = f"nacelle_position_{dataset['upstream']}_avg"
    wind_columns = [f"wind_speed_{i}_avg" for i in refs]
    direction_columns = [f"wind_direction_{i}_avg" for i in refs]
    flags = [f"derate_{i}" for i in [*refs, dataset["upstream"]]]
    timestamps = paired["timestamp"]
    adjacent = timestamps.diff().eq(MINUTE)
    inactive = paired[OFFSET_FLAGS].eq(0).all(axis=1)
    stable = consecutive_rows(inactive, adjacent).ge(sampling["stable_minutes"])

    speed = paired[wind_columns].to_numpy(dtype=float).mean(axis=1)
    direction = circular_wind_from(paired[direction_columns].to_numpy(dtype=float))
    angle = wrap(direction - sampling["alignment_deg"])
    yaw = wrap(paired[nacelle] - direction)
    finite = np.isfinite(paired[[*wind_columns, *direction_columns, nacelle]]).all(axis=1)
    input_quality = finite & (speed > 0.0) & paired[flags].eq(0).all(axis=1)
    usable = stable & input_quality

    day = timestamps.dt.normalize()
    split = pd.Series("", index=paired.index, dtype="str")
    for name, rule in sampling["splits"].items():
        start, end = map(pd.Timestamp, rule["dates"])
        selected = day.between(start, end)
        if split[selected].ne("").any():
            raise ValueError("Date splits overlap.")
        split.loc[selected] = name
    same_day = day.eq(day.shift())
    window = consecutive_rows(usable, adjacent & same_day).ge(sampling["history_minutes"] + 1)

    wind_low, wind_high = sampling["wind_speed_range_ms"]
    direction_low, direction_high = sampling["wind_direction_range_deg"]
    domain = (speed >= wind_low) & (speed < wind_high) & (direction >= direction_low) & (direction < direction_high)
    downstream_ok = paired[f"derate_{dataset['downstream']}"].eq(0)
    band = np.searchsorted(sampling["absolute_offset_edges_deg"], np.abs(angle), side="left") + 1
    return pd.DataFrame({
        "timestamp": timestamps,
        "split": split,
        "wind_speed_ms": speed,
        "wind_from_deg": direction,
        "relative_wind_deg": angle,
        "yaw_offset_deg": yaw,
        "direction_band": band,
        "stable_control": stable,
        "input_quality": input_quality,
        "in_current_domain": domain,
        "downstream_not_derated": downstream_ok,
        "window_ready": window,
    })


def candidate_masks(minutes):
    stable = minutes["stable_control"]
    valid_input = stable & minutes["input_quality"]
    within_domain = valid_input & minutes["in_current_domain"]
    current = within_domain & minutes["downstream_not_derated"]
    return {
        "stable_control": stable,
        "eligible_input": valid_input,
        "operating_domain": within_domain,
        "candidate": current,
        "window": current & minutes["window_ready"],
    }


def select_windows(minutes, sampling):
    current = candidate_masks(minutes)["window"] & minutes["split"].ne("")
    fields = ["timestamp", "split", *FEATURES, "wind_from_deg", "direction_band"]
    rows = minutes.loc[current, fields].copy()
    history_count = sampling["history_minutes"]
    for lag, column in zip(range(history_count, 0, -1), history_columns(history_count), strict=True):
        rows[column] = rows["timestamp"] - lag * MINUTE
    return rows


def load_field_inputs(bundle, dataset):
    refs = dataset["reference_turbines"]
    turbines = [*refs, dataset["upstream"], dataset["downstream"]]
    ref_power = [f"active_power_{i}_avg" for i in refs]
    columns = [
        *[f"wind_speed_{i}_avg" for i in refs],
        *[f"wind_direction_{i}_avg" for i in refs],
        *[f"derate_{i}" for i in turbines],
        f"nacelle_position_{dataset['upstream']}_avg",
        *ref_power,
    ]
    scada = read_minutes(bundle, "SCADA_1minData.csv", columns)
    control = read_minutes(bundle, "ControlLog_1minData.csv", OFFSET_FLAGS)
    aligned = scada.merge(control, on="timestamp", how="outer", indicator=True, validate="one_to_one")
    joined = aligned.loc[aligned["_merge"].eq("both")].sort_values("timestamp").reset_index(drop=True)
    timestamp = joined["timestamp"]
    evidence = {
        "scada_rows": len(scada),
        "control_rows": len(control),
        "paired_rows": len(joined),
        "scada_unmatched": int(aligned["_merge"].eq("left_only").sum()),
        "control_unmatched": int(aligned["_merge"].eq("right_only").sum()),
        "first_timestamp": str(timestamp.min()),
        "last_timestamp": str(timestamp.max()),
        "paired_days": int(timestamp.dt.normalize().nunique()),
        "continuity_gaps": int(timestamp.diff().iloc[1:].ne(MINUTE).sum()),
    }
    expected = dataset["paired_rows"]
    if (len(scada), len(control), len(joined)) != (expected, expected, expected):
        raise ValueError(f"SCADA/control counts differ from the archive contract: {evidence}")
    if any(evidence[key] != dataset[key] for key in ("first_timestamp", "last_timestamp")):
        raise ValueError(f"Paired timestamp range differs from the archive contract: {evidence}")

    power = joined[ref_power].to_numpy(dtype=float)
    reference = joined[["timestamp"]].assign(reference_kw=power.mean(axis=1))
    return joined.drop(columns=[*ref_power, "_merge"]), reference, evidence


def assert_expected_windows(minutes, windows, sampling):
    masks = candidate_masks(minutes)
    coverage = []
    for name, rule in sampling["splits"].items():
        in_split = minutes["split"].eq(name)
        in_windows = windows["split"].eq(name)
        counts = {step: int((in_split & mask).sum()) for step, mask in masks.items()}
        counts["paired"] = int(in_split.sum())
        counts["window_dates"] = int(windows.loc[in_windows, "timestamp"].dt.normalize().nunique())
        if any(counts[key] != value for key, value in rule["expected"].items()):
            raise ValueError(f"{name} candidate and window counts differ: {counts}")
        coverage.append({"split": name, **counts})
    test_bands = (
        windows.loc[windows["split"].eq("test"), "direction_band"]
        .value_counts().reindex([1, 2, 3], fill_value=0).to_list()
    )
    if test_bands != sampling["test_window_band_counts"]:
        raise ValueError(f"Test candidate angle-band counts differ: {test_bands}")
    return coverage, [int(count) for count in test_bands]


def training_ti(train, cube):
    joined = train[["timestamp"]].merge(cube, how="left", on="timestamp", validate="one_to_one")
    ti = joined["ti_10min_80"].to_numpy(dtype=float) / 100.0
    finite = ti[np.isfinite(ti)]
    if not len(finite):
        raise ValueError("No finite hub-height TI measurements for accepted training minutes.")
    median = float(np.median(finite))
    return {
        "accepted_training_minutes": len(train),
        "finite_ti_minutes": len(finite),
        "median": median,
        "rounded_to_6_decimals": round(median, 6),
    }


def prepare(run):
    run.require("check-env")
    dataset = run.config["dataset"]
    sampling = run.config["sampling"]
    integrity = archive_integrity(dataset)
    archive = ROOT / dataset["archive"]
    destination = run.processed
    if destination.exists():
        raise ValueError(f"Prepared data already exists for {run.directory.name}. Use a fresh run.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(archive) as bundle:
        paired, reference, pairs = load_field_inputs(bundle, dataset)
        cube = read_minutes(bundle, "WindCube_1minData.csv", ["ti_10min_80"])
        coordinates = read_member(bundle, "Coordinates_staticData.csv", ["Turbine", "Latitude", "Longitude"])
        curve = read_member(bundle, "GuaranteedPowerCurve_staticData.csv", ["V", "P", "Ct"])
    minutes = derive_features(paired, dataset, sampling)
    windows = select_windows(minutes, sampling)
    coverage, test_bands = assert_expected_windows(minutes, windows, sampling)

    with TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        write_csv(windows[["timestamp", "split"]], staging / "window_candidates.csv")
        subprocess.run(
            [
                sys.executable, "-s", "-B", "-m", "src.label_audit", str(archive),
                str(staging / "window_candidates.csv"), str(staging), str(dataset["downstream"]),
            ], cwd=ROOT, check=True,
        )
        audit = read_json(staging / "label_eligibility.json")
        accepted = []
        for row in coverage:
            name = row["split"]
            valid = pd.read_csv(staging / f"valid_{name}.csv", parse_dates=["timestamp"])
            eligible = windows.loc[windows["split"].eq(name)].merge(
                valid, on="timestamp", validate="one_to_one",
            )
            if len(eligible) != audit[name]["valid"] or eligible.empty:
                raise ValueError(f"Inconsistent label eligibility accounting for {name}.")
            row["accepted"] = len(eligible)
            row["accepted_dates"] = int(eligible["timestamp"].dt.normalize().nunique())
            for step in ("missing", "infinite", "negative"):
                row[f"label_{step}"] = audit[name][step]
            write_csv(eligible, staging / f"{name}.csv")
            accepted.append(eligible)

        common = pd.concat(accepted, ignore_index=True)
        ti = training_ti(accepted[0], cube)
        if ti["rounded_to_6_decimals"] != run.config["physics"]["ti"]:
            raise ValueError(f"Training TI did not match the fixed value: {ti}")
        write_csv(minutes, staging / "minutes.csv")
        write_csv(coordinates, staging / "coordinates.csv")
        write_csv(curve, staging / "power_curve.csv")
        reference = common[["timestamp", "split"]].merge(reference, on="timestamp", validate="one_to_one")
        write_csv(reference, staging / "reference_power.csv")
        write_csv(pd.DataFrame(coverage), staging / "cohort_counts.csv")

        daily = common.assign(date=common["timestamp"].dt.strftime("%Y-%m-%d"))
        day_coverage = daily.groupby(["split", "date"], sort=False).agg(
            minutes=("timestamp", "size"), wind_min_ms=("wind_speed_ms", "min"),
            wind_max_ms=("wind_speed_ms", "max"),
        ).reset_index()
        write_csv(day_coverage, staging / "date_coverage.csv")
        band_coverage = daily.loc[daily["split"].eq("test")].groupby("direction_band").agg(
            minutes=("timestamp", "size"), dates=("date", "nunique"),
            wind_min_ms=("wind_speed_ms", "min"), wind_max_ms=("wind_speed_ms", "max"),
        ).reset_index()
        write_csv(band_coverage, staging / "test_band_coverage.csv")
        test_reference = reference.loc[reference["split"].eq("test"), "reference_kw"]
        evidence = {
            "raw_dataset": integrity,
            "pairing": pairs,
            "published_time": "naive timestamp retained as supplied; date split is not timezone-shifted",
            "splits": coverage,
            "test_candidate_angle_bands": test_bands,
            "test_reference_invalid_or_nonpositive": int((~np.isfinite(test_reference) | test_reference.le(0)).sum()),
            "training_ti": ti,
            "test_numeric_labels_exported": False,
            "processed_path": destination.relative_to(ROOT).as_posix(),
            "files_sha256": {path.name: digest(path) for path in sorted(staging.iterdir())},
        }
        write_json(staging / "data_audit.json", evidence)
        staging.rename(destination)
    return evidence
