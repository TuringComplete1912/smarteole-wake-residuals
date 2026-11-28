"""Run the published SMARTEOLE models on prepared, unlabeled minute inputs."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import yaml

from models.deeponet_114k import WideDeepONet
from models.mlp_128 import WideResidualMLP
from models.upstream_evaluation import classic_path, frozen_calibration, neural_path
from models.upstream_networks import NETWORKS, build_network
from models.upstream_study import attach_features
from models.upstream_v2 import CLASSIC, predict_matrix
from src.common import DEFAULT_CONFIG, ROOT, read_json
from src.data import FEATURES, MINUTE, history_columns, wrap
from src.models import GROUPS, seeds_for
from src.physics import predict_baseline
from src.source_data import parse_minute_keys, write_csv
from src.training import Inputs, Standardization, input_tensors, model_power, neural_predict, read_checkpoint, restore_kw


CHECKPOINTS = ROOT / "models"
VARIANTS = ("upstream-v2", "original", "widened")
WIDENED_MODELS = {"R3_w128": WideResidualMLP, "H2_114k": WideDeepONet}
INPUT_COLUMNS = {"timestamp", "wind_speed_ms", "wind_from_deg", "yaw_offset_deg"}
RESULT_COLUMNS = ["timestamp", "split", "model", "seed", "floris_kw", "prediction_kw", "correction_kw"]


def read_inputs(path, required, optional):
    frame = pd.read_csv(path)
    if not required <= set(frame.columns) <= required | optional:
        raise ValueError(f"{path.name} must contain {sorted(required)}; optional: {sorted(optional)}.")
    if frame.empty:
        raise ValueError(f"{path.name} must contain at least one minute.")
    return frame.assign(timestamp=parse_minute_keys(frame.timestamp, path.name))


def prepare_inputs(minutes_path, targets_path, sampling):
    minutes = read_inputs(minutes_path, INPUT_COLUMNS, {"observed_upstream_kw"})
    targets = read_inputs(targets_path, {"timestamp"}, {"split"})
    if "split" not in targets:
        targets["split"] = "inference"
    if "observed_upstream_kw" not in minutes:
        minutes["observed_upstream_kw"] = np.nan
    for column in (INPUT_COLUMNS - {"timestamp"}) | {"observed_upstream_kw"}:
        minutes[column] = pd.to_numeric(minutes[column], errors="raise")
    if not np.isfinite(minutes[["wind_speed_ms", "wind_from_deg", "yaw_offset_deg"]]).all().all():
        raise ValueError("Wind speed, wind direction and yaw must be finite for every supplied minute.")
    if (minutes.wind_speed_ms.le(0) | ~minutes.wind_from_deg.between(0, 360, inclusive="left")
            | ~minutes.yaw_offset_deg.between(-180, 180, inclusive="left")).any():
        raise ValueError("Require positive wind speed, wind direction in [0,360) and yaw in [-180,180).")
    minutes["relative_wind_deg"] = wrap(minutes.wind_from_deg - sampling["alignment_deg"])
    minutes = minutes.set_index("timestamp")
    missing = pd.DatetimeIndex(targets.timestamp).difference(minutes.index)
    if len(missing):
        raise ValueError(f"Missing target input minute: {missing[0]}.")
    frame = targets.join(
        minutes[[*FEATURES, "wind_from_deg"]], on="timestamp", validate="one_to_one",
    )
    wind_low, wind_high = sampling["wind_speed_range_ms"]
    direction_low, direction_high = sampling["wind_direction_range_deg"]
    inside = (frame.wind_speed_ms.between(wind_low, wind_high, inclusive="left")
              & frame.wind_from_deg.between(direction_low, direction_high, inclusive="left"))
    if not inside.all():
        raise ValueError("Target minutes must lie within the configured wind-speed and wind-direction ranges.")
    frame["direction_band"] = np.searchsorted(
        sampling["absolute_offset_edges_deg"], frame.relative_wind_deg.abs(), side="left",
    ) + 1
    history_count = sampling["history_minutes"]
    names = history_columns(history_count)
    for lag, name in zip(range(history_count, 0, -1), names, strict=True):
        frame[name] = frame.timestamp - lag * MINUTE
    if not frame[names[0]].dt.normalize().eq(frame.timestamp.dt.normalize()).all():
        raise ValueError("All eight history minutes must lie on the target minute's date.")
    history_keys = pd.DatetimeIndex(frame[names].to_numpy(dtype="datetime64[us]").ravel())
    missing = history_keys.difference(minutes.index)
    if len(missing):
        raise ValueError(f"Missing one of the eight consecutive history minutes: {missing[0]}.")
    return frame, minutes, history_keys


def load_network(network, path):
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return network


def upstream_predictions(frame, minutes, template, config):
    seeds = config["training"]["neural"]["seeds"]
    observed = minutes.loc[frame.timestamp, "observed_upstream_kw"].reset_index()
    frame = attach_features(template, frame, observed, config["physics"]["batch_size"])
    classics = {name: joblib.load(classic_path(name)) for name in CLASSIC}
    networks = {
        (name, seed): load_network(build_network(name), neural_path(name, seed))
        for name in NETWORKS for seed in seeds
    }
    scaler, prior = joblib.load(CHECKPOINTS / "upstream_v2_transform.joblib")
    return predict_matrix(frame, minutes, classics, networks, scaler, prior)


def original_predictions(frame, minutes, history_keys, template, config, variant):
    physics_batch = config["physics"]["batch_size"]
    baseline = predict_baseline(template, frame, physics_batch)
    saved = read_json(CHECKPOINTS / "standardization.json")
    if saved["features"] != FEATURES:
        raise ValueError("The standardization channel order differs from the frozen model.")
    scaler = Standardization(np.asarray(saved["mean"]), np.asarray(saved["scale"]))
    history = minutes.loc[history_keys, FEATURES].to_numpy().reshape(len(frame), -1, len(FEATURES))
    keys = frame[["timestamp", "split"]]
    inputs = Inputs(keys, scaler.apply(frame[FEATURES].to_numpy()), scaler.apply(history), baseline, None)
    seeds = config["training"]["neural"]["seeds"]
    rated_kw = saved["output_scale_kw"]
    rows = [keys.assign(model="F", seed=0, floris_kw=baseline, prediction_kw=baseline)]
    if variant == "original":
        for name in GROUPS[1:]:
            for seed in seeds_for(name, seeds):
                model = read_checkpoint(CHECKPOINTS, name, seed)
                power = model_power(name, model, inputs, rated_kw)
                rows.append(keys.assign(model=name, seed=seed, floris_kw=baseline, prediction_kw=power))
    else:
        packed = input_tensors(inputs)
        for name, constructor in WIDENED_MODELS.items():
            for seed in seeds:
                model = load_network(constructor(), CHECKPOINTS / f"{name}_{seed}.pt")
                power = restore_kw(name, neural_predict(model, packed), baseline, rated_kw)
                rows.append(keys.assign(model=name, seed=seed, floris_kw=baseline, prediction_kw=power))
    return pd.concat(rows, ignore_index=True)


def predict(minutes_path, targets_path, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model family: {variant}.")
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    frame, minutes, history_keys = prepare_inputs(minutes_path, targets_path, config["sampling"])
    template = frozen_calibration()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if variant == "upstream-v2":
            results = upstream_predictions(frame, minutes, template, config)
        else:
            results = original_predictions(frame, minutes, history_keys, template, config, variant)
    results["correction_kw"] = results.prediction_kw - results.floris_kw
    if not np.isfinite(results[["floris_kw", "prediction_kw", "correction_kw"]]).all().all():
        raise ValueError("A model returned nonfinite power or correction.")
    return results[RESULT_COLUMNS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=Path, required=True, help="Prepared minute-level CSV")
    parser.add_argument("--targets", type=Path, required=True, help="Requested timestamp CSV")
    parser.add_argument("--variant", choices=VARIANTS, default="upstream-v2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new filename.")
    try:
        result = predict(args.minutes, args.targets, args.variant)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(result, args.output)
    print(f"{len(result)} predictions written to {args.output}")


if __name__ == "__main__":
    main()
