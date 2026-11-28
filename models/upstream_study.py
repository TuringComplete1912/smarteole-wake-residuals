"""Development-period diagnostics for transfer of measured upstream power errors."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import yaml

from src.common import DEFAULT_CONFIG, ROOT, digest, read_json, write_json
from src.data import FEATURES, training_ti
from src.freeze import verify_hashes
from src.physics import calibration_search, solve, to_floris_yaw, with_kb
from src.source_data import match_keys, read_minutes, write_csv


ORIGINAL = ROOT / "outputs" / "run-001"
DEST = ROOT / "outputs" / "upstream-v2"
PROCESSED = ROOT / "data" / "processed" / "run-001"
FOLDS = {
    "A": ("2020-03-05", "2020-03-06", "2020-03-12"),
    "B": ("2020-03-12", "2020-03-13", "2020-03-18"),
    "C": ("2020-04-13", "2020-04-14", "2020-04-28"),
}
LIMIT = 1.0


def read_frame(file):
    return pd.read_csv(file, parse_dates=["timestamp"])


def checked_config():
    manifest = ORIGINAL / "freeze_manifest.json"
    record = read_json(manifest)
    if digest(manifest) != read_json(ORIGINAL / "stages" / "freeze.json")["evidence"]["freeze_sha256"]:
        raise ValueError("Original freeze manifest mismatch.")
    verify_hashes(ROOT, record["files_sha256"])
    return yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def upstream_inputs(config):
    with ZipFile(ROOT / config["dataset"]["archive"]) as bundle:
        observations = read_minutes(bundle, "SCADA_1minData.csv", ["active_power_6_avg"])
        windcube = read_minutes(bundle, "WindCube_1minData.csv", ["ti_10min_80"])
    return observations.rename(columns={"active_power_6_avg": "observed_upstream_kw"}), windcube


def independent_keys(split):
    keys = read_frame(PROCESSED / f"{split}.csv")
    if split == "test":
        return keys
    labels = read_frame(PROCESSED / f"{split}_labels.csv")
    return match_keys(keys, labels)


def simulate_pair(template, frame, batch_size):
    as_is = []
    free = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start:start + batch_size]
        inputs = (batch.wind_speed_ms, batch.wind_from_deg, to_floris_yaw(batch.yaw_offset_deg))
        as_is.append(solve(template, *inputs))
        free.append(solve(template, *inputs, no_wake=True))
    return np.concatenate(as_is), np.concatenate(free)


def attach_features(template, frame, upstream, batch_size):
    data = match_keys(frame, upstream.loc[upstream.timestamp.isin(frame.timestamp)])
    powers, free = simulate_pair(template, data, batch_size)
    valid = np.isfinite(data.observed_upstream_kw) & data.observed_upstream_kw.ge(0)
    data["floris_kw"] = powers[:, 1]
    data["floris_upstream_kw"] = powers[:, 0]
    data["floris_free_kw"] = free[:, 1]
    data["wake_loss_kw"] = np.maximum(free[:, 1] - powers[:, 1], 0.0)
    data["r6_kw"] = (data.observed_upstream_kw - powers[:, 0]).where(valid)
    fraction = np.clip(powers[:, 1] / np.maximum(free[:, 1], 1), 0.0, 1.0)
    data["wake_scaled_r6_kw"] = data.r6_kw * fraction
    return data


def fit_fold(config, template, frame, cube):
    ti = training_ti(frame, cube)
    adjusted = with_kb(template, config["physics"]["kb_default"])
    adjusted["flow_field"]["turbulence_intensities"] = [ti["rounded_to_6_decimals"]]
    table, kb = calibration_search(adjusted, frame, config["physics"])
    return with_kb(adjusted, kb), {"kb": kb, "ti": ti, "kb_search": table.to_dict("records")}


def fit_scale(signal, target):
    signal, target = np.asarray(signal), np.asarray(target)
    valid = np.isfinite(signal) & np.isfinite(target) & (np.abs(signal) > 1e-9)
    if not valid.any():
        return 0.0
    ratio = target[valid] / signal[valid]
    weight = np.abs(signal[valid])
    order = np.argsort(ratio, kind="stable")
    index = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
    return float(np.clip(ratio[order[index]], 0.0, LIMIT))


def apply_transfer(baseline, signal, gain):
    safe_signal = np.where(np.isfinite(signal), signal, 0.0)
    return np.asarray(baseline) + safe_signal * np.clip(gain, 0.0, LIMIT)


def conditional_scales(fit, evaluation, column):
    default = fit_scale(fit[column], fit.observed_kw - fit.floris_kw)
    scales = {}
    for band, available in fit.groupby("direction_band"):
        usable = available.loc[available[column].notna()]
        scales[band] = (
            fit_scale(usable[column], usable.observed_kw - usable.floris_kw)
            if usable.timestamp.dt.normalize().nunique() >= 2 else default
        )
    return evaluation.direction_band.map(scales).fillna(default).to_numpy()


def iteration_candidates(fit, evaluation, config):
    power = evaluation.floris_kw.to_numpy()
    residual = fit.observed_kw - fit.floris_kw
    yield "train_median", power + np.median(residual)
    for column, name in [("r6_kw", "raw"), ("wake_scaled_r6_kw", "wake_scaled")]:
        signal = evaluation[column]
        yield f"{name}_global", apply_transfer(power, signal, fit_scale(fit[column], residual))
        yield f"{name}_bands", apply_transfer(power, signal, conditional_scales(fit, evaluation, column))

    new = [*FEATURES, "r6_kw", "floris_upstream_kw", "wake_loss_kw"]
    fit_valid = fit.r6_kw.notna()
    eval_valid = evaluation.r6_kw.notna()
    ridge_options = config["training"]["ridge"]
    gbdt_options = config["training"]["gbdt"]
    for columns, kind in [(FEATURES, "old"), (new, "augmented")]:
        good = fit_valid if kind == "augmented" else np.ones(len(fit), dtype=bool)
        score = eval_valid if kind == "augmented" else np.ones(len(evaluation), dtype=bool)
        features = StandardScaler().fit(fit.loc[good, columns])
        x = features.transform(fit.loc[good, columns])
        v = features.transform(evaluation.loc[score, columns])
        for name, model in [
            ("ridge", Ridge(**ridge_options)),
            ("gbdt", HistGradientBoostingRegressor(**gbdt_options)),
        ]:
            model.fit(x, residual.loc[good].to_numpy() / 2050.0)
            correction = np.zeros(len(power))
            correction[score] = 2050 * model.predict(v)
            for amount in (0.25, 0.5, 1.0):
                yield f"{kind}_{name}_{amount:g}", power + amount * correction

    fit_gain = fit_valid & fit.r6_kw.abs().gt(5)
    for signal in ("r6_kw", "wake_scaled_r6_kw"):
        valid = fit_gain & fit[signal].abs().gt(5)
        columns = [*FEATURES, "floris_upstream_kw", "wake_loss_kw", "r6_kw"]
        x = fit.loc[valid, columns]
        v = evaluation.loc[eval_valid, columns]
        r = fit.loc[valid, signal].to_numpy()
        y = residual.loc[valid].to_numpy() / r
        gain = np.zeros(len(evaluation))
        linear = Ridge(alpha=1.0).fit(x, y, sample_weight=r**2 / np.mean(r**2))
        gain[eval_valid] = linear.predict(v)
        yield f"signed_ridge_{signal}", apply_transfer(power, evaluation[signal], gain)
        tree = HistGradientBoostingRegressor(**{**gbdt_options, "loss": "absolute_error"})
        tree.fit(x, y, sample_weight=np.abs(r) / np.abs(r).mean())
        gain[eval_valid] = tree.predict(v)
        yield f"signed_gbdt_{signal}", apply_transfer(power, evaluation[signal], gain)


def summarize_development(predictions):
    predictions = predictions.copy()
    predictions["date"] = predictions.timestamp.dt.normalize()
    predictions["error_kw"] = (predictions.prediction_kw - predictions.observed_kw).abs()
    predictions["gain_kw"] = (predictions.floris_kw - predictions.observed_kw).abs() - predictions.error_kw
    per_date = predictions.groupby(["fold", "model", "date"], sort=False).gain_kw.agg(["size", "mean"]).reset_index()
    per_date = per_date.rename(columns={"size": "minutes", "mean": "gain_kw"})
    per_fold = predictions.groupby(["fold", "model"], sort=False).agg(
        minutes=("timestamp", "size"), mae_kw=("error_kw", "mean"), gain_kw=("gain_kw", "mean"),
    ).reset_index()
    day_equality = per_date.groupby(["fold", "model"]).gain_kw.mean().rename("day_equal_gain_kw")
    per_fold = per_fold.join(day_equality, on=["fold", "model"])
    across = predictions.groupby("model").gain_kw.agg(["mean", "size"]).rename(columns={"mean": "pooled_gain_kw", "size": "minutes"})
    across["fold_equal_gain_kw"] = per_fold.groupby("model").gain_kw.mean()
    across["day_equal_gain_kw"] = per_date.groupby("model").gain_kw.mean()
    across["positive_folds"] = per_fold.assign(positive=per_fold.gain_kw.gt(0)).groupby("model").positive.sum()
    return per_date, per_fold, across.sort_values("day_equal_gain_kw", ascending=False).reset_index()


def explore():
    config = checked_config()
    upstream, lidar = upstream_inputs(config)
    default = yaml.safe_load((ORIGINAL / "physics" / "floris_default.yaml").read_text(encoding="utf-8"))
    cohort = pd.concat([independent_keys(split) for split in ("train", "validation")], ignore_index=True)
    dates = cohort.timestamp.dt.normalize()
    results, evidence = [], {}
    dev = DEST / "development"
    dev.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for fold, (end, outer_start, outer_end) in FOLDS.items():
            train = cohort.loc[dates.le(end)]
            outer = cohort.loc[dates.between(outer_start, outer_end)]
            assert train.timestamp.max() < outer.timestamp.min() and outer.timestamp.max() < pd.Timestamp("2020-04-29")
            calibrated, record = fit_fold(config, default, train, lidar)
            train = attach_features(calibrated, train, upstream, config["physics"]["batch_size"])
            outer = attach_features(calibrated, outer, upstream, config["physics"]["batch_size"])
            write_csv(train, dev / f"{fold}_fit.csv")
            write_csv(outer, dev / f"{fold}_outer.csv")
            evidence[fold] = {
                **record, "fit_minutes": len(train), "outer_minutes": len(outer),
                "fit_days": train.timestamp.dt.normalize().nunique(),
                "outer_days": outer.timestamp.dt.normalize().nunique(),
            }
            keys = outer[["timestamp", "observed_kw", "floris_kw", "direction_band"]].assign(fold=fold)
            results.append(keys.assign(model="F", prediction_kw=outer.floris_kw))
            for model, prediction in iteration_candidates(train, outer, config):
                if not np.isfinite(prediction).all() or len(prediction) != len(outer):
                    raise ValueError(f"Invalid candidate predictions for {model} in fold {fold}")
                results.append(keys.assign(model=model, prediction_kw=prediction))
            print(f"Fold {fold}: fit {len(train)}, outer {len(outer)}, kb {record['kb']}", flush=True)
    predictions = pd.concat(results, ignore_index=True)
    days, folds, summary = summarize_development(predictions)
    for name, table in [("predictions", predictions), ("daily", days), ("folds", folds), ("candidate_summary", summary)]:
        write_csv(table, dev / f"{name}.csv")
    write_json(dev / "fold_physics.json", evidence)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    explore()
