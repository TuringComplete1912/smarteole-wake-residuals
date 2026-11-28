"""Train and freeze the upstream-informed comparison before opening holdout truth."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from threadpoolctl import threadpool_limits
import yaml

from models.upstream_networks import NETWORKS, build_network
from models.upstream_study import (
    DEST, FOLDS, ORIGINAL, PROCESSED, apply_transfer, attach_features, checked_config,
    fit_fold, fit_scale, independent_keys, read_frame, upstream_inputs,
)
from src.common import ROOT, digest, read_json, write_json
from src.data import FEATURES, history_columns
from src.freeze import verify_hashes
from src.scoring import error_metrics
from src.source_data import match_keys, read_minutes, write_csv


CLASSIC = ("G0", "G1", "G2", "G3", "U2")
MODELS = ("F", *CLASSIC, *NETWORKS)
WAKE_SIGNAL = "wake_scaled_r6_kw"
NEURAL_FEATURES = [*FEATURES, "r6_kw", "floris_upstream_kw", "wake_loss_kw"]
GAIN_FEATURES = [*FEATURES, "floris_upstream_kw", "wake_loss_kw", "r6_kw"]
EPOCH_LIMIT, PATIENCE = 30, 7
ADJUSTMENT = 0.35
PRIOR_PENALTY = 0.10


def fit_prior(frame, signal=WAKE_SIGNAL):
    residual = frame.observed_kw - frame.floris_kw
    default = fit_scale(frame[signal], residual)
    coefficients = {}
    for key, rows in frame.groupby("direction_band"):
        valid = rows.loc[rows[signal].notna()]
        coefficients[int(key)] = (
            fit_scale(valid[signal], valid.observed_kw - valid.floris_kw)
            if valid.timestamp.dt.normalize().nunique() >= 2 else default
        )
    return default, coefficients


def prior_values(prior, frame):
    default, scales = prior
    return frame.direction_band.map(scales).fillna(default).to_numpy()


def fit_classics(frame, config):
    prior = fit_prior(frame)
    residual = frame.observed_kw - frame.floris_kw
    models = {"G0": prior[0], "G1": prior}
    for model, feature, cls in [
        ("G2", WAKE_SIGNAL, Ridge(alpha=1.0)),
        ("G3", "r6_kw", HistGradientBoostingRegressor(
            **{**config["training"]["gbdt"], "loss": "absolute_error"},
        )),
    ]:
        valid = frame.r6_kw.abs().gt(5) & frame[feature].abs().gt(5)
        signal = frame.loc[valid, feature].to_numpy()
        weight = np.square(signal) if model == "G2" else np.abs(signal)
        models[model] = cls.fit(
            frame.loc[valid, GAIN_FEATURES], residual.loc[valid] / signal,
            sample_weight=weight / weight.mean(),
        )
    valid = frame.r6_kw.notna()
    scaler = StandardScaler().fit(frame.loc[valid, NEURAL_FEATURES])
    tree = HistGradientBoostingRegressor(**config["training"]["gbdt"])
    tree.fit(scaler.transform(frame.loc[valid, NEURAL_FEATURES]), residual.loc[valid] / 2050.0)
    models["U2"] = (tree, scaler)
    return models


def predict_classic(name, model, frame):
    baseline = frame.floris_kw.to_numpy()
    valid = frame.r6_kw.notna().to_numpy()
    if name == "G0":
        return apply_transfer(baseline, frame[WAKE_SIGNAL], model)
    if name == "G1":
        return apply_transfer(baseline, frame[WAKE_SIGNAL], prior_values(model, frame))
    if name == "U2":
        tree, scaler = model
        correction = np.zeros(len(frame))
        if valid.any():
            correction[valid] = 2050.0 * tree.predict(scaler.transform(frame.loc[valid, NEURAL_FEATURES]))
        return baseline + correction
    coefficient = np.zeros(len(frame))
    if valid.any():
        coefficient[valid] = model.predict(frame.loc[valid, GAIN_FEATURES])
    return apply_transfer(baseline, frame[WAKE_SIGNAL if name == "G2" else "r6_kw"], coefficient)


def feature_scaler(frame):
    return StandardScaler().fit(frame.loc[frame.r6_kw.notna(), NEURAL_FEATURES])


def tensors(frame, minutes, scaler, prior):
    names = history_columns(8)
    keys = pd.DatetimeIndex(frame[names].to_numpy(dtype="datetime64[us]").ravel())
    ordered = minutes.loc[keys, FEATURES].to_numpy().reshape(len(frame), 8, 3)
    history = (ordered - scaler.mean_[:3]) / scaler.scale_[:3]
    current = scaler.transform(frame[NEURAL_FEATURES].fillna(0.0))
    signal = frame[WAKE_SIGNAL].fillna(0.0).to_numpy() / 2050.0
    return tuple(torch.tensor(item, dtype=torch.float32) for item in (
        current, history, signal, prior_values(prior, frame),
    ))


def signed_correction(network, current, history, signal, prior):
    gain = torch.clamp(prior + ADJUSTMENT * torch.tanh(network(current, history)), 0.0, 1.0)
    return signal * gain


def infer_neural(network, pack, baseline):
    network.eval()
    with torch.inference_mode():
        delta = (2050.0 * signed_correction(network, *pack).numpy().astype(float))
    return baseline.to_numpy() + delta


def optimize(name, seed, train, minutes, scaler, prior, epochs, validation=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    network = build_network(name)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001, weight_decay=0.0001)
    x = tensors(train, minutes, scaler, prior)
    target = torch.as_tensor((train.observed_kw.to_numpy() - train.floris_kw.to_numpy()) / 2050.0, dtype=torch.float32)
    valid_pack = None if validation is None else tensors(validation, minutes, scaler, prior)
    best_epoch, best_mae = 0, np.inf
    curve = []
    for epoch in range(1, epochs + 1):
        network.train()
        order = rng.permutation(len(train))
        loss_sum = 0.0
        for start in range(0, len(train), 256):
            index = order[start:start + 256]
            batch = tuple(row[index] for row in x)
            correction = signed_correction(network, *batch)
            anchor_correction = batch[2] * batch[3]
            loss = nn.functional.l1_loss(correction, target[index]) + PRIOR_PENALTY * nn.functional.l1_loss(correction, anchor_correction)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite gain loss for {name}/{seed}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(index)
        row = {"epoch": epoch, "loss": loss_sum / len(train)}
        if validation is not None:
            vals = infer_neural(network, valid_pack, validation.floris_kw)
            mae = float(np.abs(vals - validation.observed_kw).mean())
            row["inner_mae_kw"] = mae
            if mae < best_mae:
                best_epoch, best_mae = epoch, mae
        curve.append(row)
        if validation is not None and epoch - best_epoch >= PATIENCE:
            break
    return network, best_epoch if validation is not None else epochs, curve


def raw_fitting_data(config):
    before_test = pd.concat([independent_keys("train"), independent_keys("validation")], ignore_index=True)
    upstream, lidar = upstream_inputs(config)
    template = yaml.safe_load((ORIGINAL / "physics" / "floris_default.yaml").read_text(encoding="utf-8"))
    minutes = read_frame(PROCESSED / "minutes.csv").set_index("timestamp")
    return before_test, upstream, lidar, template, minutes


def inner_frames(config, raw, upstream, lidar, template, fit):
    dates = fit.timestamp.dt.normalize()
    ordered = dates.drop_duplicates().sort_values()
    inner_fit_keys = fit.loc[dates.lt(ordered.iloc[-3]), "timestamp"]
    inner_valid_keys = fit.loc[dates.ge(ordered.iloc[-3]), "timestamp"]
    train = raw.loc[raw.timestamp.isin(inner_fit_keys)]
    validation = raw.loc[raw.timestamp.isin(inner_valid_keys)]
    assert train.timestamp.max() < validation.timestamp.min()
    physical, evidence = fit_fold(config, template, train, lidar)
    batch = config["physics"]["batch_size"]
    return attach_features(physical, train, upstream, batch), attach_features(physical, validation, upstream, batch), evidence


def weighted_metrics(tables, group_columns):
    result = []
    for key, rows in tables.groupby([*group_columns, "model", "seed"], sort=False):
        keys = [*group_columns, "model", "seed"]
        baseline = float(np.abs(rows.observed_kw - rows.floris_kw).mean())
        values = error_metrics(rows.observed_kw, rows.prediction_kw, 2050.0)
        result.append({
            **dict(zip(keys, key, strict=True)), "n": len(rows),
            "days": rows.timestamp.dt.normalize().nunique(), "floris_mae_kw": baseline,
            **values, "gain_kw": baseline - values["mae_kw"],
            "gain_pct": 100 * (baseline - values["mae_kw"]) / baseline,
        })
    per_seed = pd.DataFrame(result)
    summary = per_seed.drop(columns="seed").groupby([*group_columns, "model"], sort=False).mean(numeric_only=True).reset_index()
    return per_seed, summary


def predict_matrix(frame, minutes, classics, networks, scaler, prior):
    common = frame[["timestamp", "split", "floris_kw", "r6_kw", "direction_band"]]
    rows = [common.assign(model="F", seed=0, prediction_kw=frame.floris_kw)]
    for group, saved in classics.items():
        rows.append(common.assign(model=group, seed=0, prediction_kw=predict_classic(group, saved, frame)))
    packed = tensors(frame, minutes, scaler, prior)
    for (group, seed), network in networks.items():
        rows.append(common.assign(model=group, seed=seed, prediction_kw=infer_neural(network, packed, frame.floris_kw)))
    predictions = pd.concat(rows, ignore_index=True)
    if "observed_kw" in frame:
        predictions = predictions.merge(frame[["timestamp", "observed_kw"]], on="timestamp", validate="many_to_one")
    return predictions


def check_matrix(table, frame, seeds):
    expected = {(name, 0) for name in ("F", *CLASSIC)} | {(name, seed) for name in NETWORKS for seed in seeds}
    groups = table.groupby(["model", "seed"], sort=False)
    assert set(groups.groups) == expected
    for (name, _), values in groups:
        np.testing.assert_array_equal(values.timestamp, frame.timestamp)
        np.testing.assert_array_equal(values.floris_kw, frame.floris_kw)
        assert np.isfinite(values.prediction_kw).all()
        unsupported = values.r6_kw.isna() if name != "F" else np.ones(len(values), dtype=bool)
        np.testing.assert_array_equal(values.prediction_kw[unsupported], values.floris_kw[unsupported])


def development():
    config = checked_config()
    raw, upstream, lidar, template, minutes = raw_fitting_data(config)
    rows, inner_log, epochs, learning = [], {}, [], []
    directory = DEST / "development"
    for fold in FOLDS:
        fit = read_frame(directory / f"{fold}_fit.csv")
        outer = read_frame(directory / f"{fold}_outer.csv")
        inner_fit, inner_val, evidence = inner_frames(config, raw, upstream, lidar, template, fit)
        inner_log[fold] = {
            **evidence, "inner_fit_minutes": len(inner_fit), "inner_validation_minutes": len(inner_val),
            "inner_fit_last": str(inner_fit.timestamp.max()),
            "inner_validation_first": str(inner_val.timestamp.min()),
        }
        inner_prior, inner_scaler = fit_prior(inner_fit), feature_scaler(inner_fit)
        fold_prior, fold_scaler = fit_prior(fit), feature_scaler(fit)
        models = {}
        for name in NETWORKS:
            _, epoch, curve = optimize(name, 42, inner_fit, minutes, inner_scaler, inner_prior, EPOCH_LIMIT, inner_val)
            network, _, _ = optimize(name, 42, fit, minutes, fold_scaler, fold_prior, epoch)
            models[(name, 42)] = network
            epochs.append({"fold": fold, "model": name, "seed": 42, "epochs": epoch})
            learning.extend({"fold": fold, "model": name, **row} for row in curve)
        matrix = predict_matrix(outer, minutes, fit_classics(fit, config), models, fold_scaler, fold_prior)
        check_matrix(matrix, outer, [42])
        rows.append(matrix.assign(fold=fold))
        print(f"Neural fold {fold}: all {len(MODELS)} groups predicted {len(outer)} outer minutes.", flush=True)
    pan = pd.concat(rows, ignore_index=True)
    seeds, folds = weighted_metrics(pan, ["fold"])
    _, summary = weighted_metrics(pan, [])
    daily = pan.assign(date=pan.timestamp.dt.normalize())
    _, daily_summary = weighted_metrics(daily, ["date"])
    summary = summary.merge(
        daily_summary.groupby("model").gain_kw.mean().rename("day_equal_gain_kw"), on="model", validate="one_to_one",
    )
    summary = summary.merge(
        folds.assign(positive=folds.gain_kw.gt(0)).groupby("model").positive.sum().rename("positive_folds"),
        on="model", validate="one_to_one",
    )
    for name, table in [
        ("revised_predictions", pan), ("revised_folds", folds), ("revised_daily", daily_summary),
        ("revised_summary", summary), ("inner_selected_epochs", pd.DataFrame(epochs)),
        ("inner_learning", pd.DataFrame(learning)),
    ]:
        write_csv(table, directory / f"{name}.csv")
    write_json(directory / "inner_physics.json", inner_log)
    print(summary[["model", "gain_kw", "day_equal_gain_kw", "positive_folds"]].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["development"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.stage == "development":
            development()


if __name__ == "__main__":
    main()
