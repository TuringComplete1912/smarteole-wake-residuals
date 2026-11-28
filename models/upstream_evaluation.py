"""Final train/validation/test protocol for the upstream-informed SMARTEOLE study."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
import yaml

from models.upstream_networks import NETWORKS, build_network
from models.upstream_study import (
    DEST, ORIGINAL, attach_features, checked_config, fit_fold, independent_keys, read_frame,
)
from models.upstream_v2 import (
    CLASSIC, EPOCH_LIMIT, MODELS, check_matrix, feature_scaler, fit_classics, fit_prior,
    inner_frames, optimize, predict_classic, predict_matrix, raw_fitting_data, weighted_metrics,
)
from src.common import DEFAULT_CONFIG, ROOT, digest, read_json, write_json
from src.freeze import check_prediction_matrix, verify_hashes
from src.source_data import match_keys, read_minutes, write_csv


FROZEN = DEST / "freeze.json"
BLIND = DEST / "test_predictions_locked.csv"
CHECKPOINTS = ROOT / "models"


def classic_path(name):
    return CHECKPOINTS / f"{name}_upstream_v2.joblib"


def neural_path(name, seed):
    return CHECKPOINTS / f"{name}_upstream_v2_{seed}.pt"


def frozen_calibration():
    text = (ORIGINAL / "physics" / "floris_calibrated.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def prepared_fit(config):
    raw, upstream, lidar, template, minutes = raw_fitting_data(config)
    fit = read_frame(DEST / "development" / "C_fit.csv")
    validation = read_frame(DEST / "development" / "C_outer.csv")
    assert fit.timestamp.equals(independent_keys("train").timestamp)
    assert validation.timestamp.equals(independent_keys("validation").timestamp)
    return raw, upstream, lidar, template, minutes, fit, validation


def prepare():
    config = checked_config()
    if FROZEN.exists() or BLIND.exists():
        raise ValueError("This version has already been prepared. Preserve the frozen run.")
    seeds = config["training"]["neural"]["seeds"]
    summary = pd.read_csv(DEST / "development" / "revised_summary.csv")
    supported = summary.loc[
        summary.model.ne("F") & summary.gain_kw.gt(0) & summary.day_equal_gain_kw.gt(0) & summary.positive_folds.ge(2),
        "model",
    ]
    if len(supported) < 5:
        raise ValueError("Fewer than five candidates passed the pre-test rolling criterion.")

    raw, upstream, lidar, template, minutes, fit, validation = prepared_fit(config)
    keys = independent_keys("test")
    assert len(fit) == 3131 and len(validation) == 356 and len(keys) == 1215
    assert fit.timestamp.max() < validation.timestamp.min() < keys.timestamp.min()
    assert keys.timestamp.min() >= pd.Timestamp("2020-04-29")
    assert "observed_kw" not in keys
    test = attach_features(frozen_calibration(), keys, upstream, config["physics"]["batch_size"])
    old_baseline = read_frame(ORIGINAL / "physics" / "baseline.csv")
    aligned = match_keys(
        test[["timestamp", "split", "floris_kw"]],
        old_baseline.query("split == 'test'"), on=["timestamp", "split"],
    )
    np.testing.assert_allclose(aligned.floris_kw_x, aligned.floris_kw_y, atol=1e-6, rtol=0.0)
    inner_fit, inner_val, inner = inner_frames(config, raw, upstream, lidar, template, fit)
    picked = pd.read_csv(DEST / "development" / "inner_selected_epochs.csv")
    fit_scaler, fit_anchor = feature_scaler(fit), fit_prior(fit)
    inner_scaler, inner_anchor = feature_scaler(inner_fit), fit_prior(inner_fit)
    classics = fit_classics(fit, config)
    networks, outcomes = {}, []
    temp_targets = [classic_path(name) for name in CLASSIC]
    temp_targets += [neural_path(name, seed) for name in NETWORKS for seed in seeds]
    transform = CHECKPOINTS / "upstream_v2_transform.joblib"
    temp_targets.append(transform)
    if any(path.exists() for path in temp_targets):
        raise ValueError("Versioned model files already exist.")
    with TemporaryDirectory(prefix=".prepare-upstream-v2-", dir=DEST) as temporary:
        draft = Path(temporary)
        for name, model in classics.items():
            joblib.dump(model, draft / classic_path(name).name)
            classics[name] = joblib.load(draft / classic_path(name).name)
        for name in NETWORKS:
            for seed in seeds:
                if seed == 42:
                    count = int(picked.query("fold == 'C' and model == @name").epochs.iloc[0])
                else:
                    _, count, _ = optimize(name, seed, inner_fit, minutes, inner_scaler, inner_anchor, EPOCH_LIMIT, inner_val)
                fitted, _, _ = optimize(name, seed, fit, minutes, fit_scaler, fit_anchor, count)
                checkpoint = draft / neural_path(name, seed).name
                torch.save(fitted.state_dict(), checkpoint)
                verified = build_network(name)
                verified.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                for a, b in zip(fitted.parameters(), verified.parameters(), strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                networks[(name, seed)] = verified
                outcomes.append({
                    "model": name, "seed": seed, "epochs": count,
                    "parameters": sum(item.numel() for item in verified.parameters()),
                })
                print(f"Final fit {name}/{seed} ({count} epochs).", flush=True)
        joblib.dump((fit_scaler, fit_anchor), draft / transform.name)
        validation_predictions = predict_matrix(validation, minutes, classics, networks, fit_scaler, fit_anchor)
        held_predictions = predict_matrix(test, minutes, classics, networks, fit_scaler, fit_anchor)
        check_matrix(validation_predictions, validation, seeds)
        check_matrix(held_predictions, test, seeds)
        assert "observed_kw" not in held_predictions
        _, val_summary = weighted_metrics(validation_predictions, [])
        write_csv(val_summary, DEST / "final_validation_summary.csv")
        write_csv(validation_predictions, DEST / "final_validation_predictions.csv")
        write_csv(pd.DataFrame(outcomes), DEST / "final_training_runs.csv")
        write_csv(held_predictions, BLIND)
        for path in temp_targets:
            (draft / path.name).rename(path)

    selected = DEST / "development"
    code = [
        ROOT / "models" / filename for filename in (
            "upstream_study.py", "upstream_networks.py", "upstream_v2.py", "upstream_evaluation.py",
        )
    ]
    frozen_files = [
        *code, DEFAULT_CONFIG, BLIND, *temp_targets,
        selected / "revised_summary.csv", selected / "revised_folds.csv", selected / "revised_predictions.csv",
        selected / "inner_selected_epochs.csv", selected / "inner_physics.json", selected / "fold_physics.json",
        selected / "C_fit.csv", selected / "C_outer.csv",
        DEST / "final_validation_summary.csv", DEST / "final_training_runs.csv",
    ]
    write_json(FROZEN, {
        "original_freeze": digest(ORIGINAL / "freeze_manifest.json"),
        "models": list(MODELS), "seeds": seeds,
        "splits": {"train": len(fit), "validation": len(validation), "test": len(test)},
        "revised_predictions": len(held_predictions), "development_passed": supported.tolist(),
        "scope": "Common SMV5 timestamps with contemporaneous upstream SMV6 observations",
        "comparison": "Positive paired MAE reduction on all original test minutes",
        "fitting": "Only original training dates. Last three effective training dates used for inner stopping.",
        "inner_physics": inner, "test_labels_accessed_during_development": False,
        "missing_upstream_test_minutes": int(test.r6_kw.isna().sum()),
        "files": {path.relative_to(ROOT).as_posix(): digest(path) for path in frozen_files},
    })
    print(val_summary[["model", "mae_kw", "gain_kw"]].round(3).to_string(index=False))
    print(f"Freeze SHA-256: {digest(FROZEN)}", flush=True)


def holdout_labels(config, keys):
    with ZipFile(ROOT / config["dataset"]["archive"]) as zip_file:
        observed = read_minutes(zip_file, "SCADA_1minData.csv", ["active_power_5_avg"])
    observed = observed.rename(columns={"active_power_5_avg": "observed_kw"})
    return match_keys(keys[["timestamp"]], observed.loc[observed.timestamp.isin(keys.timestamp)])


def score_daily(predictions, config):
    daily_input = predictions.assign(date=predictions.timestamp.dt.normalize())
    _, day = weighted_metrics(daily_input, ["date"])
    all_days = daily_input.date.drop_duplicates().sort_values()
    lookup = day.pivot(index="date", columns="model", values="gain_kw").reindex(all_days)
    n = daily_input[["date", "timestamp"]].drop_duplicates().groupby("date").size().reindex(all_days).to_numpy()
    values = lookup.to_numpy()
    indices = np.random.default_rng(config["scoring"]["bootstrap_seed"]).integers(
        0, len(n), size=(config["scoring"]["bootstrap_draws"], len(n)),
    )
    estimates = (values * n[:, None])[indices].sum(axis=1) / n[indices].sum(axis=1)[:, None]
    low, high = np.quantile(estimates, config["scoring"]["descriptive_quantiles"], axis=0)
    interval = pd.DataFrame({
        "model": lookup.columns, "day_equal_gain_kw": values.mean(axis=0),
        "days_improved": np.sum(values > 0.0, axis=0),
        "day_bootstrap_low_kw": low, "day_bootstrap_high_kw": high,
    })
    return day, interval


def audit_isolation(config, keys, labels, blind):
    raw, upstream, lidar, template, _, fit, _ = prepared_fit(config)
    original_train = raw.loc[raw.split.eq("train")]
    replicas = []
    for offset in [0.0, 10.0]:
        copy = match_keys(keys, labels.assign(observed_kw=labels.observed_kw + offset))
        combined = pd.concat([original_train, copy], ignore_index=True)
        fit_keys = combined.loc[combined.split.eq("train")]
        physical, report = fit_fold(config, template, fit_keys, lidar)
        replay_fit = attach_features(physical, fit_keys, upstream, config["physics"]["batch_size"])
        replay_holdout = attach_features(physical, combined.loc[combined.split.eq("test")], upstream, config["physics"]["batch_size"])
        scale = fit_prior(replay_fit)[0]
        estimate = predict_classic("G0", scale, replay_holdout)
        baseline = replay_holdout.floris_kw.to_numpy()
        bias = float((estimate - replay_holdout.observed_kw).mean())
        replicas.append((report["kb"], scale, baseline, estimate, bias))
    base, altered = replicas
    assert base[:2] == altered[:2]
    np.testing.assert_array_equal(base[2], altered[2])
    np.testing.assert_array_equal(base[3], altered[3])
    np.testing.assert_allclose(base[2], blind.query("model == 'F'").prediction_kw, atol=1e-6, rtol=0)
    np.testing.assert_allclose(base[3], blind.query("model == 'G0'").prediction_kw, atol=1e-6, rtol=0)
    np.testing.assert_allclose(altered[4] - base[4], -10.0, atol=1e-9, rtol=0)
    return {
        "fitted_kb": base[0], "fitted_upstream_gain": base[1], "labels_offset_kw": 10.0,
        "bias_change_kw": altered[4] - base[4], "predictions_bitwise_unchanged": True,
    }


def score(approved):
    config = checked_config()
    destination = DEST / "test"
    if destination.exists():
        raise ValueError("Frozen test scores already exist.")
    manifest = read_json(FROZEN)
    checksum = digest(FROZEN)
    if approved != checksum or manifest["original_freeze"] != digest(ORIGINAL / "freeze_manifest.json"):
        raise PermissionError("The supplied checksum does not match the authorized frozen experiment.")
    verify_hashes(ROOT, manifest["files"])
    keys = independent_keys("test")
    blind = read_frame(BLIND)
    frame = match_keys(keys, blind.query("model == 'F'")[["timestamp", "floris_kw"]])
    check_matrix(blind, frame, manifest["seeds"])
    labels = holdout_labels(config, keys)
    assert np.isfinite(labels.observed_kw).all() and labels.observed_kw.ge(0.0).all()
    audit = audit_isolation(config, keys, labels, blind)
    predictions = blind.merge(labels, on="timestamp", validate="many_to_one")
    series, main = weighted_metrics(predictions, [])
    day, interval = score_daily(predictions, config)
    main = main.merge(interval, on="model", validate="one_to_one")
    _, bands = weighted_metrics(predictions, ["direction_band"])
    legacy = read_frame(ORIGINAL / "training" / "test_predictions.csv")
    baseline = read_frame(ORIGINAL / "physics" / "baseline.csv").query("split == 'test'")
    check_prediction_matrix(legacy, keys, baseline, manifest["seeds"])
    _, legacy_table = weighted_metrics(legacy.merge(labels, on="timestamp", validate="many_to_one"), [])
    with TemporaryDirectory(prefix=".upstream-test-", dir=DEST) as temp:
        directory = Path(temp) / "test"
        directory.mkdir()
        for name, table in [
            ("predictions", predictions), ("per_seed_scores", series), ("main_scores", main),
            ("daily_gain", day), ("band_gain", bands), ("legacy_test_scores", legacy_table),
        ]:
            write_csv(table, directory / f"{name}.csv")
        write_json(directory / "leakage_audit.json", audit)
        active = main.model.ne("F")
        write_json(directory / "summary.json", {
            "freeze_sha256": checksum, "test_minutes": len(keys), "test_days": int(main.days.iloc[0]),
            "improved_models": int((active & main.gain_kw.gt(0)).sum()),
            "tested_models": int(active.sum()),
            "day_equal_improved_models": int((active & main.day_equal_gain_kw.gt(0)).sum()),
            "hashes": {path.name: digest(path) for path in sorted(directory.iterdir())},
        })
        directory.rename(destination)
    print(main[["model", "mae_kw", "gain_kw", "gain_pct", "days_improved"]].round(3).to_string(index=False))
    print(legacy_table[["model", "mae_kw", "gain_kw"]].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "score"])
    parser.add_argument("--approved-freeze")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.stage == "prepare":
            prepare()
        else:
            score(args.approved_freeze)


if __name__ == "__main__":
    main()
