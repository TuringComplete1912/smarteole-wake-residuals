"""Rerun train-only calibration and R1 in two isolated label snapshots."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from .common import digest, write_json
from .freeze import recover_published_result, require_scoring_approval
from .physics import calibration_search, predict_baseline, read_cohorts, read_labeled_cohort, with_kb
from .scoring import error_metrics, read_holdout_labels
from .source_data import match_keys, write_csv
from .training import fit_classical, load_inputs, model_power


def replay_r1(run, template, directory, baseline_labels, offset_kw):
    prepared = directory / "data"
    prepared.mkdir(parents=True)
    for name in ("train.csv", "validation.csv", "test.csv", "minutes.csv", "train_labels.csv", "validation_labels.csv"):
        copyfile(run.processed / name, prepared / name)
    write_csv(baseline_labels.assign(observed_kw=baseline_labels["observed_kw"] + offset_kw), prepared / "test_labels.csv")

    physics = run.config["physics"]
    training = run.config["training"]
    cohorts = read_cohorts(prepared)
    train = read_labeled_cohort(prepared, "train", cohorts["train"])
    candidates, selected_kb = calibration_search(template, train, physics)
    common = pd.concat(cohorts.values(), ignore_index=True)
    baseline = common[["timestamp", "split"]].assign(
        floris_kw=predict_baseline(with_kb(template, selected_kb), common, physics["batch_size"]),
    )
    inputs, _ = load_inputs(run, baseline=baseline, processed=prepared)
    rated = physics["rated_power_kw"]
    with threadpool_limits(limits=training["neural"]["cpu_threads"]):
        ridge = fit_classical("R1", inputs["train"], training, rated)
        estimate = model_power("R1", ridge, inputs["test"], rated)
    prediction = inputs["test"].keys.assign(
        prediction_kw=estimate, floris_kw=inputs["test"].floris_kw,
    )
    labels = pd.read_csv(prepared / "test_labels.csv", parse_dates=["timestamp"])
    joined = match_keys(prediction, labels)
    bias = error_metrics(joined["observed_kw"], joined["prediction_kw"], rated)["bias_kw"]
    write_csv(candidates, directory / "kb_candidates.csv")
    write_csv(prediction, directory / "r1_test_predictions.csv")
    return selected_kb, baseline, prediction, bias


def audit_leakage(run):
    checksum, manifest = require_scoring_approval(run)
    target = run.directory / "leakage-audit"
    if target.exists():
        return recover_published_result(target, "leakage_check.json", checksum)
    keys = pd.read_csv(run.processed / "test.csv", parse_dates=["timestamp"])
    labels = read_holdout_labels(run, keys)
    default = run.directory / "physics" / "floris_default.yaml"
    template = yaml.safe_load(default.read_text(encoding="utf-8"))
    offset = run.config["scoring"]["leakage_offset_kw"]
    tolerance = run.config["scoring"]["leakage_bias_tolerance_kw"]

    with TemporaryDirectory(prefix=".leakage-", dir=run.directory) as temporary:
        output = Path(temporary) / "leakage-audit"
        kb, baseline, predictions, bias = replay_r1(run, template, output / "control", labels, 0.0)
        altered_kb, altered_baseline, altered_predictions, altered_bias = replay_r1(
            run, template, output / "shifted", labels, offset,
        )
        if kb != altered_kb or kb != manifest["selected_kb"]:
            raise ValueError("The test-label perturbation did not preserve the frozen kb.")
        np.testing.assert_array_equal(baseline["timestamp"], altered_baseline["timestamp"])
        np.testing.assert_array_equal(baseline["floris_kw"], altered_baseline["floris_kw"])
        np.testing.assert_array_equal(predictions["timestamp"], altered_predictions["timestamp"])
        np.testing.assert_array_equal(predictions["prediction_kw"], altered_predictions["prediction_kw"])
        official = pd.read_csv(run.directory / "training" / "test_predictions.csv", parse_dates=["timestamp"])
        official = official.loc[official["model"].eq("R1"), ["timestamp", "prediction_kw"]]
        official = match_keys(predictions[["timestamp"]], official)
        np.testing.assert_allclose(predictions["prediction_kw"], official["prediction_kw"], atol=tolerance, rtol=0.0)
        difference = altered_bias - bias
        if not np.isclose(difference, -offset, atol=tolerance, rtol=0.0):
            raise ValueError(f"Bias changed by {difference} kW instead of {-offset} kW.")
        evidence = {
            "passed": True, "freeze_sha256": checksum, "test_minutes": len(keys),
            "applied_test_label_offset_kw": offset, "bias_change_kw": difference,
            "baseline_and_r1_unchanged": True, "r1_matches_frozen_prediction": True,
            "files_sha256": {
                path.relative_to(output).as_posix(): digest(path)
                for path in sorted(output.rglob("*.csv"))
            },
        }
        write_json(output / "leakage_check.json", evidence)
        output.rename(target)
    return evidence
