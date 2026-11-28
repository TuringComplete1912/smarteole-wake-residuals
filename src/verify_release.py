"""Verify release hashes and optionally reproduce results on CPU."""

import argparse
from pathlib import PurePosixPath

from src.common import ROOT, digest, read_json


V1 = "outputs/run-001/freeze_manifest.json"
V2 = "outputs/upstream-v2/freeze.json"
SCORES = "outputs/upstream-v2/test"
V1_MODELS = "outputs/run-001/training/models/"
V1_STATS = "outputs/run-001/training/standardization.json"
EXAMPLES = ROOT / "examples"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hash(relative, expected, size=None):
    path = PurePosixPath(relative)
    require(not path.is_absolute() and ".." not in path.parts, f"Invalid manifest path: {relative}")
    target = ROOT / path
    require(target.is_file() and target.resolve().is_relative_to(ROOT), f"Missing release file: {relative}")
    require(size is None or target.stat().st_size == size, f"Size mismatch: {relative}")
    require(digest(target) == expected, f"SHA-256 mismatch: {relative}")


def original_location(path):
    if path.startswith(V1_MODELS):
        return "models/" + path.removeprefix(V1_MODELS)
    if path == V1_STATS:
        return "models/standardization.json"
    return path


def verify_hashes():
    release = read_json(ROOT / "release_manifest.json")
    files = release["files"]
    for path, record in files.items():
        check_hash(path, record["sha256"], record["bytes"])

    old = read_json(ROOT / V1)["files_sha256"]
    omitted = []
    for path, checksum in old.items():
        published = original_location(path)
        if published in files:
            require(files[published]["sha256"] == checksum, f"Original freeze mismatch: {path}")
        else:
            omitted.append(path)
    require(sorted(omitted) == release["original_freeze_paths_not_packaged"], "Unexpected original freeze omissions.")

    new = read_json(ROOT / V2)
    score = read_json(ROOT / SCORES / "summary.json")
    require(new["original_freeze"] == digest(ROOT / V1), "The original freeze reference is invalid.")
    require(score["freeze_sha256"] == digest(ROOT / V2), "The score does not match the final freeze.")
    for path, checksum in new["files"].items():
        check_hash(path, checksum)
    for name, checksum in score["hashes"].items():
        check_hash(f"{SCORES}/{name}", checksum)

    weights = [path for path in files if path.startswith("models/") and path.endswith((".pt", ".joblib"))]
    print(f"Hashes OK: {len(files)} files including {len(weights)} serialized model artifacts.")
    print(f"Final freeze: {len(new['files'])} inputs and {len(score['hashes'])} scoring outputs verified.")
    print(f"Original freeze: {len(old) - len(omitted)}/{len(old)} paths verified against this release.")


def verify_inference():
    import numpy as np
    import pandas as pd

    from src.predict import predict

    def read_predictions(relative):
        return pd.read_csv(ROOT / relative, parse_dates=["timestamp"])

    def compare(label, actual, expected):
        keys = ["timestamp", "split", "model", "seed"]
        matched = actual.merge(expected, on=keys, how="left", validate="one_to_one", suffixes=("", "_ref"))
        delta = matched.prediction_kw - matched.prediction_kw_ref
        np.testing.assert_allclose(delta, 0, atol=1e-3, rtol=0)
        if "floris_kw_ref" in matched:
            np.testing.assert_allclose(matched.floris_kw, matched.floris_kw_ref, atol=1e-6, rtol=0)
        print(f"{label}: {len(matched)} rows matched; max |difference| = {delta.abs().max():.8f} kW.")

    def predict_examples(variant):
        return predict(EXAMPLES / "minutes.csv", EXAMPLES / "targets.csv", variant)

    scored = read_predictions(f"{SCORES}/predictions.csv")
    final = predict_examples("upstream-v2")
    compare("Upstream v2 test", final.query("split == 'test'"), scored)
    validation = read_predictions("outputs/upstream-v2/final_validation_predictions.csv")
    compare("Upstream v2 validation", final.query("split == 'validation'"), validation)
    fallback_times = scored.loc[scored.model.eq("F") & scored.r6_kw.isna(), "timestamp"]
    fallback = final.loc[final.timestamp.isin(fallback_times)]
    require(fallback.timestamp.nunique() == 3 and len(fallback) == 3 * 18, "Fallback fixture is incomplete.")
    np.testing.assert_array_equal(fallback.prediction_kw, fallback.floris_kw)
    print("Upstream v2: all models returned FLORIS for three missing-SMV6 minutes.")

    original = predict_examples("original")
    original_expected = read_predictions("outputs/run-001/training/test_predictions.csv")
    compare("Original test", original.query("split == 'test'"), original_expected)
    wide = predict_examples("widened").query("split == 'validation'")
    for group, folder in {"R3_w128": "large-mlp-128", "H2_114k": "deeponet-114k"}.items():
        expected = read_predictions(f"outputs/{folder}/validation_predictions.csv")
        compare(f"{group} validation", wide.loc[wide.model.isin(["F", group])], expected)


def verify_scores():
    import numpy as np
    import pandas as pd

    scores_dir = ROOT / SCORES
    table = pd.read_csv(scores_dir / "predictions.csv")
    keys = ["timestamp", "model", "seed"]
    by_time = table.groupby("timestamp")
    require(not table.duplicated(keys).any(), "Duplicate formal predictions.")
    require(len(by_time) == 1215 and by_time.size().eq(18).all(), "Unexpected holdout coverage.")
    require(by_time.observed_kw.nunique().eq(1).all(), "Inconsistent SMV5 observations.")
    require(by_time.floris_kw.nunique().eq(1).all(), "Inconsistent FLORIS baseline.")
    errors = table.assign(error=table.prediction_kw - table.observed_kw)
    errors["absolute"] = errors.error.abs()
    errors["squared"] = errors.error.pow(2)
    per_seed = errors.groupby(["model", "seed"]).agg(
        mae_kw=("absolute", "mean"), rmse_kw=("squared", "mean"), bias_kw=("error", "mean"),
        net_energy_error_kwh=("error", "sum"), absolute_energy_error_kwh=("absolute", "sum"),
    )
    per_seed["rmse_kw"] = np.sqrt(per_seed.rmse_kw)
    per_seed[["net_energy_error_kwh", "absolute_energy_error_kwh"]] /= 60
    summary = per_seed.groupby("model").mean()
    summary["gain_kw"] = summary.loc["F", "mae_kw"] - summary.mae_kw
    summary["gain_pct"] = 100 * summary.gain_kw / summary.loc["F", "mae_kw"]
    reported = pd.read_csv(scores_dir / "main_scores.csv").set_index("model")
    require(set(summary.index) == set(reported.index) and len(summary) == 10, "Unexpected scored models.")
    np.testing.assert_allclose(summary, reported.loc[summary.index, summary.columns], atol=1e-9, rtol=0)
    print(f"Holdout scores: 10 models verified (F {summary.loc['F', 'mae_kw']:.2f}, "
          f"U2 {summary.loc['U2', 'mae_kw']:.2f} kW MAE; {summary.loc['U2', 'gain_pct']:.2f}% reduction).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also run CPU inference and independently recalculate scores")
    args = parser.parse_args()
    verify_hashes()
    if args.full:
        verify_inference()
        verify_scores()


if __name__ == "__main__":
    main()
