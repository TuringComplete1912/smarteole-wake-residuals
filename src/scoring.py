"""Score the frozen common holdout and produce source tables for the course exhibits."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .common import ROOT, digest, write_json
from .freeze import check_prediction_matrix, recover_published_result, require_scoring_approval
from .models import GROUPS
from .source_data import match_keys, read_minutes, write_csv


COMPARISONS = (
    ("D1", "R1"), ("D2", "R2"), ("D3", "R3"),
    ("F", "R1"), ("F", "R2"), ("F", "R3"), ("F", "H1"), ("F", "H2"), ("F", "H3"),
    ("R3", "H1"), ("H1", "H2"), ("H2", "H3"), ("H1", "H3"),
)


def error_metrics(observed, prediction, rated_kw):
    truth = np.asarray(observed, dtype=np.float64)
    estimate = np.asarray(prediction, dtype=np.float64)
    if truth.ndim != 1 or truth.shape != estimate.shape or not len(truth):
        raise ValueError("Scoring requires nonempty, one-dimensional matched power arrays.")
    error = estimate - truth
    if not np.isfinite(error).all():
        raise ValueError("Power errors must be finite.")
    absolute = np.abs(error)
    return {
        "mae_kw": float(absolute.mean()),
        "rmse_kw": float(np.sqrt(np.square(error).mean())),
        "bias_kw": float(error.mean()),
        "net_energy_error_kwh": float(error.sum() / 60.0),
        "absolute_energy_error_kwh": float(absolute.sum() / 60.0),
        "negative_prediction_fraction": float((estimate < 0.0).mean()),
        "above_rated_prediction_fraction": float((estimate > rated_kw).mean()),
    }


def summarize_scores(predictions, rated_kw):
    rows = []
    for (group, seed), values in predictions.groupby(["model", "seed"], sort=False):
        rows.append({
            "model": group, "seed": int(seed), "minutes": len(values),
            "dates": int(values["timestamp"].dt.normalize().nunique()),
            **error_metrics(values["observed_kw"], values["prediction_kw"], rated_kw),
        })
    series = pd.DataFrame(rows)
    groups = series.groupby("model", sort=False)
    coverage = groups[["minutes", "dates"]]
    if not coverage.nunique().eq(1).all().all():
        raise ValueError("Seeds for one model have different scoring support.")
    metrics = groups[series.columns.difference(["model", "seed", "minutes", "dates"], sort=False)].mean()
    main = coverage.first().join(groups.size().rename("series")).join(metrics)
    return series, main.reindex([group for group in GROUPS if group in main.index]).reset_index()


def paired_day_delta(day_absolute_error_differences, counts, draws):
    return day_absolute_error_differences[draws].sum(axis=1) / counts[draws].sum(axis=1)


def paired_comparisons(predictions, scoring_config):
    axes = predictions[["timestamp", "model"]].assign(
        loss=(predictions["prediction_kw"] - predictions["observed_kw"]).abs(),
    )
    losses = axes.groupby(["timestamp", "model"])["loss"].mean().unstack()
    days = losses.index.normalize()
    daily = losses.groupby(days).sum()
    counts = losses.groupby(days).size().to_numpy()
    draws = np.random.default_rng(scoring_config["bootstrap_seed"]).integers(
        0, len(daily), size=(scoring_config["bootstrap_draws"], len(daily)),
    )
    lower, upper = scoring_config["descriptive_quantiles"]
    summaries = []
    daily_records = []
    for before, after in COMPARISONS:
        difference = (daily[before] - daily[after]).to_numpy()
        deltas = paired_day_delta(difference, counts, draws)
        low, high = np.quantile(deltas, [lower, upper])
        summaries.append({
            "before": before, "after": after, "minutes": int(counts.sum()), "dates": len(daily),
            "mae_improvement_kw": float(difference.sum() / counts.sum()),
            "description_low_kw": float(low), "description_high_kw": float(high),
            "days_improved": int((difference > 0.0).sum()),
        })
        daily_records.append(pd.DataFrame({
            "date": daily.index.strftime("%Y-%m-%d"),
            "before": before, "after": after, "minutes": counts,
            "before_mae_kw": daily[before].to_numpy() / counts,
            "after_mae_kw": daily[after].to_numpy() / counts,
            "mae_improvement_kw": difference / counts,
        }))
    return pd.DataFrame(summaries), pd.concat(daily_records, ignore_index=True)


def read_holdout_labels(run, keys):
    dataset = run.config["dataset"]
    target = f"active_power_{dataset['downstream']}_avg"
    with ZipFile(ROOT / dataset["archive"]) as bundle:
        power = read_minutes(bundle, "SCADA_1minData.csv", [target]).rename(columns={target: "observed_kw"})
    accepted = power.loc[power["timestamp"].isin(keys["timestamp"])]
    labels = match_keys(keys[["timestamp"]], accepted)
    if not (np.isfinite(labels["observed_kw"]) & labels["observed_kw"].ge(0.0)).all():
        raise ValueError("A frozen test key no longer has an eligible power label.")
    return labels


def score(run):
    checksum, manifest = require_scoring_approval(run)
    audit = run.require("audit-leakage")["evidence"]
    published_audit = recover_published_result(run.directory / "leakage-audit", "leakage_check.json", checksum)
    if audit != published_audit or not audit["passed"]:
        raise ValueError("The approved version must pass its leakage audit before scoring.")
    destination = run.directory / "score"
    if destination.exists():
        return recover_published_result(destination, "score_summary.json", checksum)
    keys = pd.read_csv(run.processed / "test.csv", parse_dates=["timestamp"])
    baseline = pd.read_csv(run.directory / "physics" / "baseline.csv", parse_dates=["timestamp"])
    predictions = pd.read_csv(run.directory / "training" / "test_predictions.csv", parse_dates=["timestamp"])
    check_prediction_matrix(
        predictions, keys, baseline.loc[baseline["split"].eq("test")], run.config["training"]["neural"]["seeds"],
    )
    labels = read_holdout_labels(run, keys)
    metadata = match_keys(keys[["timestamp", "wind_speed_ms", "wind_from_deg", "relative_wind_deg", "direction_band"]], labels)
    predictions = predictions.merge(metadata, on="timestamp", validate="many_to_one")
    rated = run.config["physics"]["rated_power_kw"]
    series, main = summarize_scores(predictions, rated)
    comparisons, daily = paired_comparisons(predictions, run.config["scoring"])
    band_metrics = []
    for number, values in predictions.groupby("direction_band", sort=True):
        _, summary = summarize_scores(values, rated)
        band_metrics.append(summary.assign(
            direction_band=int(number), wind_min_ms=values["wind_speed_ms"].min(),
            wind_max_ms=values["wind_speed_ms"].max(),
        ))
    with TemporaryDirectory(prefix=".scoring-", dir=run.directory) as temporary:
        output = Path(temporary) / "score"
        output.mkdir()
        for name, table in {
            "test_scored_predictions.csv": predictions, "test_series_scores.csv": series,
            "test_main_scores.csv": main, "paired_comparisons.csv": comparisons,
            "daily_comparisons.csv": daily, "direction_band_scores.csv": pd.concat(band_metrics, ignore_index=True),
        }.items():
            write_csv(table, output / name)
        evidence = {
            "freeze_sha256": checksum, "minutes": len(keys), "dates": manifest["test_dates"],
            "predictions": len(predictions), "model_groups": len(main),
            "bootstrap_draws": run.config["scoring"]["bootstrap_draws"],
            "files_sha256": {path.name: digest(path) for path in sorted(output.iterdir())},
        }
        write_json(output / "score_summary.json", evidence)
        output.rename(destination)
    return evidence
