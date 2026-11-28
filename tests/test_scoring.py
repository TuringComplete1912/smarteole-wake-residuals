from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def test_metrics_have_the_correct_error_sign_and_one_minute_energy():
    from src.scoring import error_metrics

    result = error_metrics([10.0, 20.0], [8.0, 21.0], 2050.0)
    assert result["mae_kw"] == 1.5
    assert result["rmse_kw"] == pytest.approx(np.sqrt(2.5))
    assert result["bias_kw"] == -0.5
    assert result["net_energy_error_kwh"] == pytest.approx(-1 / 60)
    assert result["absolute_energy_error_kwh"] == pytest.approx(3 / 60)


def test_neural_mae_averages_each_seed_metric():
    from src.scoring import summarize_scores

    scores = pd.DataFrame({
        "timestamp": [pd.Timestamp("2020-04-29")] * 3,
        "model": ["H3", "H3", "H3"],
        "seed": [17, 42, 2026],
        "observed_kw": [10.0, 10.0, 10.0],
        "prediction_kw": [8.0, 10.0, 12.0],
    })
    series, main = summarize_scores(scores, 2050.0)
    assert series["mae_kw"].tolist() == [2.0, 0.0, 2.0]
    assert main.iloc[0]["mae_kw"] == pytest.approx(4 / 3)
    assert main.iloc[0]["minutes"] == 1


def test_paired_day_resamples_preserve_minute_weights_and_multiplicity():
    from src.scoring import paired_day_delta

    day_absolute_error_differences = np.array([2.0, 8.0])
    counts = np.array([2, 1])
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    assert paired_day_delta(day_absolute_error_differences, counts, draws) == pytest.approx([1.0, 10 / 3, 8.0])


def test_scoring_approval_fails_before_any_test_artifact_is_loaded():
    from src.freeze import require_scoring_approval

    with pytest.raises(PermissionError, match="approve-test"):
        require_scoring_approval(SimpleNamespace(approval=None))


def test_prediction_matrix_rejects_an_extra_or_missing_test_key():
    from src.freeze import check_prediction_matrix
    from src.models import GROUPS, seeds_for

    keys = pd.Series(pd.date_range("2020-04-29", periods=2, freq="min"), name="timestamp")
    cohorts = pd.DataFrame({"timestamp": keys, "split": "test"})
    baseline = cohorts.assign(floris_kw=[100.0, 100.0])
    rows = pd.concat(
        [baseline.assign(model=group, seed=seed, prediction_kw=100.0)
         for group in GROUPS for seed in seeds_for(group, [17, 42, 2026])], ignore_index=True,
    )
    assert check_prediction_matrix(rows, cohorts, baseline, [17, 42, 2026]) == 20
    rows.loc[0, "timestamp"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="timestamp"):
        check_prediction_matrix(rows, cohorts, baseline, [17, 42, 2026])


def test_freeze_detects_raw_archive_mutation_before_sealing(tmp_path):
    from src.common import digest
    from src.freeze import freeze

    archive = tmp_path / "source.zip"
    archive.write_bytes(b"official")
    original = {"bytes": archive.stat().st_size, "sha256": digest(archive), "md5": digest(archive, "md5")}
    archive.write_bytes(b"modified")
    run = SimpleNamespace(
        config={"dataset": {"archive": str(archive), **original}},
        require=lambda stage: {"evidence": {"raw_dataset": original, "files_sha256": {}}},
    )
    with pytest.raises(ValueError, match="dataset integrity"):
        freeze(run)


def test_copied_manifest_cannot_authorize_a_different_run(tmp_path):
    from src.common import digest, write_json
    from src.freeze import require_scoring_approval

    duplicate = tmp_path / "renamed"
    manifest = duplicate / "freeze_manifest.json"
    write_json(manifest, {"run": "original", "files_sha256": {}})
    checksum = digest(manifest)
    run = SimpleNamespace(
        directory=duplicate, approval=checksum,
        require=lambda stage: {"evidence": {"freeze_sha256": checksum}},
    )
    with pytest.raises(PermissionError, match="run"):
        require_scoring_approval(run)


def test_published_outputs_are_recoverable_only_while_their_hashes_match(tmp_path):
    from src.common import digest, write_json
    from src.freeze import recover_published_result

    result = tmp_path / "summary.csv"
    result.write_text("model,mae_kw\nF,100\n", encoding="utf-8")
    evidence = {"freeze_sha256": "accepted", "files_sha256": {result.name: digest(result)}}
    write_json(tmp_path / "score_summary.json", evidence)
    assert recover_published_result(tmp_path, "score_summary.json", "accepted") == evidence
    result.write_text("model,mae_kw\nF,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="modified artifact"):
        recover_published_result(tmp_path, "score_summary.json", "accepted")
