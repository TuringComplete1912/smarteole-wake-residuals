"""Verify and seal the artifacts needed for the first formal test score."""

import numpy as np
import pandas as pd
import yaml

from .common import ROOT, digest, read_json, write_json
from .environment import archive_integrity
from .models import GROUPS, seeds_for
from .physics import GCH, TURBINE_TEMPLATE, build_floris, local_layout, with_kb
from .source_data import match_keys


PREDICTION_COLUMNS = {"timestamp", "split", "model", "seed", "floris_kw", "prediction_kw"}


def check_prediction_matrix(predictions, keys, baseline, seeds):
    if set(predictions.columns) != PREDICTION_COLUMNS or not predictions["split"].eq("test").all():
        raise ValueError("Predictions must have the exact, label-free test prediction schema.")
    if not np.isfinite(predictions[["prediction_kw", "floris_kw"]]).all().all():
        raise ValueError("Nonfinite test predictions or FLORIS power.")
    if predictions.duplicated(["timestamp", "model", "seed"]).any():
        raise ValueError("Duplicate prediction timestamp, model and seed.")
    aligned = match_keys(keys[["timestamp", "split"]], baseline, on=["timestamp", "split"])
    expected = {(group, seed) for group in GROUPS for seed in seeds_for(group, seeds)}
    groups = predictions.groupby(["model", "seed"], sort=False)
    if set(groups.groups) != expected:
        raise ValueError("The test prediction matrix does not contain each locked model and seed.")
    expected_timestamps = aligned["timestamp"].reset_index(drop=True)
    expected_baseline = aligned["floris_kw"].to_numpy()
    for (group, seed), rows in groups:
        if not rows["timestamp"].reset_index(drop=True).equals(expected_timestamps):
            raise ValueError(f"{group}/{seed} has a different timestamp sequence.")
        if not np.array_equal(rows["floris_kw"], expected_baseline):
            raise ValueError(f"{group}/{seed} has FLORIS power different from the frozen baseline.")
        if group == "F" and not np.array_equal(rows["prediction_kw"], expected_baseline):
            raise ValueError("The F row differs from the calibrated FLORIS baseline.")
    return len(expected)


def verify_hashes(directory, files):
    for relative, checksum in files.items():
        path = directory / relative
        if not path.is_file() or digest(path) != checksum:
            raise ValueError(f"Missing or modified artifact: {path.relative_to(ROOT)}")


def recover_published_result(directory, summary_name, freeze_checksum):
    evidence = read_json(directory / summary_name)
    if evidence["freeze_sha256"] != freeze_checksum or not evidence["files_sha256"]:
        raise ValueError(f"Published {directory.name} does not match this freeze.")
    verify_hashes(directory, evidence["files_sha256"])
    return evidence


def require_scoring_approval(run):
    if not run.approval:
        raise PermissionError("Formal test access requires --approve-test with the user-approved freeze SHA-256.")
    gate = run.require("freeze")["evidence"]
    path = run.directory / "freeze_manifest.json"
    current = digest(path)
    if run.approval != current or gate["freeze_sha256"] != current:
        raise PermissionError("The approval does not match the frozen manifest.")
    manifest = read_json(path)
    if manifest["run"] != run.directory.name:
        raise PermissionError("The approval is for a different run.")
    if manifest["config_path"] != run.config_path.relative_to(ROOT).as_posix():
        raise PermissionError("The approval is for a different configuration path.")
    verify_hashes(ROOT, manifest["files_sha256"])
    return current, manifest


def freeze(run):
    preparation = run.require("prepare")["evidence"]
    if archive_integrity(run.config["dataset"]) != preparation["raw_dataset"]:
        raise ValueError("Raw dataset integrity differs from the accepted preparation.")
    physical = run.require("calibrate")["evidence"]
    smoke = run.require("physics-smoke")["evidence"]
    training = run.require("train")["evidence"]
    environment = run.require("check-env")["evidence"]
    verify_hashes(run.processed, preparation["files_sha256"])
    verify_hashes(run.directory / "physics", physical["files_sha256"])
    verify_hashes(run.directory / "training", training["files_sha256"])
    verify_hashes(ROOT, environment["lock_sha256"])
    verify_hashes(GCH.parent, {GCH.name: smoke["template_sha256"]})
    verify_hashes(TURBINE_TEMPLATE.parent, {TURBINE_TEMPLATE.name: smoke["turbine_template_sha256"]})
    layout = local_layout(pd.read_csv(run.processed / "coordinates.csv"), run.config["dataset"])
    turbine_curve = pd.read_csv(run.processed / "power_curve.csv")
    built = build_floris(layout, turbine_curve, run.config)
    for name, expected in {
        "floris_default.yaml": built,
        "floris_calibrated.yaml": with_kb(built, physical["selected_kb"]),
    }.items():
        saved = yaml.safe_load((run.directory / "physics" / name).read_text(encoding="utf-8"))
        if saved != expected:
            raise ValueError(f"{name} differs from the verified GCH and turbine curve.")
    keys = pd.read_csv(run.processed / "test.csv", parse_dates=["timestamp"])
    baseline = pd.read_csv(run.directory / "physics" / "baseline.csv", parse_dates=["timestamp"])
    predictions = pd.read_csv(run.directory / "training" / "test_predictions.csv", parse_dates=["timestamp"])
    series = check_prediction_matrix(
        predictions, keys, baseline.loc[baseline["split"].eq("test")], run.config["training"]["neural"]["seeds"],
    )

    paths = {
        run.config_path,
        ROOT / run.config["dataset"]["archive"],
        ROOT / "docs" / "source_inventory.json",
        ROOT / "reproduce.ps1",
        TURBINE_TEMPLATE,
        run.directory / "environment.json",
        *[ROOT / key for key in environment["lock_sha256"]],
        *(ROOT / "src").glob("*.py"),
        *(ROOT / "tests").glob("*.py"),
        *(ROOT / "configs" / "floris").glob("*.yaml"),
        *run.processed.glob("*.csv"),
        *run.processed.glob("*.json"),
        *(run.directory / "physics").glob("*"),
        *(run.directory / "training").rglob("*"),
        *(run.directory / "stages").glob("*.json"),
    }
    manifest = {
        "run": run.directory.name,
        "config_path": run.config_path.relative_to(ROOT).as_posix(),
        "cohort_counts": preparation["splits"],
        "test_angle_bands": pd.read_csv(run.processed / "test_band_coverage.csv").to_dict(orient="records"),
        "selected_kb": physical["selected_kb"],
        "baseline_train_mae_kw": physical["selected_train_mae_kw"],
        "test_minutes": len(keys),
        "test_dates": int(keys["timestamp"].dt.normalize().nunique()),
        "model_seed_series": series,
        "test_prediction_rows": len(predictions),
        "scoring_status": "waiting for user approval",
        "files_sha256": {
            path.relative_to(ROOT).as_posix(): digest(path)
            for path in sorted(paths) if path.is_file()
        },
    }
    path = run.directory / "freeze_manifest.json"
    write_json(path, manifest)
    checksum = digest(path)

    summary = [
        "# 首次正式测试前验收",
        "",
        "| 切分 | 输入窗口 | 负功率剔除 | 共同分钟 | 日期 |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {row['split']} | {row['window']:,} | {row['label_negative']:,} | "
            f"{row['accepted']:,} | {row['accepted_dates']} |"
            for row in preparation["splits"]
        ],
        "",
        "8 m/s 无尾流双机均为 767 kW。几何反转交换受尾流机组，正负偏航使侧向亏损换边。",
        f"七点训练集校准选中 kb={physical['selected_kb']:.3f}，训练 MAE 为 {physical['selected_train_mae_kw']:.3f} kW。",
        f"{series} 条模型与种子序列在 {len(keys):,} 个测试时刻逐键一致，共 {len(predictions):,} 行未评分预测。",
        "",
        f"冻结清单 SHA-256 为 {checksum}。",
        "用户批准此冻结版本后，依次执行真实标签 +10 kW 隔离检查与首次正式评分。",
    ]
    (run.directory / "freeze_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return {
        "freeze_sha256": checksum,
        "file_count": len(manifest["files_sha256"]),
        "test_minutes": len(keys),
        "test_dates": manifest["test_dates"],
        "model_seed_series": series,
        "test_prediction_rows": len(predictions),
        "awaiting_scoring_approval": True,
    }
