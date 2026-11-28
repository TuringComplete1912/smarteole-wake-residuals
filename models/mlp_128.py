"""Validation trial of a wider MLP for the signed FLORIS power residual."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import mse_loss
import yaml

from src.common import DEFAULT_CONFIG, ROOT, Run, digest, read_json, write_json
from src.scoring import summarize_scores
from src.source_data import write_csv
from src.training import input_tensors, load_inputs, neural_predict, restore_kw, scaled_targets


class WideResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1)
        )

    def forward(self, current, history=None):
        return self.layers(current).squeeze(-1)


def fit(seed, train, validation, spec, rated_kw):
    torch.manual_seed(seed)
    shuffle = np.random.default_rng(seed)
    model = WideResidualMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    x, _ = input_tensors(train)
    y = torch.as_tensor(
        scaled_targets("R3", train.observed_kw, train.floris_kw, rated_kw), dtype=torch.float32,
    )
    v, _ = input_tensors(validation)
    best_mae = np.inf
    best_epoch = 0
    best_parameters = None
    learning = []
    for epoch in range(1, spec["max_epochs"] + 1):
        model.train()
        order = shuffle.permutation(len(y))
        sum_loss = 0.0
        for start in range(0, len(y), spec["batch_size"]):
            batch = order[start:start + spec["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = mse_loss(model(x[batch]), y[batch])
            loss_value = loss.item()
            if not np.isfinite(loss_value):
                raise ValueError(f"Nonfinite loss for seed {seed} at epoch {epoch}.")
            loss.backward()
            optimizer.step()
            sum_loss += loss_value * len(batch)
        prediction = restore_kw("R3", neural_predict(model, (v,)), validation.floris_kw, rated_kw)
        mae = float(np.abs(prediction - validation.observed_kw).mean())
        if not np.isfinite(mae):
            raise ValueError(f"Nonfinite validation MAE for seed {seed}.")
        learning.append({"seed": seed, "epoch": epoch, "train_scaled_mse": sum_loss / len(y), "validation_mae_kw": mae})
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_parameters = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= spec["patience"]:
            break
    model.load_state_dict(best_parameters)
    return model, best_epoch, learning


def main():
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    spec = cfg["training"]["neural"]
    rated = cfg["physics"]["rated_power_kw"]
    torch.set_num_threads(spec["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    frozen = ROOT / "outputs" / "run-001"
    manifest_path = frozen / "freeze_manifest.json"
    freeze_hash = digest(manifest_path)
    if freeze_hash != read_json(frozen / "stages" / "freeze.json")["evidence"]["freeze_sha256"]:
        raise ValueError("Original run's freeze manifest has changed.")
    from src.freeze import verify_hashes

    verify_hashes(ROOT, read_json(manifest_path)["files_sha256"])
    inputs, scaler = load_inputs(Run(DEFAULT_CONFIG, frozen, cfg), splits=("train", "validation"))
    train, validation = inputs["train"], inputs["validation"]
    if len(train.current) != 3131 or len(validation.current) != 356:
        raise ValueError("The original train and validation cohorts are required.")
    destination = ROOT / "outputs" / "large-mlp-128"
    names = {seed: ROOT / "models" / f"R3_w128_{seed}.pt" for seed in spec["seeds"]}
    if destination.exists() or any(path.exists() for path in names.values()):
        raise ValueError("The width-128 trial already has artifacts.")

    v, _ = input_tensors(validation)
    rows = [validation.keys.assign(
        model="F", seed=0, observed_kw=validation.observed_kw, prediction_kw=validation.floris_kw,
    )]
    curves = []
    selected = []
    with TemporaryDirectory(dir=destination.parent, prefix=".mlp128-") as temporary:
        staged = Path(temporary) / "trial"
        staged.mkdir()
        for seed, destination_path in names.items():
            model, epoch, learning = fit(seed, train, validation, spec, rated)
            if sum(parameter.numel() for parameter in model.parameters()) != 17153:
                raise ValueError("Unexpected parameter count.")
            checkpoint = Path(temporary) / destination_path.name
            torch.save(model.state_dict(), checkpoint)
            reloaded = WideResidualMLP()
            reloaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            residual = neural_predict(reloaded, (v,))
            np.testing.assert_array_equal(residual, neural_predict(model, (v,)))
            prediction = restore_kw("R3", residual, validation.floris_kw, rated)
            rows.append(validation.keys.assign(
                model="R3", seed=seed, observed_kw=validation.observed_kw, prediction_kw=prediction,
            ))
            curves.extend(learning)
            selected.append({"seed": seed, "best_epoch": epoch, "epochs_run": len(learning)})

        predictions = pd.concat(rows, ignore_index=True)
        series, main_scores = summarize_scores(predictions, rated)
        series.loc[series["model"].eq("R3"), "model"] = "R3_w128"
        main_scores.loc[main_scores["model"].eq("R3"), "model"] = "R3_w128"
        predictions.loc[predictions["model"].eq("R3"), "model"] = "R3_w128"
        baseline_mae = float(main_scores.loc[main_scores["model"].eq("F"), "mae_kw"].iloc[0])
        for table in (series, main_scores):
            table["mae_reduction_kw"] = baseline_mae - table["mae_kw"]
            table["mae_reduction_percent"] = 100.0 * table["mae_reduction_kw"] / baseline_mae

        write_csv(predictions, staged / "validation_predictions.csv")
        write_csv(series, staged / "seed_metrics.csv")
        write_csv(main_scores, staged / "validation_summary.csv")
        write_csv(pd.DataFrame(curves), staged / "learning_curves.csv")
        write_csv(pd.DataFrame(selected), staged / "selected_epochs.csv")
        write_json(staged / "trial.json", {
            "based_on_freeze_sha256": freeze_hash,
            "architecture": [3, 128, 128, 1],
            "parameters": 17153,
            "standardization_mean": scaler.mean.tolist(),
            "standardization_scale": scaler.scale.tolist(),
            "training_minutes": len(train.current),
            "validation_minutes": len(validation.current),
            "validation_used_for_early_stopping": True,
        })
        for destination_path in names.values():
            (Path(temporary) / destination_path.name).rename(destination_path)
        staged.rename(destination)
    print(main_scores[["model", "minutes", "mae_kw", "mae_reduction_kw", "mae_reduction_percent"]].to_string(index=False))
    print(series[["model", "seed", "mae_kw", "mae_reduction_kw"]].to_string(index=False))


if __name__ == "__main__":
    main()
