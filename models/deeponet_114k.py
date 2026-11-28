"""Validation trial of a wider DeepONet for the signed FLORIS power residual."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import mse_loss
import yaml

from src.common import DEFAULT_CONFIG, ROOT, Run, digest, read_json, write_json
from src.freeze import verify_hashes
from src.scoring import summarize_scores
from src.source_data import write_csv
from src.training import input_tensors, load_inputs, neural_predict, restore_kw, scaled_targets


NAME = "H2_114k"
PARAMETERS = 113921


class WideDeepONet(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Linear(24, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 64),
        )
        self.trunk = nn.Sequential(
            nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 64),
        )
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, current, history):
        return (self.branch(history) * self.trunk(current)).sum(dim=1) + self.bias


def fit(seed, train, validation, spec, rated_kw):
    torch.manual_seed(seed)
    shuffle = np.random.default_rng(seed)
    model = WideDeepONet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    current, history = input_tensors(train)
    val_inputs = input_tensors(validation)
    label = torch.as_tensor(
        scaled_targets("H2", train.observed_kw, train.floris_kw, rated_kw), dtype=torch.float32,
    )
    best_mae, best_epoch, best_state = np.inf, 0, None
    curve = []
    for epoch in range(1, spec["max_epochs"] + 1):
        model.train()
        order = shuffle.permutation(len(label))
        loss_sum = 0.0
        for start in range(0, len(label), spec["batch_size"]):
            batch = order[start:start + spec["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = mse_loss(model(current[batch], history[batch]), label[batch])
            loss_value = loss.item()
            if not np.isfinite(loss_value):
                raise ValueError(f"Nonfinite loss for seed {seed} at epoch {epoch}.")
            loss.backward()
            optimizer.step()
            loss_sum += loss_value * len(batch)
        power = restore_kw("H2", neural_predict(model, val_inputs), validation.floris_kw, rated_kw)
        mae = float(np.abs(power - validation.observed_kw).mean())
        if not np.isfinite(mae):
            raise ValueError(f"Nonfinite validation MAE for seed {seed}.")
        curve.append({
            "seed": seed, "epoch": epoch, "train_scaled_mse": loss_sum / len(label),
            "validation_mae_kw": mae,
        })
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= spec["patience"]:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, curve


def main():
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    spec = config["training"]["neural"]
    rated_kw = config["physics"]["rated_power_kw"]
    torch.set_num_threads(spec["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    frozen = ROOT / "outputs" / "run-001"
    manifest = frozen / "freeze_manifest.json"
    checksum = digest(manifest)
    if checksum != read_json(frozen / "stages" / "freeze.json")["evidence"]["freeze_sha256"]:
        raise ValueError("Original freeze manifest has changed.")
    verify_hashes(ROOT, read_json(manifest)["files_sha256"])
    inputs, scaler = load_inputs(Run(DEFAULT_CONFIG, frozen, config), splits=("train", "validation"))
    train, validation = inputs["train"], inputs["validation"]
    if len(train.current) != 3131 or len(validation.current) != 356:
        raise ValueError("The original train and validation cohorts are required.")

    destination = ROOT / "outputs" / "deeponet-114k"
    checkpoints = {seed: ROOT / "models" / f"{NAME}_{seed}.pt" for seed in spec["seeds"]}
    if destination.exists() or any(path.exists() for path in checkpoints.values()):
        raise ValueError("This trial already has artifacts.")
    val_inputs = input_tensors(validation)
    predictions = [validation.keys.assign(
        model="F", seed=0, observed_kw=validation.observed_kw, prediction_kw=validation.floris_kw,
    )]
    curves, epochs = [], []
    with TemporaryDirectory(dir=destination.parent, prefix=".deeponet114k-") as temporary:
        staging = Path(temporary) / "trial"
        staging.mkdir()
        for seed, checkpoint in checkpoints.items():
            model, best_epoch, learning = fit(seed, train, validation, spec, rated_kw)
            if sum(parameter.numel() for parameter in model.parameters()) != PARAMETERS:
                raise ValueError("Unexpected parameter count.")
            staged_checkpoint = Path(temporary) / checkpoint.name
            torch.save(model.state_dict(), staged_checkpoint)
            reloaded = WideDeepONet()
            reloaded.load_state_dict(torch.load(staged_checkpoint, map_location="cpu", weights_only=True))
            scaled_residual = neural_predict(reloaded, val_inputs)
            np.testing.assert_array_equal(scaled_residual, neural_predict(model, val_inputs))
            power = restore_kw("H2", scaled_residual, validation.floris_kw, rated_kw)
            predictions.append(validation.keys.assign(
                model="H2", seed=seed, observed_kw=validation.observed_kw, prediction_kw=power,
            ))
            curves.extend(learning)
            epochs.append({"seed": seed, "best_epoch": best_epoch, "epochs_run": len(learning)})
            print(f"Seed {seed}: best epoch {best_epoch}, validation MAE {np.abs(power - validation.observed_kw).mean():.4f} kW", flush=True)

        compared = pd.concat(predictions, ignore_index=True)
        series, summary = summarize_scores(compared, rated_kw)
        baseline_mae = float(summary.loc[summary.model.eq("F"), "mae_kw"].iloc[0])
        for table in (compared, series, summary):
            table.loc[table.model.eq("H2"), "model"] = NAME
        for table in (series, summary):
            table["mae_reduction_kw"] = baseline_mae - table["mae_kw"]
            table["mae_reduction_percent"] = 100.0 * table["mae_reduction_kw"] / baseline_mae
        write_csv(compared, staging / "validation_predictions.csv")
        write_csv(series, staging / "seed_metrics.csv")
        write_csv(summary, staging / "validation_summary.csv")
        write_csv(pd.DataFrame(curves), staging / "learning_curves.csv")
        write_csv(pd.DataFrame(epochs), staging / "selected_epochs.csv")
        write_json(staging / "trial.json", {
            "based_on_freeze_sha256": checksum, "parameters": PARAMETERS,
            "branch": [24, 256, 256, 64], "trunk": [3, 128, 128, 64],
            "standardization_mean": scaler.mean.tolist(), "standardization_scale": scaler.scale.tolist(),
            "training_minutes": len(train.current), "validation_minutes": len(validation.current),
            "validation_used_for_early_stopping": True,
        })
        for checkpoint in checkpoints.values():
            (Path(temporary) / checkpoint.name).rename(checkpoint)
        staging.rename(destination)
    print(summary[["model", "minutes", "mae_kw", "mae_reduction_kw", "mae_reduction_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
