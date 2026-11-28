"""Train and verify the ten locked arms without using test-period power labels."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch
from torch.nn.functional import mse_loss

from .common import digest, write_json
from .data import FEATURES, history_columns
from .models import GROUPS, NEURAL_GROUPS, build_network, seeds_for
from .physics import SPLITS, read_cohorts, read_labeled_cohort
from .source_data import match_keys, write_csv


@dataclass(frozen=True)
class Standardization:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, training_current):
        mean = training_current.mean(axis=0)
        scale = training_current.std(axis=0, ddof=0)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Training feature statistics are not finite and non-degenerate.")
        return cls(mean, scale)

    def apply(self, features):
        return (features - self.mean) / self.scale


@dataclass(frozen=True)
class Inputs:
    keys: pd.DataFrame
    current: np.ndarray
    history: np.ndarray
    floris_kw: np.ndarray
    observed_kw: np.ndarray | None


def load_inputs(run, splits=SPLITS, baseline=None, processed=None):
    processed = run.processed if processed is None else processed
    baseline = pd.read_csv(
        run.directory / "physics" / "baseline.csv", parse_dates=["timestamp"]
    ) if baseline is None else baseline
    frames = read_cohorts(processed, splits)
    current = frames["train"][FEATURES].to_numpy(dtype=np.float64)
    scaler = Standardization.fit(current)
    minute_table = pd.read_csv(
        processed / "minutes.csv", usecols=["timestamp", *FEATURES], parse_dates=["timestamp"],
    ).set_index("timestamp")
    if not minute_table.index.is_unique:
        raise ValueError("Duplicate minute features.")

    past_columns = history_columns(run.config["sampling"]["history_minutes"])
    inputs = {}
    for split, keys in frames.items():
        with_baseline = match_keys(keys, baseline.loc[baseline["split"].eq(split)], on=["timestamp", "split"])
        power = None
        if split != "test":
            labeled = read_labeled_cohort(processed, split, with_baseline)
            power = labeled["observed_kw"].to_numpy(dtype=np.float64)
        history_keys = pd.DatetimeIndex(keys[past_columns].to_numpy(dtype="datetime64[us]").ravel())
        history = minute_table.loc[history_keys, FEATURES].to_numpy(dtype=np.float64)
        history = history.reshape(len(keys), len(past_columns), len(FEATURES))
        current = keys[FEATURES].to_numpy(dtype=np.float64)
        floris_kw = with_baseline["floris_kw"].to_numpy(dtype=np.float64)
        if not all(np.isfinite(array).all() for array in (current, history, floris_kw)):
            raise ValueError(f"{split} has nonfinite input or baseline values.")
        inputs[split] = Inputs(
            keys[["timestamp", "split"]], scaler.apply(current), scaler.apply(history), floris_kw, power,
        )
    return inputs, scaler


def scaled_targets(group, observed_kw, floris_kw, rated_kw):
    target = observed_kw - floris_kw if group.startswith(("R", "H")) else observed_kw
    return target / rated_kw


def restore_kw(group, scaled, floris_kw, rated_kw):
    kw = np.asarray(scaled, dtype=np.float64) * rated_kw
    return kw + floris_kw if group.startswith(("R", "H")) else kw


def fit_classical(group, inputs, options, rated_kw):
    estimator = Ridge(**options["ridge"]) if group.endswith("1") else HistGradientBoostingRegressor(**options["gbdt"])
    training_target = scaled_targets(group, inputs.observed_kw, inputs.floris_kw, rated_kw)
    return estimator.fit(inputs.current, training_target)


def input_tensors(inputs):
    return (
        torch.as_tensor(inputs.current, dtype=torch.float32),
        torch.as_tensor(inputs.history, dtype=torch.float32),
    )


def neural_predict(network, tensors):
    network.eval()
    with torch.inference_mode():
        return network(*tensors).numpy()


def fit_neural(group, seed, train, validation, options, rated_kw, max_epochs):
    torch.manual_seed(seed)
    shuffle = np.random.default_rng(seed)
    network = build_network(group)
    count = sum(parameter.numel() for parameter in network.parameters())
    if count != options["expected_parameters"][group]:
        raise ValueError(f"Wrong parameter count for {group}: {count}")

    optimizer = torch.optim.AdamW(network.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"])
    x, h = input_tensors(train)
    val_tensors = input_tensors(validation)
    y = torch.as_tensor(scaled_targets(group, train.observed_kw, train.floris_kw, rated_kw), dtype=torch.float32)
    batch_size = options["batch_size"]
    best_mae = np.inf
    best_epoch = 0
    best_state = None
    curve = []
    for epoch in range(1, max_epochs + 1):
        order = shuffle.permutation(len(y))
        network.train()
        loss_sum = 0.0
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = mse_loss(network(x[batch], h[batch]), y[batch])
            loss_value = loss.item()
            if not np.isfinite(loss_value):
                raise ValueError(f"Nonfinite loss in {group} seed {seed}, epoch {epoch}.")
            loss.backward()
            optimizer.step()
            loss_sum += loss_value * len(batch)

        val_kw = restore_kw(group, neural_predict(network, val_tensors), validation.floris_kw, rated_kw)
        mae = float(np.abs(val_kw - validation.observed_kw).mean())
        if not np.isfinite(mae):
            raise ValueError(f"Nonfinite validation MAE in {group} seed {seed}, epoch {epoch}.")
        curve.append({
            "model": group,
            "seed": seed,
            "epoch": epoch,
            "train_scaled_mse": loss_sum / len(y),
            "validation_mae_kw": mae,
            "order_sha256": hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest(),
        })
        if mae < best_mae:
            best_mae = mae
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in network.state_dict().items()}
        if epoch - best_epoch >= options["patience"]:
            break
    network.load_state_dict(best_state)
    return network, best_epoch, count, curve


def checkpoint_path(directory, group, seed):
    suffix = ".pt" if group in NEURAL_GROUPS else ".joblib"
    return directory / f"{group}_{seed}{suffix}"


def read_checkpoint(directory, group, seed):
    file = checkpoint_path(directory, group, seed)
    if group in NEURAL_GROUPS:
        network = build_network(group)
        network.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        return network
    return joblib.load(file)


def model_power(group, estimator, inputs, rated_kw):
    if group == "F":
        return inputs.floris_kw
    if group in NEURAL_GROUPS:
        standardized = neural_predict(estimator, input_tensors(inputs))
    else:
        standardized = estimator.predict(inputs.current)
    kw = restore_kw(group, standardized, inputs.floris_kw, rated_kw)
    if kw.shape != inputs.floris_kw.shape or not np.isfinite(kw).all():
        raise ValueError(f"{group} returned nonfinite or misaligned power values.")
    return kw


def evaluate_models(run, staging, smoke):
    spec = run.config["training"]
    options = spec["neural"]
    rated_kw = run.config["physics"]["rated_power_kw"]
    torch.set_num_threads(options["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    splits = SPLITS[:2] if smoke else SPLITS
    inputs, scaler = load_inputs(run, splits)
    train = inputs["train"]
    validation = inputs["validation"]
    models = staging / "models"
    models.mkdir()
    write_json(staging / "standardization.json", {
        "fit_split": "train", "fit_minutes": len(train.current), "features": FEATURES,
        "mean": scaler.mean.tolist(), "scale": scaler.scale.tolist(), "ddof": 0,
        "output_scale_kw": rated_kw,
    })

    metrics = []
    timings = []
    learning = []
    predictions = []
    seeds = options["seeds"][:1] if smoke else options["seeds"]
    epochs = 2 if smoke else options["max_epochs"]
    with threadpool_limits(limits=options["cpu_threads"]):
        for group in GROUPS:
            for seed in seeds_for(group, seeds):
                start = perf_counter()
                estimator = None
                best_epoch = count = None
                epochs_run = 0
                if group != "F":
                    path = checkpoint_path(models, group, seed)
                    if group in NEURAL_GROUPS:
                        estimator, best_epoch, count, curve = fit_neural(
                            group, seed, train, validation, options, rated_kw, epochs,
                        )
                        epochs_run = len(curve)
                        learning.extend(curve)
                        torch.save(estimator.state_dict(), path)
                    else:
                        estimator = fit_classical(group, train, spec, rated_kw)
                        joblib.dump(estimator, path)
                    original = model_power(group, estimator, validation, rated_kw)
                    estimator = read_checkpoint(models, group, seed)
                    reloaded = model_power(group, estimator, validation, rated_kw)
                    np.testing.assert_array_equal(reloaded, original)

                for split in splits:
                    cohort = inputs[split]
                    estimate = model_power(group, estimator, cohort, rated_kw)
                    if split == "test":
                        predictions.append(cohort.keys.assign(
                            model=group, seed=seed, floris_kw=cohort.floris_kw, prediction_kw=estimate,
                        ))
                    else:
                        errors = estimate - cohort.observed_kw
                        metrics.append({
                            "split": split, "model": group, "seed": seed,
                            "mae_kw": float(np.abs(errors).mean()),
                            "rmse_kw": float(np.sqrt(np.square(errors).mean())),
                            "minutes": len(errors),
                        })
                elapsed = perf_counter() - start
                timings.append({
                    "model": group, "seed": seed, "seconds": round(elapsed, 4),
                    "parameters": count, "best_epoch": best_epoch, "epochs_run": epochs_run,
                    "checkpoint_reload_exact": group != "F",
                })
                print(f"{group} seed {seed}: {elapsed:.2f}s; validation MAE {metrics[-1]['mae_kw']:.3f} kW", flush=True)

    curve_table = pd.DataFrame(learning)
    order_check = curve_table.groupby(["seed", "epoch"])["order_sha256"].nunique().eq(1).all()
    if not order_check:
        raise ValueError("Neural arms have different training order for the same seed and epoch.")
    expected = len(GROUPS) - len(NEURAL_GROUPS) + len(NEURAL_GROUPS) * len(seeds)
    if len(timings) != expected or len(list(models.iterdir())) != expected - 1:
        raise ValueError("The fixed model and seed matrix did not complete.")
    write_csv(pd.DataFrame(metrics), staging / "train_validation_metrics.csv")
    write_csv(curve_table, staging / "learning_curves.csv")
    write_csv(pd.DataFrame(timings), staging / "model_runs.csv")
    test_rows = 0
    if not smoke:
        table = pd.concat(predictions, ignore_index=True)
        test_rows = len(table)
        if test_rows != len(inputs["test"].keys) * expected or table.duplicated(["timestamp", "model", "seed"]).any():
            raise ValueError("Incomplete prediction matrix.")
        write_csv(table, staging / "test_predictions.csv")
    return {
        "mode": "smoke" if smoke else "full",
        "device": "cpu",
        "torch_cpu_threads": options["cpu_threads"],
        "model_groups": len(GROUPS),
        "model_seed_series": len(timings),
        "models_saved": expected - 1,
        "neural_checkpoints": len(NEURAL_GROUPS) * len(seeds),
        "same_shuffle_per_seed": True,
        "test_prediction_rows": test_rows,
        "test_targets_loaded": False,
        "models": timings,
    }


def train_stage(run, smoke):
    run.require("calibrate" if smoke else "train-smoke")
    target = run.directory / ("training-smoke" if smoke else "training")
    if target.exists():
        raise ValueError(f"Existing model run at {target}. Use a fresh run.")
    with TemporaryDirectory(prefix=".training-", dir=run.directory) as temporary:
        staging = Path(temporary) / "training"
        staging.mkdir()
        result = evaluate_models(run, staging, smoke)
        result["files_sha256"] = {
            path.relative_to(staging).as_posix(): digest(path)
            for path in sorted(staging.rglob("*")) if path.is_file()
        }
        write_json(staging / "training_summary.json", result)
        staging.rename(target)
    return result


def train_smoke(run):
    return train_stage(run, smoke=True)


def train(run):
    return train_stage(run, smoke=False)
