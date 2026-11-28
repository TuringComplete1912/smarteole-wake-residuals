"""Fixed FLORIS v4.6.6 baseline, physical checks, and train-only kb calibration."""

from copy import deepcopy
from pathlib import Path

import floris
from floris import FlorisModel
import numpy as np
import pandas as pd
import yaml

from .common import ROOT, digest, read_json, write_json
from .data import wrap
from .source_data import match_keys, write_csv


SPLITS = ("train", "validation", "test")
GCH = ROOT / "configs" / "floris" / "gch-v4.6.6.yaml"
TURBINE_TEMPLATE = Path(floris.__file__).resolve().parent / "turbine_library" / "nrel_5MW.yaml"


def local_layout(coordinates, dataset):
    coordinates = coordinates.set_index("Turbine")
    if not coordinates.index.is_unique:
        raise ValueError("Duplicate turbine names in coordinate table.")
    upstream = f"SMV{dataset['upstream']}"
    downstream = f"SMV{dataset['downstream']}"
    pair = coordinates.loc[[upstream, downstream], ["Latitude", "Longitude"]].to_numpy()
    (lat0, lon0), (lat1, lon1) = np.deg2rad(pair)
    delta_lon = lon1 - lon0
    arc = np.sin((lat1 - lat0) / 2)**2 + np.cos(lat0) * np.cos(lat1) * np.sin(delta_lon / 2)**2
    length = 2 * 6_371_000.0 * np.arcsin(np.sqrt(arc))
    heading = np.arctan2(
        np.sin(delta_lon) * np.cos(lat1),
        np.cos(lat0) * np.sin(lat1) - np.sin(lat0) * np.cos(lat1) * np.cos(delta_lon),
    )
    return {
        "turbine_order": [upstream, downstream],
        "coordinates_latitude_longitude_deg": pair.tolist(),
        "east_m": float(length * np.sin(heading)),
        "north_m": float(length * np.cos(heading)),
        "separation_m": float(length),
        "wind_from_alignment_deg": float((np.rad2deg(heading) + 180.0) % 360.0),
    }


def build_floris(geometry, curve, config):
    spec = config["physics"]
    template = yaml.safe_load(GCH.read_text(encoding="utf-8"))
    turbine = yaml.safe_load(TURBINE_TEMPLATE.read_text(encoding="utf-8"))
    if template["wake"]["model_strings"] != {
        "combination_model": "sosfs", "deflection_model": "gauss",
        "turbulence_model": "crespo_hernandez", "velocity_model": "gauss",
    }:
        raise ValueError("Unexpected wake models in the v4.6.6 GCH template.")
    raw = curve[["V", "P", "Ct"]].to_numpy(dtype=float)
    if not np.array_equal(raw[:, 0], np.arange(4.0, 26.0)) or not np.isfinite(raw).all():
        raise ValueError("The published FLORIS input curve must cover each integer from 4 to 25 m/s.")
    v, power, ct = np.vstack(([0, 0, 0], [3, 0, 0], raw)).T
    turbine.update(
        turbine_type="senvion_mm82", hub_height=spec["hub_height_m"],
        rotor_diameter=spec["rotor_diameter_m"], operation_model="cosine-loss",
    )
    turbine["power_thrust_table"].update(
        ref_air_density=spec["air_density_kg_m3"], ref_tilt=0.0,
        cosine_loss_exponent_yaw=spec["yaw_exponent"],
        wind_speed=v.tolist(), power=power.tolist(), thrust_coefficient=ct.tolist(),
    )
    template["name"] = "SMARTEOLE SMV6–SMV5"
    template["description"] = "Fixed two-turbine FLORIS GCH baseline"
    template["farm"].update(
        layout_x=[0.0, geometry["east_m"]], layout_y=[0.0, geometry["north_m"]],
        turbine_type=[turbine],
    )
    template["solver"].update(type="turbine_grid", turbine_grid_points=spec["rotor_grid_points"])
    template["flow_field"].update(
        air_density=spec["air_density_kg_m3"], reference_wind_height=spec["hub_height_m"],
        wind_veer=spec["wind_veer_deg"], wind_shear=spec["wind_shear"],
        turbulence_intensities=[spec["ti"]],
        wind_speeds=[spec["smoke"]["wind_speed_ms"]],
        wind_directions=[config["sampling"]["alignment_deg"]],
    )
    return with_kb(template, spec["kb_default"])


def with_kb(template, kb):
    adjusted = deepcopy(template)
    for model in ("wake_velocity_parameters", "wake_deflection_parameters"):
        adjusted["wake"][model]["gauss"]["kb"] = float(kb)
    return adjusted


def to_floris_yaw(clockwise_offset):
    # The published nacelle and wind bearings increase clockwise. FLORIS yaw
    # is positive for a counterclockwise rotation relative to the inflow.
    return wrap(-np.asarray(clockwise_offset))


def solve(template, speed, direction, yaw, *, no_wake=False, wind_shear=None, receiver=None):
    speed = np.asarray(speed, dtype=float)
    yaw = np.asarray(yaw, dtype=float)
    model = FlorisModel(deepcopy(template))
    layout = {} if receiver is None else {
        "layout_x": [0.0, float(receiver[0])],
        "layout_y": [0.0, float(receiver[1])],
    }
    model.set(
        wind_speeds=speed, wind_directions=np.asarray(direction, dtype=float),
        turbulence_intensities=np.full(len(speed), template["flow_field"]["turbulence_intensities"][0]),
        wind_shear=wind_shear, yaw_angles=np.column_stack([yaw, np.zeros(len(speed))]), **layout,
    )
    if no_wake:
        model.run_no_wake()
    else:
        model.run()
    powers = model.get_turbine_powers() / 1000.0
    if powers.shape != (len(speed), 2) or not np.isfinite(powers).all():
        raise ValueError("FLORIS returned missing or nonfinite turbine power.")
    return powers


def flow_vector(wind_from):
    angle = np.deg2rad(wind_from)
    return np.array([-np.sin(angle), -np.cos(angle)])


def smoke_cases(template, config):
    settings = config["physics"]["smoke"]
    speed = settings["wind_speed_ms"]
    tolerance = settings["power_tolerance_kw"]
    direction = config["sampling"]["alignment_deg"]
    reverse_direction = (direction + 180.0) % 360.0
    receiver = np.array([template["farm"][key][1] for key in ("layout_x", "layout_y")])

    directions = [direction, reverse_direction]
    wake = solve(template, [speed, speed], directions, [0, 0], wind_shear=0.0)
    no_wake = solve(template, [speed, speed], directions, [0, 0], no_wake=True, wind_shear=0.0)
    if not np.allclose(no_wake, settings["reference_power_kw"], atol=tolerance, rtol=0.0):
        raise ValueError(f"FLORIS 8 m/s no-wake power does not match the kW curve: {no_wake.tolist()}")
    projections = [float(receiver @ flow_vector(angle)) for angle in directions]
    upstream = wake[[0, 1], [0, 1]]
    downstream = wake[[0, 1], [1, 0]]
    if not (
        projections[0] > 0 > projections[1]
        and np.allclose(upstream, no_wake[[0, 1], [0, 1]], atol=tolerance, rtol=0.0)
        and np.all(downstream < no_wake[[0, 1], [1, 0]])
    ):
        raise ValueError(f"Reversing the wind did not switch the affected turbine: {wake.tolist()}")

    path = flow_vector(direction)
    left = np.array([-path[1], path[0]])
    offset = config["physics"]["rotor_diameter_m"] / 2.0
    yaw_angles = [-settings["yaw_probe_deg"], 0.0, settings["yaw_probe_deg"]]
    side_power = np.column_stack([
        solve(template, [speed] * 3, [direction] * 3, yaw_angles, receiver=receiver + shift * left)[:, 1]
        for shift in (offset, -offset)
    ])
    asymmetry = side_power[:, 1] - side_power[:, 0]
    # In the versioned Gaussian deflection code, positive API yaw produces
    # negative lateral deflection. Compare each sign with the zero-yaw case.
    if not asymmetry[0] > asymmetry[1] > asymmetry[2] or not asymmetry[0] > 0 > asymmetry[2]:
        raise ValueError(f"FLORIS yaw did not move the deficit to the expected sides: {asymmetry.tolist()}")
    nacelle = (direction + 10.0) % 360.0
    return {
        "speed_ms": speed,
        "no_wake_kw": no_wake[0].tolist(),
        "reversal": [
            {
                "wind_from_deg": angle, "projection_m": projection,
                "wake_kw": actual.tolist(), "no_wake_kw": reference.tolist(),
                "wake_affected": turbine,
            }
            for angle, projection, actual, reference, turbine in zip(
                directions, projections, wake, no_wake, ["SMV5", "SMV6"], strict=True,
            )
        ],
        "yaw": {
            "api_positive_rotation": "counterclockwise relative to the inflow, viewed from above",
            "offset_mapping": "FLORIS yaw = wrap(wind_from - clockwise nacelle position)",
            "probe_yaw_deg": yaw_angles,
            "probe_offset_m": offset,
            "left_then_right_power_kw": side_power.tolist(),
            "deficit_asymmetry_kw": asymmetry.tolist(),
            "nacelle_example": {
                "wind_from_deg": direction,
                "nacelle_clockwise_deg": nacelle,
                "floris_yaw_deg": float(to_floris_yaw(wrap(nacelle - direction))),
            },
        },
    }


def physics_smoke(run):
    run.require("prepare")
    coordinates = pd.read_csv(run.processed / "coordinates.csv")
    curve = pd.read_csv(run.processed / "power_curve.csv")
    geometry = local_layout(coordinates, run.config["dataset"])
    alignment = run.config["sampling"]["alignment_deg"]
    if abs(geometry["wind_from_alignment_deg"] - alignment) > 0.01:
        raise ValueError(f"Geometry and the fixed reference angle disagree: {geometry}")
    template = build_floris(geometry, curve, run.config)
    evidence = smoke_cases(template, run.config)
    evidence["geometry"] = geometry
    evidence["template_sha256"] = digest(GCH)
    evidence["turbine_template_sha256"] = digest(TURBINE_TEMPLATE)
    evidence["turbine_template_url"] = run.config["physics"]["turbine_template_url"]
    evidence["curve_adapter"] = {
        "power_table_units": "kW",
        "api_output_units_before_conversion": "W",
        "added_lower_points": [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        "upper_behavior": "The cosine-loss interpolator returns zero power outside the table; no extra 26 m/s point.",
        "tip_speed_ratio_inherited": template["farm"]["turbine_type"][0]["TSR"],
    }
    physics = run.directory / "physics"
    physics.mkdir(exist_ok=True)
    (physics / "floris_default.yaml").write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    write_json(physics / "smoke_checks.json", evidence)
    return evidence


def predict_baseline(template, minutes, batch_size):
    pieces = []
    for start in range(0, len(minutes), batch_size):
        batch = minutes.iloc[start:start + batch_size]
        powers = solve(
            template, batch["wind_speed_ms"], batch["wind_from_deg"],
            to_floris_yaw(batch["yaw_offset_deg"]),
        )
        pieces.append(powers[:, 1])
    return np.concatenate(pieces)


def choose_kb(results, default):
    best_mae = results["mae_kw"].min()
    tied = results.loc[results["mae_kw"].eq(best_mae), "kb"]
    return float(min(tied, key=lambda value: (round(abs(value - default), 12), value)))


def calibration_search(template, train, spec):
    observed = train["observed_kw"].to_numpy(dtype=float)
    rows = []
    for candidate in spec["kb_candidates"]:
        power = predict_baseline(with_kb(template, candidate), train, spec["batch_size"])
        rows.append({"kb": float(candidate), "mae_kw": float(np.abs(power - observed).mean())})
    results = pd.DataFrame(rows)
    return results, choose_kb(results, spec["kb_default"])


def read_cohorts(processed, splits=SPLITS):
    return {
        split: pd.read_csv(processed / f"{split}.csv", parse_dates=["timestamp"])
        for split in splits
    }


def read_labeled_cohort(processed, split, cohort):
    if split not in ("train", "validation"):
        raise ValueError("Only training and validation labels are available before scoring.")
    labels = pd.read_csv(processed / f"{split}_labels.csv", parse_dates=["timestamp"])
    return match_keys(cohort, labels)


def calibrate(run):
    run.require("physics-smoke")
    physics = run.directory / "physics"
    template = yaml.safe_load((physics / "floris_default.yaml").read_text(encoding="utf-8"))
    audit = read_json(run.processed / "data_audit.json")
    spec = run.config["physics"]
    if audit["training_ti"]["rounded_to_6_decimals"] != spec["ti"]:
        raise ValueError("Calibrating with an unverified TI is outside the fixed experiment.")
    cohorts = read_cohorts(run.processed)
    train = read_labeled_cohort(run.processed, "train", cohorts["train"])
    candidates, kb = calibration_search(template, train, spec)
    locked = with_kb(template, kb)
    joined = pd.concat(cohorts.values(), ignore_index=True)
    baseline = joined[["timestamp", "split"]].copy()
    if baseline["timestamp"].duplicated().any():
        raise ValueError("Cohort timestamps overlap.")
    baseline["floris_kw"] = predict_baseline(locked, joined, spec["batch_size"])
    write_csv(candidates, physics / "kb_candidates.csv")
    write_csv(baseline, physics / "baseline.csv")
    (physics / "floris_calibrated.yaml").write_text(yaml.safe_dump(locked, sort_keys=False), encoding="utf-8")
    evidence = {
        "fit_split": "train",
        "fit_minutes": len(train),
        "scored_candidates": candidates.to_dict(orient="records"),
        "selected_kb": kb,
        "selected_train_mae_kw": float(candidates.loc[candidates["kb"].eq(kb), "mae_kw"].iloc[0]),
        "minutes": {split: len(data) for split, data in cohorts.items()},
        "turbine_order": [f"SMV{run.config['dataset'][name]}" for name in ("upstream", "downstream")],
        "test_targets_loaded": False,
        "files_sha256": {
            name: digest(physics / name)
            for name in ("kb_candidates.csv", "baseline.csv", "floris_calibrated.yaml")
        },
    }
    write_json(physics / "calibration.json", evidence)
    return evidence
