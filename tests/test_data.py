from zipfile import ZipFile

import numpy as np
import pandas as pd


REFERENCE = [1, 2, 3, 7]
SCADA_CONFIG = {"reference_turbines": REFERENCE, "upstream": 6, "downstream": 5}
SAMPLE_CONFIG = {
    "stable_minutes": 11,
    "history_minutes": 8,
    "wind_speed_range_ms": [4.0, 13.0],
    "wind_direction_range_deg": [195.0, 241.0],
    "alignment_deg": 207.34041,
    "absolute_offset_edges_deg": [5.0, 12.0],
    "splits": {
        "train": {"dates": ["2020-02-17", "2020-02-18"]},
        "validation": {"dates": ["2020-02-19", "2020-02-19"]},
        "test": {"dates": ["2020-02-20", "2020-02-20"]},
    },
}


def paired_minutes(periods=40, start="2020-02-17"):
    values = {
        "timestamp": pd.date_range(start, periods=periods, freq="min"),
        "nacelle_position_6_avg": 210.0,
        "derate_5": 0,
        "derate_6": 0,
        "control_log_offset_active_min": 0,
        "control_log_offset_active_max": 0,
    }
    for turbine in REFERENCE:
        values[f"derate_{turbine}"] = 0
        values[f"wind_speed_{turbine}_avg"] = 8.0
        values[f"wind_direction_{turbine}_avg"] = 207.0
    return pd.DataFrame(values)


def select(paired):
    from src.data import derive_features, select_windows

    minutes = derive_features(paired, SCADA_CONFIG, SAMPLE_CONFIG)
    return minutes, select_windows(minutes, SAMPLE_CONFIG)


def test_time_gap_restarts_control_stability_and_history():
    clock = paired_minutes()
    _, windows = select(clock.drop(index=20).reset_index(drop=True))

    assert list(windows["timestamp"]) == list(clock.loc[[18, 19, 39], "timestamp"])
    assert windows.iloc[0]["history_t_minus_8"] == clock.at[10, "timestamp"]
    assert windows.iloc[0]["history_t_minus_1"] == clock.at[17, "timestamp"]


def test_history_resets_at_midnight_without_restarting_continuous_control():
    clock = paired_minutes(periods=30, start="2020-02-17 23:40")
    _, windows = select(clock)

    assert list(windows["timestamp"]) == list(clock.loc[[18, 19, 28, 29], "timestamp"])
    assert windows.iloc[2]["history_t_minus_8"] == pd.Timestamp("2020-02-18 00:00")


def test_maximum_active_flag_interrupts_stability():
    clock = paired_minutes(periods=40)
    clock.loc[20, "control_log_offset_active_max"] = 1
    _, windows = select(clock)

    assert list(windows["timestamp"]) == list(clock.loc[[18, 19, 39], "timestamp"])


def test_domain_edges_and_downstream_flag_apply_only_to_current_minutes():
    clock = paired_minutes(periods=24)
    clock.loc[17, "derate_5"] = 1
    for turbine in REFERENCE:
        clock.loc[18, f"wind_speed_{turbine}_avg"] = 4.0
        clock.loc[19, f"wind_speed_{turbine}_avg"] = 13.0
        clock.loc[20, f"wind_direction_{turbine}_avg"] = 241.0
        clock.loc[21, f"wind_direction_{turbine}_avg"] = 195.0
    _, windows = select(clock)

    assert list(windows["timestamp"]) == list(clock.loc[[18, 21, 22, 23], "timestamp"])


def test_invalid_upstream_input_and_historical_derating_break_windows():
    clock = paired_minutes(periods=34)
    clock.loc[15, "derate_6"] = 1
    clock.loc[25, "wind_speed_7_avg"] = np.nan
    _, windows = select(clock)

    assert list(windows["timestamp"]) == [clock.at[24, "timestamp"]]


def test_circular_mean_wraps_across_north():
    clock = paired_minutes(periods=1)
    for turbine, direction in zip(REFERENCE, [359.0, 1.0, 358.0, 2.0], strict=True):
        clock.loc[0, f"wind_direction_{turbine}_avg"] = direction
    clock.loc[0, "nacelle_position_6_avg"] = 359.0
    minutes, _ = select(clock)

    assert np.isclose(minutes.at[0, "wind_from_deg"], 0)
    assert np.isclose(minutes.at[0, "yaw_offset_deg"], -1)


def test_label_audit_writes_only_eligible_test_keys(tmp_path):
    from src.label_audit import audit_labels

    times = pd.date_range("2020-02-17", periods=6, freq="min")
    candidates = pd.DataFrame({
        "timestamp": times,
        "split": ["train", "validation", "test", "test", "test", "test"],
    })
    scada = pd.DataFrame({"time": times, "active_power_5_avg": [100.0, 0.0, 250.0, -1.0, np.nan, np.inf]})
    archive = tmp_path / "test.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("data/SCADA_1minData.csv", scada.to_csv(index=False))
    candidate_path = tmp_path / "keys.csv"
    candidates.to_csv(candidate_path, index=False)
    audit_labels(archive, candidate_path, tmp_path, 5)

    test = pd.read_csv(tmp_path / "valid_test.csv")
    assert list(test.columns) == ["timestamp"]
    assert test["timestamp"].tolist() == ["2020-02-17 00:02:00"]
    assert not (tmp_path / "test_labels.csv").exists()
    labels = pd.read_csv(tmp_path / "validation_labels.csv")
    assert labels["observed_kw"].tolist() == [0.0]
