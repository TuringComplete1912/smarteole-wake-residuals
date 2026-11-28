import pandas as pd
import pytest
import yaml


def test_fixed_field_case_checks_units_direction_and_yaw_sign():
    from src.common import DEFAULT_CONFIG, ROOT
    from src.physics import build_floris, local_layout, smoke_cases

    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    prepared = ROOT / "data" / "processed" / "run-001"
    if not (prepared / "coordinates.csv").is_file():
        pytest.skip("Run prepare to verify the real field case.")
    positions = local_layout(pd.read_csv(prepared / "coordinates.csv"), config["dataset"])
    curve = pd.read_csv(prepared / "power_curve.csv")
    template = build_floris(positions, curve, config)
    found = smoke_cases(template, config)

    assert positions["east_m"] == pytest.approx(139.1, abs=0.5)
    assert positions["north_m"] == pytest.approx(269.2, abs=0.5)
    assert found["no_wake_kw"] == pytest.approx([767.0, 767.0], abs=1.0)
    forward, reverse = found["reversal"]
    assert forward["projection_m"] > 300 and reverse["projection_m"] < -300
    assert forward["wake_kw"][0] == pytest.approx(forward["no_wake_kw"][0], abs=1.0)
    assert reverse["wake_kw"][1] == pytest.approx(reverse["no_wake_kw"][1], abs=1.0)
    assert forward["wake_kw"][1] < forward["no_wake_kw"][1]
    assert reverse["wake_kw"][0] < reverse["no_wake_kw"][0]
    assert found["yaw"]["deficit_asymmetry_kw"][0] * found["yaw"]["deficit_asymmetry_kw"][2] < 0
    assert found["yaw"]["nacelle_example"]["floris_yaw_deg"] == pytest.approx(-10.0)


def test_kb_tie_prefers_default_then_the_smaller_equally_close_value():
    from src.physics import choose_kb

    equal = pd.DataFrame({"kb": [0.016, 0.006, 0.002, 0.004], "mae_kw": [10.0, 10.0, 10.0, 10.0]})
    assert choose_kb(equal, 0.004) == 0.004
    equal.loc[equal["kb"].eq(0.004), "mae_kw"] = 11.0
    assert choose_kb(equal, 0.004) == 0.002
