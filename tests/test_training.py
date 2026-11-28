import numpy as np
import pytest
import torch


@pytest.mark.parametrize(
    "group, expected", [("D3", 2017), ("R3", 2017), ("H1", 2001), ("H2", 1985), ("H3", 1993)]
)
def test_networks_emit_one_finite_value_per_minute(group, expected):
    from src.models import build_network

    network = build_network(group)
    current = torch.randn(4, 3)
    history = torch.randn(4, 8, 3)
    output = network(current, history)

    assert output.shape == (4,)
    assert torch.isfinite(output).all()
    assert sum(parameter.numel() for parameter in network.parameters()) == expected
    output.square().mean().backward()
    assert all(parameter.grad is not None for parameter in network.parameters())


def test_training_current_statistics_apply_to_each_history_minute():
    from src.training import Standardization

    scaler = Standardization.fit(np.array([[2, 10, -20], [6, 14, 20]], dtype=float))
    past = np.array([[[2, 10, -20], [10, 20, 60]]], dtype=float)

    assert np.array_equal(scaler.mean, [4, 12, 0])
    assert np.array_equal(scaler.scale, [2, 2, 20])
    assert np.array_equal(scaler.apply(past), [[[-1, -1, -1], [3, 4, 3]]])


@pytest.mark.parametrize("group, base_kw", [("D1", 0.0), ("R1", 600.0), ("H3", 600.0)])
def test_direct_and_residual_outputs_round_trip_in_kw_without_clipping(group, base_kw):
    from src.training import restore_kw, scaled_targets

    observed = np.array([500.0, 2600.0])
    baseline = np.array([600.0, 600.0])
    target = scaled_targets(group, observed, baseline, 2050.0)

    assert target == pytest.approx((observed - base_kw) / 2050.0)
    assert restore_kw(group, target, baseline, 2050.0) == pytest.approx(observed)
