import numpy as np
import pytest


def test_signed_transfer_reverts_to_floris_when_upstream_signal_is_missing():
    from models.upstream_study import apply_transfer

    power = np.array([400.0, 800.0, 1200.0, 1300.0])
    signal = np.array([100.0, -200.0, np.nan, 160.0])
    gain = np.array([0.5, 0.25, 1.0, 0.0])
    assert apply_transfer(power, signal, gain) == pytest.approx([450.0, 750.0, 1200.0, 1300.0])


def test_robust_transfer_learns_magnitude_with_the_power_error_as_objective():
    from models.upstream_study import fit_scale

    # The extreme ratio is supported by a much smaller reference signal.
    signal = np.array([100.0, -100.0, 1.0, np.nan])
    target = np.array([60.0, -60.0, 200.0, 1000.0])
    assert fit_scale(signal, target) == pytest.approx(0.6)
    assert fit_scale(signal[:2], -target[:2]) == 0.0


def test_revised_operator_networks_emit_one_scalar_and_deeponet_exceeds_100k():
    import torch
    from models.upstream_networks import NETWORKS, build_network

    current, history = torch.zeros(4, 6), torch.zeros(4, 8, 3)
    for name in NETWORKS:
        network = build_network(name)
        assert network(current, history).shape == (4,)
        if name == "G6":
            assert sum(parameter.numel() for parameter in network.parameters()) >= 100_000
