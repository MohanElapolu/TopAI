"""Unit tests for CVAE preprocessing and inference."""

import pytest
import torch

from api.models.cvae import ConditionalVAE
from api.services.inference import CVAEInferenceService
from api.services.preprocessing import prepare_condition


def test_prepare_condition() -> None:
    """Verify normalized loading conditions."""
    condition = prepare_condition(60, 30, -90.0)

    expected = torch.tensor([[1.0, 0.5, 0.0, -1.0, 0.5]])

    assert torch.allclose(condition, expected, atol=1e-6)


def test_invalid_load_location() -> None:
    """Reject loading locations inside the domain."""
    with pytest.raises(ValueError):
        prepare_condition(30, 30, -90.0)


def test_unsupported_volume_fraction() -> None:
    """Reject volume fractions outside the training configuration."""
    with pytest.raises(ValueError):
        prepare_condition(60, 30, -90.0, volume_fraction=0.4)


def test_generate_density() -> None:
    """Verify that inference produces valid density fields."""
    model = ConditionalVAE()
    service = CVAEInferenceService(model)

    densities = service.generate(
        load_x=60,
        load_y=30,
        force_angle_deg=-90.0,
        num_samples=2,
        seed=42,
    )

    assert densities.shape == (2, 60, 60)
    assert torch.isfinite(densities).all()
    assert torch.all((densities >= 0) & (densities <= 1))
