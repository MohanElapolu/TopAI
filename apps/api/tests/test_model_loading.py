"""Smoke test for trained CVAE inference."""

from pathlib import Path

import pytest
import torch

from api.models.loader import load_cvae


def test_cvae_checkpoint() -> None:
    """Verify checkpoint loading and decoder output shape."""
    checkpoint_path = (
        Path(__file__).resolve().parents[3] / "artifacts" / "best_cvae.pt"
    )

    if not checkpoint_path.is_file():
        pytest.skip("Trained CVAE checkpoint not available")

    model = load_cvae(checkpoint_path)

    z = torch.randn(1, model.latent_dim)

    condition = torch.tensor(
        [[1.0, 0.5, 0.0, -1.0, 0.5]],
        dtype=torch.float32,
    )

    with torch.inference_mode():
        density = torch.sigmoid(model.decode_logits(z, condition))

    assert density.shape == (1, 1, 60, 60)
    assert torch.isfinite(density).all()
    assert torch.all((density >= 0) & (density <= 1))
