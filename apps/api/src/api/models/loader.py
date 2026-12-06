"""Load trained CVAE checkpoints for inference."""

from pathlib import Path

import torch

from api.models.cvae import ConditionalVAE


def load_cvae(checkpoint_path: Path) -> ConditionalVAE:
    """Load a trained CVAE onto the CPU."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = ConditionalVAE(
        latent_dim=int(checkpoint["latent_dim"]),
        cond_dim=int(checkpoint["cond_dim"]),
    )

    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    return model
