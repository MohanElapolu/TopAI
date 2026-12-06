"""CVAE inference service for topology generation."""

import torch

from api.models.cvae import ConditionalVAE
from api.services.preprocessing import prepare_condition


class CVAEInferenceService:
    """Generate topology densities using a trained CVAE."""

    def __init__(self, model: ConditionalVAE) -> None:
        """Initialize the service with an evaluated CVAE model."""
        self.model = model
        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        load_x: int,
        load_y: int,
        force_angle_deg: float,
        num_samples: int = 1,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Generate topology densities for a specified loading condition.

        Returns:
            Tensor with shape (num_samples, 60, 60).

        Raises:
            ValueError: If num_samples is outside the allowed range.
        """
        if not 1 <= num_samples <= 10:
            raise ValueError("num_samples must be between 1 and 10.")

        condition = prepare_condition(
            load_x=load_x,
            load_y=load_y,
            force_angle_deg=force_angle_deg,
        )

        condition = condition.repeat(num_samples, 1)

        generator = torch.Generator(device="cpu")

        if seed is not None:
            generator.manual_seed(seed)

        z = torch.randn(
            num_samples,
            self.model.latent_dim,
            generator=generator,
        )

        logits = self.model.decode_logits(z, condition)
        densities = torch.sigmoid(logits)

        return densities[:, 0].cpu()
