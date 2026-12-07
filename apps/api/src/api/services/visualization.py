"""Utilities for converting topology densities to PNG images."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image


def density_to_base64(density: np.ndarray) -> str:
    """Convert a 2D density array to a base64-encoded PNG."""
    if density.ndim != 2:
        raise ValueError("Density must be a 2D array.")

    if not np.isfinite(density).all():
        raise ValueError("Density must contain finite values.")

    pixels = (255 * (1.0 - np.flipud(np.clip(density, 0.0, 1.0)))).astype(
        np.uint8
    )

    image = Image.fromarray(pixels, mode="L")

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(buffer.getvalue()).decode("ascii")
