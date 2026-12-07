"""Unit tests for topology visualization."""

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from api.services.visualization import density_to_base64


def test_density_to_base64() -> None:
    """Verify density arrays are converted into valid PNG images."""
    density = np.zeros((60, 60), dtype=np.float32)
    density[20:40, 20:40] = 1.0

    encoded = density_to_base64(density)

    image_bytes = base64.b64decode(encoded)

    with Image.open(BytesIO(image_bytes)) as image:
        assert image.size == (60, 60)
        assert image.mode == "L"

        pixels = np.asarray(image)

    assert pixels[0, 0] == 255  # Void: white
    assert pixels[30, 30] == 0  # Solid: black


def test_invalid_density_shape() -> None:
    """Reject density arrays that are not two-dimensional."""
    density = np.zeros((1, 60, 60))

    with pytest.raises(ValueError):
        density_to_base64(density)


def test_nonfinite_density() -> None:
    """Reject density arrays containing NaN values."""
    density = np.full((60, 60), np.nan)

    with pytest.raises(ValueError):
        density_to_base64(density)
