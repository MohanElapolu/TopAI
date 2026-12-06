"""Preprocess loading conditions for CVAE inference."""

import math

import torch

MESH_SIZE = 60
VOLUME_FRACTION = 0.5


def prepare_condition(
    load_x: int,
    load_y: int,
    force_angle_deg: float,
    volume_fraction: float = VOLUME_FRACTION,
) -> torch.Tensor:
    """Convert user inputs into a normalized CVAE condition tensor.

    Returns:
        Tensor with shape (1, 5), containing
        [x_normalized, y_normalized, fx, fy, volume_fraction].

    Raises:
        ValueError: If the load or volume fraction is unsupported.
    """
    if not (0 <= load_x <= MESH_SIZE):
        raise ValueError("load_x must be between 0 and 60.")

    if not (0 <= load_y <= MESH_SIZE):
        raise ValueError("load_y must be between 0 and 60.")

    if not (load_x == MESH_SIZE or load_y == 0 or load_y == MESH_SIZE):
        raise ValueError("Load must be on the right, top, or bottom boundary.")

    if not math.isfinite(force_angle_deg):
        raise ValueError("Force angle must be finite.")

    if not math.isclose(volume_fraction, VOLUME_FRACTION, abs_tol=1e-6):
        raise ValueError("Only volume_fraction=0.5 is supported.")

    angle_rad = math.radians(force_angle_deg)

    fx = math.cos(angle_rad)
    fy = math.sin(angle_rad)

    return torch.tensor(
        [
            [
                load_x / MESH_SIZE,
                load_y / MESH_SIZE,
                fx,
                fy,
                volume_fraction,
            ]
        ],
        dtype=torch.float32,
    )
