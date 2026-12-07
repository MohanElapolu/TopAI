"""Integration tests for the topology generation endpoint."""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.main import app


def test_generate_endpoint() -> None:
    """Verify the API generates valid topology densities."""
    checkpoint = (
        Path(__file__).resolve().parents[3] / "artifacts" / "best_cvae.pt"
    )

    if not checkpoint.is_file():
        pytest.skip("Trained CVAE checkpoint not available")

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/generate",
            json={
                "load_x": 60,
                "load_y": 30,
                "force_angle_deg": -90.0,
                "num_samples": 2,
                "seed": 42,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["num_samples"] == 2
    assert data["mesh_size"] == 60
    assert len(data["densities"]) == 2
    assert len(data["densities"][0]) == 60
    assert len(data["densities"][0][0]) == 60
    assert len(data["images_base64"]) == 2
    assert all(data["images_base64"])


def test_invalid_request() -> None:
    """Verify invalid request parameters are rejected."""
    with patch("api.main.load_cvae"):
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/generate",
                json={
                    "load_x": 30,
                    "load_y": 30,
                    "force_angle_deg": 90,
                    "num_samples": 3,
                    "seed": 42,
                },
            )

    assert response.status_code == 422
