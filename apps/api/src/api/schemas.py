"""Request and response schemas for topology generation."""

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Input parameters for CVAE topology generation."""

    load_x: int = Field(ge=0, le=60)
    load_y: int = Field(ge=0, le=60)
    force_angle_deg: float = Field(ge=-360, le=360)
    num_samples: int = Field(default=1, ge=1, le=10)
    seed: int | None = Field(default=None, ge=0)


class GenerateResponse(BaseModel):
    """Generated topology densities and PNG visualizations."""

    densities: list[list[list[float]]]
    images_base64: list[str]
    num_samples: int
    mesh_size: int = 60
