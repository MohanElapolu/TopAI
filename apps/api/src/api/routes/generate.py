"""API endpoint for CVAE topology generation."""

from typing import cast
import base64

from fastapi import Response
from fastapi import APIRouter, HTTPException, Request

from api.schemas import GenerateRequest, GenerateResponse
from api.services.inference import CVAEInferenceService
from api.services.visualization import density_to_base64

router = APIRouter(prefix="/api/v1", tags=["Generation"])


@router.post("/generate", response_model=GenerateResponse)
def generate_topology(
    payload: GenerateRequest,
    request: Request,
) -> GenerateResponse:
    """Generate topology densities using the trained CVAE."""
    service = cast(
        CVAEInferenceService,
        request.app.state.cvae_service,
    )

    try:
        densities = service.generate(
            load_x=payload.load_x,
            load_y=payload.load_y,
            force_angle_deg=payload.force_angle_deg,
            num_samples=payload.num_samples,
            seed=payload.seed,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    images = [density_to_base64(density.numpy()) for density in densities]

    return GenerateResponse(
        densities=densities.tolist(),
        images_base64=images,
        num_samples=payload.num_samples,
    )

@router.post("/generate/image")
def generate_topology_image(
    payload: GenerateRequest,
    request: Request,
) -> Response:
    """Generate a topology and return it as a PNG image."""

    service = request.app.state.cvae_service

    try:
        densities = service.generate(
            load_x=payload.load_x,
            load_y=payload.load_y,
            force_angle_deg=payload.force_angle_deg,
            num_samples=1,
            seed=payload.seed,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    encoded = density_to_base64(densities[0].numpy())
    image_bytes = base64.b64decode(encoded)

    return Response(
        content=image_bytes,
        media_type="image/png",
    )