"""FastAPI application for TopAI."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
import os

from fastapi import FastAPI

from api.models.loader import load_cvae
from api.routes.generate import router as generate_router
from api.services.inference import CVAEInferenceService

checkpoint_env = os.getenv("TOPAI_CHECKPOINT_PATH")

if checkpoint_env:
    CHECKPOINT_PATH = Path(checkpoint_env)
else:
    CHECKPOINT_PATH = (
        Path(__file__).resolve().parents[4]
        / "artifacts"
        / "best_cvae.pt"
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the trained CVAE once at application startup."""
    model = load_cvae(CHECKPOINT_PATH)
    app.state.cvae_service = CVAEInferenceService(model)

    yield


app = FastAPI(
    title="TopAI",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(generate_router)


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    """Return API health status."""
    return {"status": "healthy"}
