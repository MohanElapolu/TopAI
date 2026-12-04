"""FastAPI application for AI topology generation."""

from fastapi import FastAPI

app = FastAPI(
    title="AI Topology Designer",
    version="0.1.0",
)


@app.get("/api/v1/health")
def health_check() -> dict[str, str]:
    """Return the application health status."""
    return {"status": "healthy"}
