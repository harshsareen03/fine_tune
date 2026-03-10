from fastapi import FastAPI

from backend.app.api.routes import analyze, health
from backend.app.core.config import get_settings


settings = get_settings()

app = FastAPI(
    title=settings.project_name,
    version=settings.version,
    description="Transformer-powered NLP analyzer with FastAPI and Streamlit.",
)

app.include_router(health.router)
app.include_router(analyze.router, prefix=settings.api_prefix)


@app.get("/", tags=["root"])
async def root() -> dict[str, str]:
    return {"message": f"{settings.project_name} is running."}

