"""FastAPI application entrypoint."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.core.config import get_settings
from app.db.session import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="EvalAI prototype — teacher-in-the-loop handwritten answer-sheet evaluation.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/health", tags=["system"])
    def health_check() -> dict[str, str | bool]:
        mode = (
            "local_trocr"
            if settings.local_trocr_enabled
            else ("kaggle_auto_trigger" if settings.kaggle_auto_trigger else "manual_kaggle_batch")
        )
        groq_key = (settings.groq_api_key or "").strip()
        return {
            "status": "ok",
            "groq_configured": bool(groq_key and groq_key != "replace_with_secret"),
            "groq_model": settings.groq_model,
            "ocr_execution_mode": mode,
        }

    return app


app = create_app()
