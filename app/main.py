"""FastAPI application factory.

Run with:  uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import routes_auth, routes_chat, routes_documents, routes_system
from app.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.services.container import ServiceContainer, build_container

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, container: ServiceContainer | None = None) -> FastAPI:
    """Build the application. Tests can pass their own settings and a prebuilt container."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container or build_container(settings)
        recovered = app.state.container.documents.recover_interrupted()
        logger.info("%s %s started (environment=%s, requeued=%d)", settings.app_name, __version__, settings.environment, recovered)
        yield
        app.state.container.shutdown()

    app = FastAPI(
        title=f"{settings.app_name} API",
        version=__version__,
        description="Upload documents, then ask questions and get cited, source-grounded answers.",
        lifespan=lifespan,
        docs_url=None if settings.environment == "production" else "/docs",
        redoc_url=None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def add_request_id(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.request_id = uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    register_exception_handlers(app)
    for router in (routes_auth.router, routes_documents.router, routes_chat.router, routes_system.router):
        app.include_router(router, prefix="/api")
    return app


app = create_app()
