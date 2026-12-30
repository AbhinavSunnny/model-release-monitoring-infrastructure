import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import setup_logging
from app.core.middleware import RequestTrackingMiddleware
from app.api.health import router as health_router
from app.api.metrics import router as metrics_router
from app.api.predictions import router as predictions_router
from app.api.approvals import router as approvals_router
from app.api.releases import router as releases_router
from app.monitoring.health_manager import health_manager
from app.services.model_service import model_manager
from app.releases.runtime import release_runtime


setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Model Release Monitoring Infrastructure")
    model_manager.load()
    model_manager.release_runtime = release_runtime
    try:
        release_runtime.reload_all()
        logger.info("Release state loaded")
    except Exception:
        # A malformed release artifact must not prevent Project 06's original
        # stable inference path from starting. Readiness remains available and
        # the release error is explicit in the logs.
        logger.exception(
            "Release state could not be loaded; using Project 06 model path"
        )
    health_manager.update_model_status(model_manager.status())
    yield
    logger.info("Shutting down Model Release Monitoring Infrastructure")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.API_VERSION,
    debug=settings.DEBUG,
    lifespan=lifespan,
)

app.add_middleware(RequestTrackingMiddleware)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(
        "Unhandled application error | request_id=%s",
        request_id,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "request_id": request_id},
    )


app.include_router(health_router)
app.include_router(predictions_router)
app.include_router(metrics_router)
app.include_router(approvals_router)
app.include_router(releases_router)


@app.get("/")
async def root():
    return {
        "message": "Model Release Monitoring Infrastructure",
        "environment": settings.APP_ENV,
        "status": "running",
        "capabilities": ["runtime-reliability", "model-release-monitoring"],
    }
