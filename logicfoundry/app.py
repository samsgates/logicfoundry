import os, secrets, time
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from cryptography.exceptions import InvalidSignature
from jsonschema.exceptions import ValidationError
from . import access, control, runtime, connectors, extensions, lifecycle, deletion
from .storage import *
from .engine import Invalid


def create(service="all"):
    app = FastAPI(title="LogicFoundry " + service, version="1.0.0")
    if service in ("control", "all"):
        app.include_router(access.router)
        app.include_router(control.r)
        app.include_router(connectors.router)
        app.include_router(extensions.r)
        app.include_router(lifecycle.r)
        app.include_router(deletion.r)
    if service in ("runtime", "all"):
        app.include_router(runtime.r)
    counters = {"requests": 0, "errors": 0}

    @app.middleware("http")
    async def trace(req, call):
        start = time.monotonic()
        request_id = secrets.token_hex(12)
        try:
            body_size = int(req.headers.get("content-length", "0"))
        except ValueError:
            return JSONResponse({"detail": "Invalid content length"}, status_code=400)
        if (
            body_size > 161 * 1024**2
            or "application/json" in req.headers.get("content-type", "")
            and body_size > 8 * 1024**2
        ):
            return JSONResponse({"detail": "Request body too large"}, status_code=413)
        response = await call(req)
        counters["requests"] += 1
        if response.status_code >= 500:
            counters["errors"] += 1
        response.headers["X-Request-ID"] = request_id
        response.headers["Server-Timing"] = (
            f"app;dur={(time.monotonic() - start) * 1000:.2f}"
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def error(req, code, msg):
        env = (
            {
                "error": {
                    "message": str(msg),
                    "type": "invalid_request_error" if code < 500 else "service_error",
                    "code": str(code),
                }
            }
            if req.url.path.startswith("/v1/")
            else {"detail": str(msg), "code": code, "retryable": code in (429, 503)}
        )
        return JSONResponse(env, status_code=code)

    @app.exception_handler(HTTPException)
    async def http(req, e):
        return error(req, e.status_code, e.detail)

    async def invalid(req, e):
        return error(
            req,
            400 if req.url.path.startswith("/v1/") else 422,
            str(e)[:220] or "Invalid input or signature",
        )

    from fastapi.exceptions import RequestValidationError

    app.add_exception_handler(RequestValidationError, invalid)
    for cls in (Invalid, ValueError, KeyError, ValidationError, InvalidSignature):
        app.add_exception_handler(cls, invalid)

    @app.get("/health/live")
    def live():
        return {"status": "live", "service": service}

    @app.get("/health/ready")
    def ready():
        with engine.connect() as c:
            c.execute(select(records.c.id).limit(0))
        return {"status": "ready", "service": service}

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(
            "".join(
                "logicfoundry_" + k + "_total " + str(v) + "\n"
                for k, v in counters.items()
            )
        )

    from .observability import instrument

    instrument(app, service)
    return app


if os.getenv("LF_ENV") == "production":
    if (
        os.getenv("LF_DEMO") == "1"
        or DB.startswith("sqlite")
        or not os.getenv("LF_PUBLIC_KEY")
        or not os.getenv("LF_BUCKET")
    ):
        raise RuntimeError(
            "Production requires PostgreSQL, object storage, trusted public key and OIDC without demo login"
        )
    if not os.getenv("LF_OIDC_ISSUER", "").startswith("https://") or not all(
        os.getenv(k)
        for k in ("LF_OIDC_CLIENT_ID", "LF_OIDC_CLIENT_SECRET", "LF_OIDC_CALLBACK")
    ):
        raise RuntimeError("Production requires configured OIDC")
app = create(os.getenv("LF_SERVICE", "all"))
