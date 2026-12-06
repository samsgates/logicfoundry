"""OpenAI-compatible HTTP server for one or more ``.lkm`` files.

    from lkm import LKM, LLM, create_app
    app = create_app([LKM.load("loans.lkm", public_key=KEY)], llm=LLM.ollama())
    # uvicorn module:app --host 0.0.0.0 --port 8095

Endpoints
---------
GET  /health/live, /health/ready
GET  /v1/models
POST /v1/chat/completions          (OpenAI Chat Completions, streaming supported)
POST /lkm/v1/evaluate              (typed rule decision)
POST /lkm/v1/retrieve              (ranked knowledge passages)
GET  /lkm/v1/models/{name}         (goals, fields and self-test summary)
GET  /lkm/v1/models/{name}/capabilities
"""

from __future__ import annotations

import hmac
import json
import math
import time
import uuid
from typing import Any, Iterable, Literal

try:
    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse
    from pydantic import BaseModel, ConfigDict, Field
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "The LKM server needs the 'serve' extra: pip install \"logicfoundry-lkm[serve]\""
    ) from exc

from logicfoundry.compose import stream_chunks

from .llm import LLM
from .model import LKM, AuthorityError, LKMError

VERSION = "1.0.0"


class _Lenient(BaseModel):
    # Generic OpenAI clients send many optional fields (temperature, top_p,
    # max_tokens, user, seed...). An LKM answer does not depend on them, so they
    # are accepted and ignored instead of failing the request.
    model_config = ConfigDict(extra="allow")


class ChatCompletionRequest(_Lenient):
    model: str = Field(min_length=1, max_length=160)
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=100)
    stream: bool = False
    n: int = 1
    response_format: dict[str, Any] | None = None
    thinking: Literal["auto", "fast", "deep", "off"] | None = None
    stream_options: dict[str, Any] | None = None


class EvaluateRequest(_Lenient):
    model: str
    goal: str = Field(min_length=1, max_length=128)
    facts: dict[str, Any] = Field(default_factory=dict)
    as_of: str | None = None
    mode: Literal["inspect", "simulate"] = "inspect"


class RetrieveRequest(_Lenient):
    model: str
    query: str = Field(min_length=1, max_length=12000)
    limit: int = Field(default=8, ge=1, le=100)
    as_of: str | None = None
    concept_type: str | None = None
    tags: list[str] | None = None


class _HTTPError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind


def _approx_tokens(text: str) -> int:
    # The LKM does not tokenize; report a stable estimate (~4 chars per token)
    # so clients that read `usage` keep working.
    return max(1, math.ceil(len(text or "") / 4))


def create_app(
    models: LKM | Iterable[LKM],
    *,
    llm: LLM | None = None,
    api_keys: Iterable[str] | None = None,
    cors_origins: Iterable[str] | None = None,
    strict_model_names: bool = False,
    strict_system: bool = False,
    allow_derived_inputs: bool = False,
    title: str | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    ``api_keys``: when given, every endpoint except ``/health/*`` needs
    ``Authorization: Bearer <key>`` (or ``x-api-key``).
    ``strict_model_names``: reject unknown ``model`` values even when only one
    model is loaded (by default a single loaded model answers any name, which
    keeps clients with a hard-coded model name working).
    ``strict_system``: reject system messages other than the supported
    presentation hints instead of ignoring them.
    ``allow_derived_inputs``: let ``/lkm/v1/evaluate`` accept derived fields
    (such as ``elapsed_days``) directly, as if every call used ``mode="simulate"``.
    """
    loaded = [models] if isinstance(models, LKM) else list(models)
    if not loaded:
        raise ValueError("create_app needs at least one LKM")
    registry: dict[str, LKM] = {}
    for m in loaded:
        if m.name in registry:
            raise ValueError(f"Duplicate model name: {m.name}")
        registry[m.name] = m
    keys = [k for k in (api_keys or []) if k]
    names = ", ".join(registry)
    app = FastAPI(title=title or f"LKM server ({names})", version=VERSION)
    app.state.models = registry
    app.state.llm = llm

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def _error(status: int, message: str, kind: str) -> JSONResponse:
        return JSONResponse(
            {"error": {"message": message, "type": kind, "code": str(status)}},
            status_code=status,
        )

    @app.exception_handler(_HTTPError)
    async def _http_error(_req: Request, exc: _HTTPError):
        return _error(exc.status, exc.message, exc.kind)

    @app.exception_handler(LKMError)
    async def _lkm_error(_req: Request, exc: LKMError):
        if isinstance(exc, AuthorityError):
            return _error(403, str(exc), "permission_error")
        return _error(400, str(exc), "invalid_request_error")

    @app.exception_handler(RequestValidationError)
    async def _validation(_req: Request, exc: RequestValidationError):
        first = (exc.errors() or [{}])[0]
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        return _error(400, f"{loc}: {first.get('msg', 'invalid request')}".strip(": "), "invalid_request_error")

    @app.middleware("http")
    async def _auth(req: Request, call):
        if keys and not req.url.path.startswith("/health/") and req.method != "OPTIONS":
            supplied = req.headers.get("x-api-key") or ""
            auth = req.headers.get("authorization") or ""
            if auth.lower().startswith("bearer "):
                supplied = auth[7:].strip()
            if not any(hmac.compare_digest(supplied.encode(), k.encode()) for k in keys):
                return _error(401, "Invalid or missing API key", "authentication_error")
        return await call(req)

    def pick(name: str) -> LKM:
        if name in registry:
            return registry[name]
        if len(registry) == 1 and not strict_model_names:
            return next(iter(registry.values()))
        raise _HTTPError(404, f"The model '{name}' does not exist. Loaded: {names}", "not_found_error")

    def llm_status(force: bool = False) -> dict[str, Any]:
        if llm is None:
            return {"paired": False, "live": False}
        return {
            "paired": True,
            "model": llm.engine.model_name,
            "url": llm.engine.url,
            "flavor": llm.engine.flavor,
            "thinking": llm.engine.mode,
            "live": llm.is_available(force=force),
        }

    @app.get("/health/live")
    def live():
        return {
            "status": "live",
            "models": [{"id": m.name, "digest": m.digest} for m in registry.values()],
            "runtime": "lkm-python",
            "version": VERSION,
            "llm": llm_status(),
        }

    @app.get("/health/ready")
    def ready():
        return {"status": "ready", "models": list(registry), "llm": llm_status()}

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": m.name,
                    "object": "model",
                    "created": int(m.path.stat().st_mtime) if m.path else 0,
                    "owned_by": "logicfoundry",
                }
                for m in registry.values()
            ],
        }

    @app.get("/v1/models/{name}")
    def get_model(name: str):
        m = pick(name)
        return {"id": m.name, "object": "model", "owned_by": "logicfoundry"}

    @app.get("/lkm/v1/models/{name}")
    def model_info(name: str):
        return pick(name).info()

    @app.get("/lkm/v1/models/{name}/capabilities")
    def capabilities(name: str):
        return pick(name).capabilities()

    @app.post("/lkm/v1/evaluate")
    def eval_endpoint(b: EvaluateRequest):
        m = pick(b.model)
        try:
            mode = "simulate" if allow_derived_inputs else b.mode
            return m.evaluate(b.goal, b.facts, as_of=b.as_of, mode=mode)
        except LKMError:
            raise
        except ValueError as exc:
            raise LKMError(str(exc)) from exc

    @app.post("/lkm/v1/retrieve")
    def retrieve_endpoint(b: RetrieveRequest):
        m = pick(b.model)
        return {
            "digest": m.digest,
            "passages": m.retrieve(
                b.query,
                limit=b.limit,
                as_of=b.as_of,
                concept_type=b.concept_type,
                tags=b.tags,
            ),
        }

    @app.post("/v1/chat/completions")
    def chat(b: ChatCompletionRequest):
        if b.n != 1:
            raise _HTTPError(400, "Only n=1 is supported")
        m = pick(b.model)
        ans = m.chat(
            b.messages,
            llm=llm,
            thinking=b.thinking,
            response_format=b.response_format,
            strict_system=strict_system,
        )
        content = ans.text
        prompt_text = " ".join(
            str(x.get("content") or "") for x in b.messages if isinstance(x, dict)
        )
        usage = {
            "prompt_tokens": _approx_tokens(prompt_text),
            "completion_tokens": _approx_tokens(content),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        lkm_meta = {
            "status": ans.status,
            "goal": ans.goal,
            "citations": ans.citations,
            "missing": ans.missing,
            "llm": ans.llm,
        }
        base = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "model": m.name,
            "created": int(time.time()),
            "system_fingerprint": "lkm-" + m.digest[:12],
        }
        headers = {"X-LKM-Model-Digest": m.digest, "X-LKM-Status": ans.status}
        if not b.stream:
            return JSONResponse(
                {
                    **base,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                    "lkm": lkm_meta,
                },
                headers=headers,
            )

        include_usage = bool((b.stream_options or {}).get("include_usage"))

        def gen():
            def ev(delta, end=None, **extra):
                body = {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": end}],
                    **extra,
                }
                return "data: " + json.dumps(body, ensure_ascii=False) + "\n\n"

            yield ev({"role": "assistant", "content": ""})
            for chunk in stream_chunks(content):
                yield ev({"content": chunk})
            yield ev({}, "stop", lkm=lkm_meta)
            if include_usage:
                yield "data: " + json.dumps(
                    {**base, "object": "chat.completion.chunk", "choices": [], "usage": usage}
                ) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    return app


def serve(
    models: LKM | Iterable[LKM],
    *,
    host: str = "127.0.0.1",
    port: int = 8095,
    log_level: str = "info",
    **kw: Any,
) -> None:
    """Build the app and run it with uvicorn (blocking)."""
    import uvicorn

    uvicorn.run(create_app(models, **kw), host=host, port=port, log_level=log_level)
