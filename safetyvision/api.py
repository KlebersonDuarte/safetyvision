"""One local HTTP origin for the dashboard, documentation and image service."""

import asyncio
import hmac
import re
import secrets
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from safetyvision.contracts import ProblemBody, Readiness, Result
from safetyvision.images import Problem, upload
from safetyvision.inference import CATALOG, Engine, analyze
from safetyvision.jobs import Videos
from safetyvision.live import Live, Profile, measured_profile

PREFIX = "/api/v1"
COOKIE = "sv_session"
FORM = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "model_id": {
                            "type": "string",
                            "enum": list(CATALOG),
                            "default": "yolo26s-ppe",
                            "description": "Local model ID from readiness",
                        },
                        "runtime": {"type": "string", "enum": ["pytorch", "onnx"]},
                        "device": {"type": "string", "enum": ["cpu", "cuda"]},
                        "confidence_min": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "default": 0.25,
                        },
                    },
                }
            }
        },
    }
}
DOCS = """<!DOCTYPE html><html lang="en"><head><title>SafetyVision API</title>
<link rel="stylesheet" href="/swagger/swagger-ui.css"></head>
<body style="margin:0"><div id="swagger-ui"></div>
<script src="/swagger/swagger-ui-bundle.js"></script>
<script>
SwaggerUIBundle({url:'/openapi.json',dom_id:'#swagger-ui',validatorUrl:null,
 requestInterceptor:async req=>{
   if(req.method==='POST'){
     const r=await fetch('/api/v1/session',{method:'POST',headers:{'X-SafetyVision':'local'}});
     req.headers['X-SafetyVision']='local';
     req.headers['X-Request-Token']=(await r.json()).token;
   }
   return req;
 },showMutatedRequest:false})
</script></body></html>"""


def failure(problem):
    return JSONResponse(
        dict(
            code=problem.code,
            message=problem.message,
            retryable=problem.status in (409, 500, 503),
            request_id=secrets.token_hex(12),
            **({"revision": problem.revision} if hasattr(problem, "revision") else {}),
        ),
        status_code=problem.status,
    )


def create_app(engine=None, web=Path("web/dist"), live_profile=None):
    engine = engine or Engine()
    reservation = Lock()
    videos = Videos(engine, reservation)
    key = secrets.token_bytes(32)

    def token(sid):
        return hmac.digest(key, sid.encode(), "sha256").hex()

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(engine.start)
        status = await run_in_threadpool(engine.ready, False)
        live.configure(live_profile or measured_profile(status))
        dispatcher = asyncio.create_task(live.serve())
        sweeper = asyncio.create_task(videos.sweep())
        try:
            yield
        finally:
            live.closed = True
            for feed in list(live.feeds.values()):
                live.stop(feed)
            if not live.feeds:
                dispatcher.cancel()
            with suppress(asyncio.CancelledError):
                await dispatcher
            sweeper.cancel()
            with suppress(asyncio.CancelledError):
                await sweeper
            await run_in_threadpool(videos.shutdown)

    live = Live(engine, reservation, Profile())
    app = FastAPI(
        title="SafetyVision",
        version="1.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
        description="Local image review. Results require human interpretation. "
        "Direct clients send X-SafetyVision with value local. Swagger supplies browser headers.",
    )

    @app.middleware("http")
    async def protect(request: Request, call_next):
        headers = request.headers
        origin = headers.get("origin")
        host = headers.get("host", "")
        local = re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?", host)
        if (
            not local
            or len(headers.getlist("host")) != 1
            or (origin is not None and origin != f"http://{host}")
            or headers.get("sec-fetch-site") in ("cross-site", "same-site")
            or request.method == "OPTIONS"
        ):
            result = failure(
                Problem(403, "origin_rejected", "Open the dashboard on this local server.")
            )
        elif request.method in ("POST", "DELETE") and headers.get("x-safetyvision") != "local":
            result = failure(Problem(403, "origin_rejected", "Send the local client header."))
        else:
            result = await call_next(request)
        result.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; connect-src 'self'; "
                "img-src 'self' data: blob:; media-src 'self' blob:; "
                "style-src 'self' 'unsafe-inline'; "
                "script-src 'self'"
                + (" 'unsafe-inline'" if request.url.path == "/docs" else "")
                + "; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            }
        )
        return result

    @app.exception_handler(Problem)
    async def problem(request, error):
        return failure(error)

    def verify(request):
        sid = request.cookies.get(COOKIE)
        if sid is None and "origin" not in request.headers:
            return
        actual = request.headers.get("x-request-token", "")
        if not sid or not actual.isascii() or not hmac.compare_digest(actual, token(sid)):
            raise Problem(403, "session_invalid", "Refresh the local session and retry.")

    @app.post(PREFIX + "/session", include_in_schema=False)
    async def session(request: Request, response: Response):
        sid = request.cookies.get(COOKIE, "")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", sid):
            sid = secrets.token_urlsafe(32)
        response.set_cookie(COOKIE, sid, httponly=True, samesite="strict", path=PREFIX)
        return {"token": token(sid)}

    @app.delete(PREFIX + "/session", include_in_schema=False, status_code=204)
    async def clear(request: Request, response: Response):
        if COOKIE in request.cookies:
            verify(request)
            videos.clear(request.cookies[COOKIE])
            live.clear(request.cookies[COOKIE])
        response.delete_cookie(COOKIE, path=PREFIX)

    @app.get("/docs", include_in_schema=False)
    async def docs():
        return HTMLResponse(DOCS)

    @app.get(PREFIX + "/ready", responses={503: {"model": Readiness}})
    async def ready(response: Response) -> Readiness:
        """List verified local artifacts and devices. Busy and unavailable are distinct."""
        status = await run_in_threadpool(engine.ready, reservation.locked())
        if videos.busy:
            status["busy_mode"] = "video"
        live.describe(status)
        if not status["ready"]:
            response.status_code = 503
        return status

    @app.post(
        PREFIX + "/detect",
        openapi_extra=FORM,
        responses={c: {"model": ProblemBody} for c in (400, 403, 409, 413, 415, 422, 500, 503)},
    )
    async def detect(request: Request) -> Result:
        """Review one JPEG or PNG. Up to 10 MiB and 20 million pixels.

        Boxes use oriented pixel coordinates [left, top, right, bottom]. References are local to
        this frame. Empty PPE frames have zero counts. Person-only models return null reviews
        and counts. Missing detections alone never establish an absence.
        """
        verify(request)
        if not reservation.acquire(blocking=False):
            raise Problem(409, "analysis_busy", "An analysis is running. Retry shortly.")
        try:
            async with asyncio.timeout(30):
                data, mime, options = await upload(request)
            if await request.is_disconnected():
                raise Problem(400, "malformed_request", "Upload interrupted.")
            return await run_in_threadpool(analyze, engine, data, mime, options)
        except Problem:
            raise
        except TimeoutError:
            raise Problem(400, "malformed_request", "The upload timed out.") from None
        except Exception:
            raise Problem(
                500, "inference_failed", "Analysis could not finish. Please retry."
            ) from None
        finally:
            reservation.release()

    app.include_router(videos.router(COOKIE, verify), prefix=PREFIX)
    app.include_router(live.router(COOKIE, verify), prefix=PREFIX)
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="dashboard")
    return app


app = create_app()
