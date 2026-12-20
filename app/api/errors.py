"""
One consistent error format for the whole API.

WHY THIS FILE EXISTS
  Whatever goes wrong (wrong token, missing ticket, bad input, unknown URL, a
  crash), the caller gets the same JSON shape from schemas/common.py. The
  handlers below catch each kind of failure and convert it.

SAFETY RULE
  A crash NEVER shows its real message to the caller (it could contain secrets
  or internals). The caller gets a generic message; the details go to the log.
"""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.domain.errors import TrustDeskError
from app.schemas.common import ErrorBody, ErrorResponse

logger = logging.getLogger(__name__)

# The ONLY place that turns our error codes into HTTP numbers.
STATUS_BY_CODE = {
    "not_found": 404,
    "authentication_failed": 401,
    "auth_not_configured": 503,
    "validation_error": 422,
    "guardrail_blocked": 422,  # the rulebook refused the action
    "invalid_state": 409,  # e.g. approving a rejected action
    "action_not_implemented": 501,  # tool in the catalog, no executor in this build
    "ai_provider_error": 502,  # the AI provider failed
    "invalid_model_output": 502,  # the AI answered in an unusable shape
    "ai_provider_timeout": 504,  # the AI provider was too slow
    "ai_provider_rate_limited": 429,  # too many requests / daily token cap
    "ai_not_configured": 503,  # LLM settings missing or wrong
    "internal_error": 500,
}

GENERIC_500_MESSAGE = "Something went wrong on the server."


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, details=details))
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"), headers=headers)


def register_exception_handlers(app: FastAPI) -> None:
    """Plug all the handlers into the app (called once from main.py)."""

    @app.exception_handler(TrustDeskError)
    async def handle_app_error(_request: Request, exc: TrustDeskError) -> JSONResponse:
        status = STATUS_BY_CODE.get(exc.code, 500)
        if status >= 500 and exc.code == "internal_error":
            logger.error("Internal error: %s", exc.message)
            return error_response(500, "internal_error", GENERIC_500_MESSAGE)
        # A 401 must tell the caller which kind of pass is expected.
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        return error_response(status, exc.code, exc.message, exc.details, headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # We list WHICH field is wrong and why, but never echo back what was sent.
        details = [
            {"field": ".".join(str(part) for part in err["loc"]), "message": err["msg"]}
            for err in exc.errors()
        ]
        return error_response(422, "validation_error", "The request is not valid.", details)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Covers unknown URLs (404) and wrong methods (405) raised by the framework itself.
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return error_response(exc.status_code, code, str(exc.detail), headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return error_response(500, "internal_error", GENERIC_500_MESSAGE)
