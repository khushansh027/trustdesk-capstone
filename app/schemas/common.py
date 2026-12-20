"""
Shapes shared by many routes: the standard error format.

WHY THIS FILE EXISTS
  Every failure in the API (wrong token, missing ticket, bad input, crash) has
  the SAME shape, so whoever calls the API never has to guess:

      {"error": {"code": "not_found", "message": "...", "details": null}}
"""

from typing import Any

from pydantic import BaseModel


class ErrorBody(BaseModel):
    code: str  # short, stable name a program can check, e.g. "not_found"
    message: str  # sentence a person can read
    details: list[dict[str, Any]] | None = None  # extra info, e.g. which field was wrong


class ErrorResponse(BaseModel):
    error: ErrorBody
