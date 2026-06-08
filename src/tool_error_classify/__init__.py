"""tool-error-classify - sort tool exceptions into a closed kind enum.

When a tool errors, the agent loop has to decide what to do:

  - tell the LLM to fix its args (USER_INPUT)
  - retry silently with backoff (RETRYABLE)
  - back off explicitly because we're throttled (RATE_LIMITED)
  - give up and surface to the operator (INTERNAL)
  - stop, no point retrying (AUTH, EXTERNAL_PERMANENT, NOT_FOUND)

`classify(exc)` returns an `ErrorKind` plus a one-line `hint` you can
hand back to the LLM as a tool result.

    from tool_error_classify import classify, ErrorKind

    try:
        result = run_tool(...)
    except Exception as exc:
        info = classify(exc)
        match info.kind:
            case ErrorKind.USER_INPUT:
                return f"tool error: {info.hint}\n{exc}"  # let LLM correct
            case ErrorKind.RATE_LIMITED:
                back_off(seconds=info.retry_after_s or 5)
            case ErrorKind.RETRYABLE:
                retry()
            case ErrorKind.AUTH | ErrorKind.INTERNAL:
                raise  # not the LLM's problem

The classifier looks at:

  1. exception class name (matches a built-in keyword list)
  2. exception's `status_code` (or `response.status_code`) attribute
  3. native Python `OSError` / `TimeoutError` / `ConnectionError`
  4. a user-supplied `custom_classifier(exc) -> ErrorKind | None`

Pass `custom_classifier` for app-specific exceptions; return `None` to
defer to the built-in logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

__version__ = "0.1.0"
__all__ = [
    "ErrorKind",
    "ClassifiedError",
    "classify",
    "DEFAULT_HINTS",
]


class ErrorKind(str, Enum):
    """Closed enum of tool-error categories.

    Inherits from `str` so the values JSON-serialize naturally.
    """

    USER_INPUT = "user_input"
    """Bad args from the LLM. Surface message to the model so it can retry."""

    AUTH = "auth"
    """Authentication or authorization failure. Stop, alert operator."""

    NOT_FOUND = "not_found"
    """Resource doesn't exist. Don't retry; tell LLM to try a different one."""

    RATE_LIMITED = "rate_limited"
    """Throttled. Back off and retry."""

    TIMEOUT = "timeout"
    """Request timed out. Retry with smaller scope or wait."""

    RETRYABLE = "retryable"
    """Transient error. Retry with backoff."""

    EXTERNAL_PERMANENT = "external_permanent"
    """External system is permanently broken for this request. Stop."""

    INTERNAL = "internal"
    """Our own bug. Bubble up; retrying won't help."""

    UNKNOWN = "unknown"
    """Couldn't classify. Try once more then give up."""


DEFAULT_HINTS: dict[ErrorKind, str] = {
    ErrorKind.USER_INPUT: "Your tool arguments are invalid. Check the schema and try again.",
    ErrorKind.AUTH: "Authentication failed. Stop retrying and ask for credentials.",
    ErrorKind.NOT_FOUND: "The resource you asked for does not exist. Try a different one.",
    ErrorKind.RATE_LIMITED: "You are being throttled. Wait before retrying.",
    ErrorKind.TIMEOUT: "The request timed out. Try a smaller scope or wait.",
    ErrorKind.RETRYABLE: "Transient error. Retry with backoff.",
    ErrorKind.EXTERNAL_PERMANENT: "The external system rejected this request and will keep rejecting it.",
    ErrorKind.INTERNAL: "An internal error occurred. This is unlikely to be fixed by retrying.",
    ErrorKind.UNKNOWN: "An unclassified error occurred. Try once more, then give up.",
}


@dataclass(frozen=True)
class ClassifiedError:
    """Result of `classify(exc)`."""

    kind: ErrorKind
    hint: str
    status_code: int | None = None
    retry_after_s: float | None = None


# ---- classification rules ------------------------------------------------


_USER_INPUT_TYPES: tuple[type, ...] = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AssertionError,
    AttributeError,
    LookupError,
)

# (substring, kind) — first match wins. Substring matched in the class name.
_NAME_KEYWORDS: tuple[tuple[str, ErrorKind], ...] = (
    ("RateLimit", ErrorKind.RATE_LIMITED),
    ("ThrottlingException", ErrorKind.RATE_LIMITED),
    ("Timeout", ErrorKind.TIMEOUT),
    ("Unauthorized", ErrorKind.AUTH),
    ("Authentication", ErrorKind.AUTH),
    ("PermissionDenied", ErrorKind.AUTH),
    ("Forbidden", ErrorKind.AUTH),
    ("NotFound", ErrorKind.NOT_FOUND),
    ("DoesNotExist", ErrorKind.NOT_FOUND),
    ("Overloaded", ErrorKind.RETRYABLE),
    ("ServiceUnavailable", ErrorKind.RETRYABLE),
    ("APIConnectionError", ErrorKind.RETRYABLE),
    ("InternalServer", ErrorKind.RETRYABLE),
    ("ServiceQuotaExceeded", ErrorKind.RATE_LIMITED),
    ("ModelStreamErrorException", ErrorKind.RETRYABLE),
    ("BadRequest", ErrorKind.USER_INPUT),
    ("Validation", ErrorKind.USER_INPUT),
    ("InvalidArgument", ErrorKind.USER_INPUT),
)


_STATUS_RULES: dict[int, ErrorKind] = {
    400: ErrorKind.USER_INPUT,
    401: ErrorKind.AUTH,
    403: ErrorKind.AUTH,
    404: ErrorKind.NOT_FOUND,
    405: ErrorKind.USER_INPUT,
    408: ErrorKind.TIMEOUT,
    409: ErrorKind.RETRYABLE,
    410: ErrorKind.EXTERNAL_PERMANENT,
    413: ErrorKind.USER_INPUT,
    414: ErrorKind.USER_INPUT,
    422: ErrorKind.USER_INPUT,
    425: ErrorKind.RETRYABLE,
    429: ErrorKind.RATE_LIMITED,
    500: ErrorKind.RETRYABLE,
    501: ErrorKind.EXTERNAL_PERMANENT,
    502: ErrorKind.RETRYABLE,
    503: ErrorKind.RETRYABLE,
    504: ErrorKind.TIMEOUT,
    529: ErrorKind.RATE_LIMITED,
}


# ---- public API -----------------------------------------------------------


def classify(
    exc: BaseException,
    *,
    custom_classifier: Callable[[BaseException], ErrorKind | None] | None = None,
    hints: dict[ErrorKind, str] | None = None,
) -> ClassifiedError:
    """Map an exception to an `ErrorKind` and a one-line `hint`.

    Args:
        exc: the caught exception.
        custom_classifier: optional callable that gets first dibs. Return
            `None` to defer to the built-in rules.
        hints: optional override of the per-kind hint strings.

    Returns:
        A `ClassifiedError` carrying the kind, the hint, and (when known)
        a status code and a retry-after hint in seconds.
    """
    hint_map = hints or DEFAULT_HINTS

    # 1. Caller's classifier wins.
    if custom_classifier is not None:
        custom_kind = custom_classifier(exc)
        if custom_kind is not None:
            return _make(custom_kind, exc, hint_map)

    # 2. status code (httpx, anthropic, openai, requests-Response all carry this).
    status = _extract_status(exc)
    if isinstance(status, int) and status in _STATUS_RULES:
        return _make(_STATUS_RULES[status], exc, hint_map, status=status)

    # 3. Native Python network/timeout categories.
    if isinstance(exc, TimeoutError):
        return _make(ErrorKind.TIMEOUT, exc, hint_map, status=status)
    if isinstance(exc, ConnectionError):
        return _make(ErrorKind.RETRYABLE, exc, hint_map, status=status)
    if isinstance(exc, OSError):
        return _make(ErrorKind.RETRYABLE, exc, hint_map, status=status)

    # 4. Built-in name keyword.
    name = type(exc).__name__
    for kw, kind in _NAME_KEYWORDS:
        if kw in name:
            return _make(kind, exc, hint_map, status=status)

    # 5. Programming-error-y types from caller code → treat as user input.
    if isinstance(exc, _USER_INPUT_TYPES):
        return _make(ErrorKind.USER_INPUT, exc, hint_map, status=status)

    return _make(ErrorKind.UNKNOWN, exc, hint_map, status=status)


def _make(
    kind: ErrorKind,
    exc: BaseException,
    hint_map: dict[ErrorKind, str],
    *,
    status: int | None = None,
) -> ClassifiedError:
    return ClassifiedError(
        kind=kind,
        hint=hint_map.get(kind, DEFAULT_HINTS[kind]),
        status_code=status,
        retry_after_s=_extract_retry_after(exc),
    )


def _extract_status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        if resp is not None:
            status = getattr(resp, "status_code", None)
    # `bool` is a subclass of `int`; a truthy `status_code` (e.g. `True`)
    # must not be mistaken for HTTP status 1.
    if isinstance(status, bool):
        return None
    if isinstance(status, int):
        return status
    return None


def _extract_retry_after(exc: BaseException) -> float | None:
    """Pull a Retry-After value if the exception (or its response) carries one."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return None
    val = None
    for key in ("Retry-After", "retry-after"):
        try:
            v = headers.get(key) if hasattr(headers, "get") else None
        except Exception:
            v = None
        if v is not None:
            val = v
            break
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None
