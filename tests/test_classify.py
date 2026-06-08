"""Tests for tool_error_classify."""

from __future__ import annotations

import pytest

from tool_error_classify import DEFAULT_HINTS, ClassifiedError, ErrorKind, classify


# ---- fake error helpers --------------------------------------------------


def _err(name: str, status: int | None = None, headers: dict | None = None):
    """Construct an exception with a given class name and optional status code."""
    cls = type(name, (Exception,), {})
    err = cls("simulated")
    if status is not None:
        err.status_code = status  # type: ignore[attr-defined]
    if headers is not None:

        class _Resp:
            pass

        resp = _Resp()
        resp.status_code = status  # type: ignore[attr-defined]
        resp.headers = headers
        err.response = resp  # type: ignore[attr-defined]
    return err


# ---- ErrorKind shape -----------------------------------------------------


def test_error_kind_is_str_enum():
    assert ErrorKind.USER_INPUT.value == "user_input"
    # JSON-friendly: usable as str directly
    assert str(ErrorKind.USER_INPUT.value) == "user_input"


def test_classify_returns_classified_error():
    out = classify(ValueError("x"))
    assert isinstance(out, ClassifiedError)
    assert out.kind == ErrorKind.USER_INPUT
    assert out.hint  # non-empty


# ---- status-code rules ---------------------------------------------------


@pytest.mark.parametrize(
    "status, kind",
    [
        (400, ErrorKind.USER_INPUT),
        (401, ErrorKind.AUTH),
        (403, ErrorKind.AUTH),
        (404, ErrorKind.NOT_FOUND),
        (408, ErrorKind.TIMEOUT),
        (409, ErrorKind.RETRYABLE),
        (410, ErrorKind.EXTERNAL_PERMANENT),
        (422, ErrorKind.USER_INPUT),
        (425, ErrorKind.RETRYABLE),
        (429, ErrorKind.RATE_LIMITED),
        (500, ErrorKind.RETRYABLE),
        (501, ErrorKind.EXTERNAL_PERMANENT),
        (502, ErrorKind.RETRYABLE),
        (503, ErrorKind.RETRYABLE),
        (504, ErrorKind.TIMEOUT),
        (529, ErrorKind.RATE_LIMITED),
    ],
)
def test_status_code_drives_kind(status, kind):
    e = _err("HttpError", status=status)
    out = classify(e)
    assert out.kind == kind
    assert out.status_code == status


def test_status_via_response_attribute():
    e = _err("APIError", status=429, headers={"Retry-After": "30"})
    out = classify(e)
    assert out.kind == ErrorKind.RATE_LIMITED
    assert out.retry_after_s == 30.0


# ---- name-keyword rules --------------------------------------------------


@pytest.mark.parametrize(
    "name, kind",
    [
        ("RateLimitError", ErrorKind.RATE_LIMITED),
        ("ThrottlingException", ErrorKind.RATE_LIMITED),
        ("RequestTimeout", ErrorKind.TIMEOUT),
        ("UnauthorizedError", ErrorKind.AUTH),
        ("AuthenticationError", ErrorKind.AUTH),
        ("PermissionDenied", ErrorKind.AUTH),
        ("ForbiddenError", ErrorKind.AUTH),
        ("NotFoundError", ErrorKind.NOT_FOUND),
        ("DoesNotExist", ErrorKind.NOT_FOUND),
        ("OverloadedError", ErrorKind.RETRYABLE),
        ("ServiceUnavailableError", ErrorKind.RETRYABLE),
        ("APIConnectionError", ErrorKind.RETRYABLE),
        ("InternalServerError", ErrorKind.RETRYABLE),
        ("ValidationError", ErrorKind.USER_INPUT),
        ("InvalidArgumentError", ErrorKind.USER_INPUT),
        ("BadRequest", ErrorKind.USER_INPUT),
    ],
)
def test_class_name_drives_kind(name, kind):
    out = classify(_err(name))
    assert out.kind == kind, f"{name} → {out.kind} (expected {kind})"


# ---- native python exceptions --------------------------------------------


def test_timeout_error_is_timeout():
    assert classify(TimeoutError("slow")).kind == ErrorKind.TIMEOUT


def test_connection_error_is_retryable():
    assert classify(ConnectionError("bad net")).kind == ErrorKind.RETRYABLE


def test_os_error_is_retryable():
    assert classify(OSError("disk?")).kind == ErrorKind.RETRYABLE


@pytest.mark.parametrize(
    "exc", [ValueError("x"), TypeError("x"), KeyError("x"), IndexError(0)]
)
def test_programming_errors_are_user_input(exc):
    assert classify(exc).kind == ErrorKind.USER_INPUT


# ---- unknown fallback ----------------------------------------------------


def test_unknown_fallback():
    e = _err("SomethingTotallyNovel")
    assert classify(e).kind == ErrorKind.UNKNOWN


def test_unknown_returns_default_hint():
    out = classify(_err("SomethingTotallyNovel"))
    assert "unclassified" in out.hint.lower()


# ---- custom classifier ---------------------------------------------------


def test_custom_classifier_overrides_default():
    def my_cls(exc):
        if "MySpecialException" in type(exc).__name__:
            return ErrorKind.INTERNAL
        return None

    e = _err("MySpecialException")
    out = classify(e, custom_classifier=my_cls)
    assert out.kind == ErrorKind.INTERNAL


def test_custom_classifier_none_falls_through():
    def my_cls(exc):
        return None

    e = _err("RateLimitError")
    out = classify(e, custom_classifier=my_cls)
    assert out.kind == ErrorKind.RATE_LIMITED


# ---- hints override ------------------------------------------------------


def test_custom_hint_used():
    out = classify(
        ValueError("bad"),
        hints={ErrorKind.USER_INPUT: "CUSTOM HINT"},
    )
    assert out.hint == "CUSTOM HINT"


def test_partial_hint_override_falls_back_to_default():
    # Only USER_INPUT is overridden; an AUTH error should still get a hint.
    out = classify(
        _err("UnauthorizedError"),
        hints={ErrorKind.USER_INPUT: "CUSTOM HINT"},
    )
    assert out.kind == ErrorKind.AUTH
    assert out.hint == DEFAULT_HINTS[ErrorKind.AUTH]


# ---- precedence rules ----------------------------------------------------


def test_custom_classifier_beats_status_code():
    # custom_classifier runs first, even when a status code would also match.
    def my_cls(exc):
        return ErrorKind.INTERNAL

    e = _err("HttpError", status=429)
    out = classify(e, custom_classifier=my_cls)
    assert out.kind == ErrorKind.INTERNAL


def test_status_code_beats_name_keyword():
    # A 404 status wins over a name that would otherwise classify differently.
    e = _err("RateLimitError", status=404)
    out = classify(e)
    assert out.kind == ErrorKind.NOT_FOUND
    assert out.status_code == 404


def test_unmapped_status_code_falls_through_to_name():
    # 418 is not in the status table, so the name keyword decides.
    e = _err("RateLimitError", status=418)
    out = classify(e)
    assert out.kind == ErrorKind.RATE_LIMITED


# ---- retry-after --------------------------------------------------------


def test_retry_after_parsed_from_response_headers():
    e = _err("APIError", status=429, headers={"Retry-After": "12"})
    out = classify(e)
    assert out.retry_after_s == 12.0


def test_retry_after_lowercase_header():
    e = _err("APIError", status=429, headers={"retry-after": "5"})
    out = classify(e)
    assert out.retry_after_s == 5.0


def test_retry_after_absent_is_none():
    out = classify(_err("APIError", status=429))
    assert out.retry_after_s is None


def test_retry_after_non_numeric_is_none():
    e = _err("APIError", status=429, headers={"Retry-After": "tomorrow"})
    assert classify(e).retry_after_s is None


# ---- status-code edge cases ---------------------------------------------


def test_bool_status_code_is_not_treated_as_status():
    # `bool` subclasses `int`; a truthy `status_code` attribute must not be
    # mistaken for HTTP status 1 and must not leak into `status_code`.
    e = _err("RateLimitError")
    e.status_code = True  # type: ignore[attr-defined]
    out = classify(e)
    # Falls through to the name keyword instead of the status table.
    assert out.kind == ErrorKind.RATE_LIMITED
    assert out.status_code is None
