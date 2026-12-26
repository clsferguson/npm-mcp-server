"""Issue #2: central recursive redaction of secret-bearing fields.

Pure functions only; the client's chokepoints are ``safe_response_payload``
(response data) and ``redact_preview`` (error text previews).

Audit t_16caea03 (Quinn N1, t_f3c2e0ba): ``redact_preview`` used to slice the
input BEFORE JSON parsing, so any body longer than the preview limit failed to
parse and was returned as an unredacted raw prefix — leaking secret values.
Malformed/non-JSON upstream text was returned raw as well. The corrected
contract: parse and redact the COMPLETE text before truncating, and fail closed
on unparseable text with a credential-free metadata placeholder. Optional
``secret_values`` additionally masks known secret VALUES (configured password,
cached token) embedded inside message strings, not only secret-bearing fields.
"""
from __future__ import annotations

import json
from typing import Any, Iterable

import httpx

from npm_mcp.config import REDACTED, SECRET_KEY_EXACT, SECRET_KEY_SUFFIXES

def is_secret_key(key: str) -> bool:
    """Issue #2: known-secret field classification (case-insensitive)."""
    lowered = str(key).lower()
    return lowered in SECRET_KEY_EXACT or lowered.endswith(SECRET_KEY_SUFFIXES)


def _mask_secret_values(text: str, secret_values: Iterable[str]) -> str:
    """Audit t_16caea03: mask known secret values inside free strings."""
    for secret in secret_values:
        if secret and secret in text:
            text = text.replace(secret, REDACTED)
    return text


def redact(value: Any, secret_values: Iterable[str] = ()) -> Any:
    """Issue #2: central recursive redaction of secret-bearing fields.

    Replaces values of known secret fields with ``REDACTED`` at any nesting
    depth (objects and arrays); every other value — ids, names, domains,
    statuses, error messages — is preserved as a non-sensitive diagnostic.
    When ``secret_values`` is given, occurrences of those secret values are
    also masked inside preserved strings (audit t_16caea03).
    """
    if isinstance(value, dict):
        return {
            key: (REDACTED if is_secret_key(key) else redact(item, secret_values))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item, secret_values) for item in value]
    if isinstance(value, str) and secret_values:
        return _mask_secret_values(value, secret_values)
    return value


def redact_preview(text: str, limit: int = 2000, secret_values: Iterable[str] = ()) -> str:
    """Issue #2: redact an upstream text preview (JSON-aware), then truncate.

    Audit t_16caea03: the COMPLETE text is parsed and redacted BEFORE
    truncation, so oversized JSON cannot leak through an unparseable prefix.
    Text that is not valid JSON fails closed: a fixed credential-free
    placeholder carrying the text length is returned instead of raw free text.
    """
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except ValueError:
        return f"[response text omitted: unparsed, {len(text)} chars]"
    return json.dumps(redact(parsed, secret_values))[:limit]


def safe_response_payload(response: httpx.Response, secret_values: Iterable[str] = ()) -> Any:
    if not response.content:
        return None
    content_type = response.headers.get("content-type", "").lower()
    if "json" in content_type:
        try:
            return redact(response.json(), secret_values)
        except ValueError:
            return {
                "raw_text": redact_preview(response.text, 2000, secret_values),
                "content_type": content_type,
                "invalid_json": True,
            }
    return {
        "raw_text": redact_preview(response.text, 2000, secret_values),
        "content_type": content_type or None,
    }
