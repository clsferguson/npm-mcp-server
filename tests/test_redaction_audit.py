"""Audit t_16caea03: credential leaks in error previews and adjacent outputs.

Quinn's N1 (t_f3c2e0ba) reproduced large JSON leaking secrets: ``redact_preview``
sliced the input BEFORE JSON parsing, so any body longer than the preview limit
failed to parse and was returned as an unredacted raw prefix. Malformed /
non-JSON upstream text was returned raw as well. These tests pin the corrected
contract using synthetic sentinels only (no live NPM, no real secrets):

- oversized valid JSON: parsed and redacted in full, truncated AFTER redaction
- malformed/non-JSON text: fail closed to a metadata-only placeholder
- nested + case-insensitive secret field families (exact names and suffixes)
- configured-secret values embedded inside message strings
- both ``safe_response_payload`` content-type branches
- the auth-failure preview path (1000-char limit) and the generic request path
- typed AND meta-mode dispatch parity, plus unchanged small-body contracts

Note: an oversized preview is truncated mid-JSON, so assertions use substring
checks on the deterministic ``json.dumps`` format rather than re-parsing.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from conftest import FAKE_PASSWORD, load_server

# Unique sentinel: must differ from the "***" mask so containment checks
# distinguish a leaked raw value from a correctly masked field.
SECRET = "audit-leak-sentinel-7f3a"


@pytest.fixture
def client(fake_npm):
    server = load_server()
    server._CLIENT = httpx.Client(transport=fake_npm.transport())
    yield server
    server._close_client()


def test_oversized_json_error_preview_masks_secret(client, fake_npm):
    """N1 reproduction: valid JSON with a secret field, total length > limit."""
    body = {"error": "boom", "password": SECRET, "padding": "x" * 3000}
    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = (500, body)
    result = client.npm_list_proxy_hosts()
    assert result["ok"] is False
    preview = result["response_preview"]
    assert SECRET not in preview, "secret leaked through the raw truncated prefix"
    assert '"password": "***"' in preview  # masked in place
    assert '"error": "boom"' in preview  # diagnostics preserved
    assert len(preview) <= 2000


def test_nested_case_insensitive_secret_fields_in_oversized_json(client, fake_npm):
    body = {
        "error": "boom",
        "PASSWORD": SECRET,  # case-insensitive exact name
        "meta": {"db_password": SECRET, "auth_secret": SECRET, "keep": "visible"},
        "items": [{"TOKEN": SECRET}, {"api_key": SECRET}],
        "padding": "y" * 3000,
    }
    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = (500, body)
    result = client.npm_list_proxy_hosts()
    preview = result["response_preview"]
    assert SECRET not in preview
    for masked in ('"PASSWORD": "***"', '"db_password": "***"', '"auth_secret": "***"',
                   '"TOKEN": "***"', '"api_key": "***"', '"keep": "visible"'):
        assert masked in preview
    assert len(preview) <= 2000


def test_malformed_json_preview_fails_closed():
    """Non-JSON upstream text must not be returned as credential-bearing free text."""
    raw = f"<html><body>proxy error for {SECRET} at node 7</body></html>"

    # FakeNPM's MockTransport adapter serializes payloads as JSON, so inject a
    # genuinely raw body through a dedicated transport for this probe.
    server = load_server()

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tokens":
            return httpx.Response(200, json={"token": "fake-jwt-audit"}, headers={"content-type": "application/json"})
        return httpx.Response(500, text=raw, headers={"content-type": "text/html"})

    server._CLIENT = httpx.Client(transport=httpx.MockTransport(handle))
    result = server.npm_list_proxy_hosts()
    server._close_client()
    assert result["ok"] is False
    assert result["status_code"] == 500
    preview = result["response_preview"]
    assert SECRET not in preview, "raw malformed text leaked the secret"
    assert "omitted" in preview  # fail-closed placeholder, not free text
    assert str(len(raw)) in preview  # safe diagnostic metadata preserved


def test_embedded_secret_value_in_small_json_message(client, fake_npm):
    """The configured password embedded in a plain message string is masked."""
    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = (
        200,
        {"msg": f"credential check failed for {FAKE_PASSWORD} on node 5"},
    )
    result = client.npm_list_proxy_hosts()
    assert result["ok"] is True
    dumped = json.dumps(result)
    assert FAKE_PASSWORD not in dumped, "configured password leaked inside a message string"
    assert "***" in dumped  # masked in place, diagnostics preserved


def test_safe_response_payload_content_type_mismatch(client, fake_npm):
    """Both mismatch branches of safe_response_payload stay credential-free."""
    server = load_server()
    # JSON content type, invalid JSON body: raw_text must fail closed.
    raw = f"{SECRET} and more text {{{{ not json"
    resp_json_ctype = httpx.Response(200, text=raw, headers={"content-type": "application/json"})
    data = server._safe_response_payload(resp_json_ctype)
    assert data["invalid_json"] is True
    assert data["content_type"] == "application/json"
    assert SECRET not in data["raw_text"]

    # text/html content type carrying oversized JSON-shaped body.
    big = {"token": SECRET, "padding": "z" * 3000}
    resp_html_ctype = httpx.Response(
        200, text=json.dumps(big), headers={"content-type": "text/html; charset=utf-8"}
    )
    data = server._safe_response_payload(resp_html_ctype)
    assert SECRET not in data["raw_text"]
    assert '"token": "***"' in data["raw_text"]
    assert len(data["raw_text"]) <= 2000

    # Empty body contract unchanged.
    assert server._safe_response_payload(httpx.Response(204)) is None
    server._close_client()


def test_auth_failure_preview_path_is_leak_free(client, fake_npm):
    """The /tokens HTTPStatusError path previews with a 1000-char limit."""
    fake_npm.overrides[("POST", "/api/tokens")] = (
        401,
        {"error": "auth failed", "password": SECRET, "padding": "w" * 2000},
    )
    result = client._authenticate()
    assert result["ok"] is False
    assert "rejected the configured credentials" in result["message"]
    assert result["status_code"] == 401
    preview = result["response_preview"]
    assert SECRET not in preview
    assert '"password": "***"' in preview
    assert '"error": "auth failed"' in preview
    assert len(preview) <= 1000


def test_meta_mode_preview_parity(fake_npm):
    """Meta-mode npm_call dispatches through the same redaction chokepoints."""
    server = load_server(MCP_META_TOOLS="true")
    server._CLIENT = httpx.Client(transport=fake_npm.transport())
    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = (
        500,
        {"error": "boom", "password": SECRET, "padding": "x" * 3000},
    )
    tool = server.mcp._tool_manager._tools["npm_call"]
    res = asyncio.run(tool.fn(tool="npm_list_proxy_hosts", args={}))
    server._close_client()
    assert res["ok"] is False
    dumped = json.dumps(res, default=str)
    assert SECRET not in dumped, "secret leaked in the meta-mode result envelope"
    assert FAKE_PASSWORD not in dumped
    assert server._TOKEN not in dumped


def test_small_json_preview_contract_unchanged(client, fake_npm):
    """Regression guard: sub-limit redacted-JSON preview behaviour is intact."""
    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = (
        500,
        {"error": "kaboom", "debug": {"password": "leaked-in-error", "token": "t"}},
    )
    result = client.npm_list_proxy_hosts()
    preview = json.loads(result["response_preview"])
    assert preview["debug"]["password"] == "***"
    assert preview["debug"]["token"] == "***"
    assert preview["error"] == "kaboom"


def test_empty_preview_returns_empty():
    server = load_server()
    assert server._redact_preview("") == ""


# --- Audit t_ad817b8b (Quinn F1): issued-token echo in free text ------------
# request() snapshotted secret values BEFORE the auth loop, so the token issued
# inside authenticate() was never masked when upstream echoed it inside a
# non-secret message string. These probes pin the corrected contract (ports of
# Quinn's q4/q10/q12/q4b shapes; FakeNPM tokens are synthetic fake-jwt-<n>).

def _echo_bearer_override(server, method, path, query, body, bearer):
    token = (bearer or "").split()[-1]
    return 200, {"msg": f"session {token} ok"}


def test_issued_token_echo_first_request_masked(client, fake_npm):
    """Just-issued bearer token echoed in msg on the FIRST request is masked."""
    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = _echo_bearer_override
    result = client.npm_list_proxy_hosts()
    assert result["ok"] is True
    dumped = json.dumps(result)
    assert "fake-jwt-1" not in dumped, "just-issued bearer token leaked in message"
    assert "***" in dumped  # masked in place, diagnostics preserved


def test_retry_path_reissued_token_echo_masked(client, fake_npm):
    """401 -> forced re-auth -> the NEW token echoed in the retry is masked."""
    def override(server, method, path, query, body, bearer):
        token = (bearer or "").split()[-1]
        if token == "fake-jwt-1":
            return 401, {"error": "unauthenticated"}
        return 200, {"msg": f"new session {token} ok"}

    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = override
    result = client.npm_list_proxy_hosts()
    assert result["ok"] is True, "retry boundary regressed"
    dumped = json.dumps(result)
    assert "fake-jwt-2" not in dumped, "re-issued token leaked in message"
    assert "***" in dumped


def test_cached_token_echo_second_request_masked(client, fake_npm):
    """Control: after the token is cached, the same echo stays masked."""
    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = _echo_bearer_override
    client.npm_list_proxy_hosts()  # establishes cached token fake-jwt-1
    result = client.npm_list_proxy_hosts()
    dumped = json.dumps(result)
    assert "fake-jwt-1" not in dumped, "cached token leaked in message"
    assert "***" in dumped


def test_meta_mode_issued_token_echo_parity(fake_npm):
    """Meta-mode npm_call parity for the issued-token echo edge."""
    server = load_server(MCP_META_TOOLS="true")
    server._CLIENT = httpx.Client(transport=fake_npm.transport())
    fake_npm.overrides[("GET", "/api/nginx/proxy-hosts")] = _echo_bearer_override
    tool = server.mcp._tool_manager._tools["npm_call"]
    res = asyncio.run(tool.fn(tool="npm_list_proxy_hosts", args={}))
    server._close_client()
    dumped = json.dumps(res, default=str)
    assert "fake-jwt-1" not in dumped, "meta envelope leaked the bearer token"
    assert "***" in dumped