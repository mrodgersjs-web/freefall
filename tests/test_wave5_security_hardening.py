"""Wave 5 security & robustness regression tests (#2071, #2070, #2072, #2073, #2074, #2049)."""

from __future__ import annotations

import asyncio
import ssl
from typing import Iterator

import httpx
import pytest

from freefall import catalog, config
from freefall.config import ConfigError, _checked, _coerce, load_config
from freefall.providers import _http
from freefall.providers.base import ProviderError, blip_delay, next_step
from freefall.redact import MARK, redact
from test_model_blip_retry import run as run_brain_blip

REQ = httpx.Request("POST", "https://api.example.com/v1/chat")


# ------------------------------------------------------------------ #2071
@pytest.mark.parametrize("raw_val", [float("nan"), float("inf"), float("-inf")])
def test_2071_checked_rejects_non_finite_floats(raw_val: float) -> None:
    with pytest.raises(ConfigError, match="finite number"):
        _checked("risk_threshold", 0.6, raw_val)


@pytest.mark.parametrize(
    ("toml_line", "field_name"),
    [
        ("risk_threshold = nan\n", "risk_threshold"),
        ("risk_threshold = inf\n", "risk_threshold"),
        ("risk_threshold = -inf\n", "risk_threshold"),
        ("fps = nan\n", "fps"),
        ("fps = inf\n", "fps"),
    ],
)
def test_2071_toml_rejects_nan_and_inf_floats(tmp_path, toml_line: str, field_name: str) -> None:
    path = tmp_path / "freefall.toml"
    path.write_text(toml_line, encoding="utf-8")
    with pytest.raises(ConfigError, match=f"{field_name}.*finite number"):
        load_config(path)


def test_2071_overrides_reject_nan_and_accept_finite(tmp_path) -> None:
    path = tmp_path / "freefall.toml"
    path.write_text("risk_threshold = 0.75\nfps = 4\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.risk_threshold == 0.75
    assert cfg.fps == 4.0
    with pytest.raises(ConfigError, match="finite number"):
        load_config(path, overrides={"risk_threshold": float("nan")})


# ------------------------------------------------------------------ #2070
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
        ("  Yes  ", True),
        ("0", False),
        ("false", False),
        ("FALSE", False),
        ("no", False),
        ("off", False),
        ("  Off  ", False),
    ],
)
def test_2070_boolean_env_accepts_explicit_spellings(raw: str, expected: bool) -> None:
    assert _coerce(True, raw, "FREEFALL_DRY_RUN") is expected
    assert _coerce(False, raw, "FREEFALL_DRY_RUN") is expected


@pytest.mark.parametrize("bad", ["treu", "ture", "", "maybe", "2", "fales", "enabled"])
@pytest.mark.parametrize("env_name", ["FREEFALL_DRY_RUN", "FREEFALL_CONFIRMATIONS"])
def test_2070_boolean_env_typo_raises_config_error(monkeypatch, tmp_path, env_name: str, bad: str) -> None:
    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "absent.toml"])
    monkeypatch.setenv(env_name, bad)
    with pytest.raises(ConfigError, match=f"{env_name} must be a boolean"):
        load_config()


# ------------------------------------------------------------------ #2072
class _CountingStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.yielded = 0
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._chunks:
            self.yielded += 1
            yield chunk

    def close(self) -> None:
        self.closed = True


def test_2072_catalog_rejects_oversized_content_length_before_reading() -> None:
    stream = _CountingStream([b'{"data":[]}'])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-length": str(catalog.MAX_BYTES + 1)},
            stream=stream,
        )

    with pytest.raises(catalog.CatalogError, match="larger than 16 MB"):
        catalog.fetch("https://catalog.example/models", transport=httpx.MockTransport(handler))
    assert stream.yielded == 0
    assert stream.closed is True


def test_2072_catalog_aborts_stream_once_over_max_bytes() -> None:
    # 32 chunks of 1 MiB each; abort must happen on chunk 17 without consuming chunks 18..32.
    one_mb = b"a" * (1024 * 1024)
    stream = _CountingStream([one_mb] * 32)

    def handler(request: httpx.Request) -> httpx.Response:
        # Lying content-length header must not bypass the streaming cap.
        return httpx.Response(200, headers={"content-length": "100"}, stream=stream)

    with pytest.raises(catalog.CatalogError, match="larger than 16 MB"):
        catalog.fetch("https://catalog.example/models", transport=httpx.MockTransport(handler))
    assert stream.yielded == 17
    assert stream.closed is True


def test_2072_catalog_valid_and_non_json_streams() -> None:
    ok_transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b'{"data":[{"id":"m1"}]}'))
    assert catalog.fetch("https://catalog.example/models", transport=ok_transport) == {"data": [{"id": "m1"}]}

    bad_transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b"<html>oops</html>"))
    with pytest.raises(catalog.CatalogError, match="not JSON"):
        catalog.fetch("https://catalog.example/models", transport=bad_transport)


# ------------------------------------------------------------------ #2073
def test_2073_post_json_raises_typed_provider_error_on_2xx_non_json() -> None:
    echoed_token = "sk-" + "portal" + "1234567890"
    html = f"<html><body>Login required for {echoed_token}</body></html>".encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/empty"):
            return httpx.Response(200, content=b"")
        return httpx.Response(200, headers={"content-type": "text/html"}, content=html)

    async def go() -> tuple[ProviderError, ProviderError]:
        _http._clients.clear()
        loop = asyncio.get_running_loop()
        c = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        _http._clients["https://api.example.com"] = (loop, c)
        try:
            with pytest.raises(ProviderError) as html_err:
                await _http.post_json("https://api.example.com/v1/chat", headers={}, payload={"ok": True})
            with pytest.raises(ProviderError) as empty_err:
                await _http.post_json("https://api.example.com/v1/empty", headers={}, payload={"ok": True})
        finally:
            await c.aclose()
            _http._clients.clear()
        return html_err.value, empty_err.value

    html_err, empty_err = asyncio.run(go())
    assert isinstance(html_err, ProviderError)
    assert html_err.status == 200
    assert "api.example.com" in str(html_err)
    assert "HTTP 200" in str(html_err)
    assert echoed_token not in str(html_err)
    assert MARK in str(html_err)
    assert empty_err.status == 200
    assert "api.example.com" in str(empty_err)


# ------------------------------------------------------------------ #2074
def test_2074_short_proxy_password_scrubbed_outside_url(monkeypatch) -> None:
    short_pw = "".join(["ab", "c1", "23"])  # len 6 < _MIN_SECRET_LEN
    monkeypatch.setenv("https_proxy", f"http://alice:{short_pw}@proxy.example:3128")
    out = redact(f"proxy auth failed for password {short_pw} retry")
    assert short_pw not in out
    assert out == f"proxy auth failed for password {MARK} retry"


def test_2074_short_percent_encoded_proxy_password_and_extra_scrubbed(monkeypatch) -> None:
    encoded = "p%40" + "ss"  # len 6; decoded "p@ss" len 4
    decoded = "p@" + "ss"
    monkeypatch.setenv("HTTPS_PROXY", f"http://u:{encoded}@proxy.example:3128")
    out = redact(f"denied: {decoded} ({encoded})")
    assert decoded not in out and encoded not in out
    assert out == f"denied: {MARK} ({MARK})"

    extra_short = "s3c" + "r3t"
    assert redact(f"leaked {extra_short}!", extra=[extra_short, ""]) == f"leaked {MARK}!"

    # Generic env API keys still keep the 8-char floor so short values don't scrub ordinary words.
    monkeypatch.setenv("OPENAI_API_KEY", "error")
    assert redact("network error occurred") == "network error occurred"


# ------------------------------------------------------------------ #2049
def test_2049_transient_ssl_error_retried_and_cert_error_rejected() -> None:
    bad_mac = ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] ssl/tls alert bad record mac (_ssl.c:2660)")
    assert blip_delay(bad_mac) == 1.0
    assert (next_step(bad_mac) or "").startswith("Check your connection")

    eof_err = ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
    assert blip_delay(eof_err) == 1.0

    write_err = httpx.WriteError("broken pipe", request=REQ)
    assert blip_delay(write_err) == 1.0

    # Permanent TLS verification and client-side protocol bugs must NOT be retried.
    cert_err = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    assert blip_delay(cert_err) is None

    wrapped_cert = httpx.ConnectError("TLS verify failed", request=REQ)
    wrapped_cert.__cause__ = cert_err
    assert blip_delay(wrapped_cert) is None

    assert blip_delay(httpx.UnsupportedProtocol("ftp://bad", request=REQ)) is None
    assert blip_delay(httpx.LocalProtocolError("bad header", request=REQ)) is None


def test_2049_brain_retries_raw_ssl_error_once_and_skips_cert_verify_error() -> None:
    bad_mac = ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] ssl/tls alert bad record mac (_ssl.c:2660)")
    result, provider, _, waits = run_brain_blip(bad_mac, "click 100 200\n", max_turns=1)
    assert len(provider.calls) == 2
    assert waits == [1.0]
    assert result.status != "error", result.error

    cert_err = ssl.SSLCertVerificationError(1, "CERTIFICATE_VERIFY_FAILED")
    result2, provider2, _, waits2 = run_brain_blip(cert_err, 'done "never"\n', max_turns=1)
    assert len(provider2.calls) == 1
    assert waits2 == []
    assert result2.status == "error"


def test_2049_http_discards_poisoned_client_after_ssl_error() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] ssl/tls alert bad record mac")

    async def go() -> tuple[bool, bool, bool]:
        _http._clients.clear()
        loop = asyncio.get_running_loop()
        bad_post_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_handler))
        pool_key = "https://api.example.com"
        _http._clients[pool_key] = (loop, bad_post_client)
        with pytest.raises(ssl.SSLError):
            await _http.post_json(f"{pool_key}/v1/chat", headers={}, payload={"x": 1})
        post_evicted = pool_key not in _http._clients
        post_closed = bad_post_client.is_closed

        bad_sse_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_handler))
        _http._clients[pool_key] = (loop, bad_sse_client)
        with pytest.raises(ssl.SSLError):
            async for _ in _http.sse_json(f"{pool_key}/v1/stream", headers={}, payload={"x": 1}):
                pass
        sse_evicted = pool_key not in _http._clients and bad_sse_client.is_closed
        _http._clients.clear()
        return post_evicted, post_closed, sse_evicted

    post_evicted, post_closed, sse_evicted = asyncio.run(go())
    assert post_evicted is True
    assert post_closed is True
    assert sse_evicted is True
