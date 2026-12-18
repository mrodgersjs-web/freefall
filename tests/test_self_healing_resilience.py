"""Wave 18 self-healing resilience tests:
- CDP WebSocket idempotent reconnect, tab re-attachment (exact + URL/title fallback),
  navigation/crash classification, bounded backoff, and live loopback WS reconnect.
- Jittered circuit breakers (CLOSED/OPEN/HALF_OPEN) across all 7 RIG/Google endpoints.
- `freefall doctor` CLI (--json & --fleet) with strict zero-secret-exposure guarantee.
- 100-step zero-leak soak asserting zero leaked sockets and zero leaked asyncio tasks.
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from freefall import cli
from freefall.config import Config
from freefall.live.cdp_reconnect import (
    CdpReconnectController,
    ReconnectPolicy,
    classify_cdp_disconnect,
    is_recoverable_cdp_error,
)
from freefall.live.jev_browser import BrowserTab, JevBrowserBridge
from freefall.resilience import (
    DEFAULT_FLEET_ENDPOINTS,
    CircuitBreaker,
    CircuitState,
    FleetCircuitRegistry,
    collect_doctor_diagnostics,
)


@dataclass
class _SocketLedger:
    opened: int = 0
    closed: int = 0
    active: int = 0
    max_active: int = 0

    def open_one(self) -> None:
        self.opened += 1
        self.active += 1
        if self.active > self.max_active:
            self.max_active = self.active

    def close_one(self) -> None:
        if self.active > 0:
            self.active -= 1
            self.closed += 1


class _FakeBridge:
    """Deterministic in-memory JevBrowserBridge stand-in with strict socket tracking."""

    def __init__(self, tabs: list[BrowserTab], *, fail_attach_first: int = 0, connect_delay_s: float = 0.0):
        self.timeout_s = 0.25
        self.tabs = list(tabs)
        self.fail_attach_first = fail_attach_first
        self.connect_delay_s = connect_delay_s
        self.ledger = _SocketLedger()
        self._connected = False
        self._active_tab: BrowserTab | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def active_tab(self) -> BrowserTab | None:
        return self._active_tab

    def drop_socket(self) -> None:
        if self._connected:
            self.ledger.close_one()
        self._connected = False

    async def list_tabs(self, *, browser: str | None = None, include_internal: bool = False) -> list[BrowserTab]:
        if browser:
            return [t for t in self.tabs if t.browser == browser]
        return list(self.tabs)

    async def find_tab(self, query: str, *, browser: str | None = None, min_score: float = 0.4) -> BrowserTab | None:
        q = query.lower()
        for t in await self.list_tabs(browser=browser):
            if q in t.url.lower() or q in t.title.lower():
                return t
        return None

    async def activate_tab(self, target_id: str, *, activate_in_browser: bool = True) -> BrowserTab | None:
        if self.connect_delay_s > 0:
            await asyncio.sleep(self.connect_delay_s)
        if self.fail_attach_first > 0:
            self.fail_attach_first -= 1
            raise ConnectionError("transient cdp handshake failure")
        for t in self.tabs:
            if t.target_id == target_id:
                await self.close()
                self.ledger.open_one()
                self._connected = True
                self._active_tab = t
                return t
        return None

    async def close(self) -> None:
        if self._connected:
            self.ledger.close_one()
            self._connected = False


# ---------------------------------------------------------------------------
# 1. CDP reconnect classification, backoff, re-attachment, idempotency
# ---------------------------------------------------------------------------


def test_disconnect_classification_and_recoverability():
    assert classify_cdp_disconnect(RuntimeError("Execution context was destroyed")) == "navigation"
    assert classify_cdp_disconnect("frame was detached during eval") == "navigation"
    assert classify_cdp_disconnect(RuntimeError("Inspector.targetCrashed")) == "crash"
    assert classify_cdp_disconnect("Target.targetDestroyed") == "crash"
    assert classify_cdp_disconnect(TimeoutError("cdp read timed out")) == "timeout"
    assert classify_cdp_disconnect(ConnectionResetError("broken pipe")) == "socket_closed"

    assert is_recoverable_cdp_error(RuntimeError("Inspector.targetCrashed")) is True
    assert is_recoverable_cdp_error(RuntimeError("Execution context was destroyed")) is True
    assert is_recoverable_cdp_error(ConnectionError("socket closed")) is True
    assert is_recoverable_cdp_error(ValueError("bad user argument")) is False


def test_reconnect_policy_bounded_exponential_backoff():
    pol = ReconnectPolicy(base_delay_s=0.05, max_delay_s=0.4, max_retries=6, jitter_ratio=0.2)
    rng = random.Random(42)
    delays = [pol.delay_s(attempt, rng=rng) for attempt in range(1, 10)]
    for d in delays:
        assert 0.0 <= d <= pol.max_delay_s
    # Later attempts saturate at max_delay_s (never unbounded).
    assert max(delays[-3:]) <= 0.4
    assert min(delays[-3:]) >= 0.4 * 0.8 - 1e-6


def test_cdp_reconnect_exact_and_crash_fallback_reattach():
    async def _run():
        tab_v1 = BrowserTab(
            target_id="tab-orig-1",
            title="Checkout",
            url="https://shop.example/checkout",
            ws_url="ws://127.0.0.1:9222/devtools/page/tab-orig-1",
            browser="chrome",
        )
        bridge = _FakeBridge([tab_v1])
        ctrl = CdpReconnectController(
            bridge,  # type: ignore[arg-type]
            policy=ReconnectPolicy(base_delay_s=0.001, max_delay_s=0.01, max_retries=3),
            rng=random.Random(7),
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        await bridge.activate_tab("tab-orig-1")
        ctrl.remember_tab(tab_v1)

        # Case A: Navigation destroys execution context -> exact target_id re-attach succeeds.
        calls = 0

        async def nav_op() -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                bridge.drop_socket()
                raise RuntimeError("Execution context was destroyed")
            return "nav-ok"

        assert await ctrl.call_with_reconnect(nav_op) == "nav-ok"
        assert ctrl.last_disconnect_reason == "navigation"
        assert ctrl.stats["target_reattached_exact"] == 1
        assert bridge.ledger.active == 1

        # Case B: Renderer crash replaces target_id -> URL fallback re-attaches seamlessly.
        tab_v2 = BrowserTab(
            target_id="tab-reborn-2",
            title="Checkout",
            url="https://shop.example/checkout",
            ws_url="ws://127.0.0.1:9222/devtools/page/tab-reborn-2",
            browser="chrome",
        )
        bridge.tabs = [tab_v2]
        crash_calls = 0

        async def crash_op() -> str:
            nonlocal crash_calls
            crash_calls += 1
            if crash_calls == 1:
                bridge.drop_socket()
                raise RuntimeError("Inspector.targetCrashed")
            return f"recovered:{bridge.active_tab.target_id if bridge.active_tab else ''}"

        assert await ctrl.call_with_reconnect(crash_op) == "recovered:tab-reborn-2"
        assert ctrl.last_disconnect_reason == "crash"
        assert ctrl.stats["target_reattached_fallback"] == 1
        assert ctrl.last_target_id == "tab-reborn-2"

        await ctrl.close()
        assert bridge.ledger.active == 0
        assert bridge.ledger.max_active == 1

    asyncio.run(_run())


def test_cdp_reconnect_idempotent_coalescing_under_concurrency():
    async def _run():
        tab = BrowserTab(
            target_id="tab-shared",
            title="Dashboard",
            url="https://app.example/dash",
            ws_url="ws://127.0.0.1:9222/devtools/page/tab-shared",
            browser="aside",
        )
        bridge = _FakeBridge([tab], fail_attach_first=1, connect_delay_s=0.015)
        ctrl = CdpReconnectController(
            bridge,  # type: ignore[arg-type]
            policy=ReconnectPolicy(base_delay_s=0.001, max_delay_s=0.01, max_retries=4),
            rng=random.Random(1),
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        ctrl.remember_tab(tab)

        results = await asyncio.gather(*(ctrl.reconnect(reason="socket_closed") for _ in range(6)))
        assert all(r is not None and r.target_id == "tab-shared" for r in results)
        assert ctrl.stats["reconnect_calls"] == 6
        assert ctrl.stats["reconnect_successes"] == 1
        assert ctrl.stats["coalesced_calls"] == 5
        assert bridge.ledger.max_active == 1
        assert bridge.ledger.active == 1

        await ctrl.close()
        assert bridge.ledger.active == 0

    asyncio.run(_run())


def test_cdp_reconnect_live_loopback_websocket():
    """Live loopback websockets server: first eval drops socket; controller reconnects and succeeds."""
    websockets = pytest.importorskip("websockets")

    async def _run():
        connections = 0

        async def handler(ws):
            nonlocal connections
            connections += 1
            conn_num = connections
            async for raw in ws:
                req = json.loads(raw)
                if conn_num == 1:
                    await ws.close(code=1011, reason="Inspector.targetCrashed")
                    return
                await ws.send(json.dumps({"id": req["id"], "result": {"ok": True, "conn": conn_num}}))

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            ws_url = f"ws://127.0.0.1:{port}/devtools/page/live-1"
            tab = BrowserTab(
                target_id="live-1",
                title="Live Test",
                url="https://live.local/test",
                ws_url=ws_url,
                browser="chrome",
                port=port,
            )
            bridge = JevBrowserBridge(timeout_s=0.5)

            async def _fake_list_tabs(*, browser=None, include_internal=False):
                bridge._tabs_cache[tab.target_id] = tab
                return [tab]

            bridge.list_tabs = _fake_list_tabs  # type: ignore[method-assign]
            await bridge.activate_tab("live-1", activate_in_browser=False)

            ctrl = CdpReconnectController(
                bridge,
                policy=ReconnectPolicy(base_delay_s=0.005, max_delay_s=0.05, max_retries=3),
                rng=random.Random(3),
            )
            ctrl.remember_tab(tab)

            res = await ctrl.call_with_reconnect(lambda: bridge._cdp("Runtime.evaluate", {"expression": "1+1"}))
            assert res == {"ok": True, "conn": 2}
            assert connections == 2
            assert ctrl.stats["reconnect_successes"] == 1
            assert ctrl.open_socket_count == 1

            await ctrl.close()
            assert ctrl.open_socket_count == 0

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Circuit breakers across all 7 fleet + Google endpoints
# ---------------------------------------------------------------------------


def test_fleet_registry_covers_all_seven_endpoints_and_failover():
    expected = {
        "blackwell:8111",
        "blackwell:8112",
        "rig-vision:8301",
        "clef-full:18121",
        "google-jev",
        "gemini-live-duplex-1",
        "gemini-4-live",
    }
    assert set(DEFAULT_FLEET_ENDPOINTS.keys()) == expected

    reg = FleetCircuitRegistry(failure_threshold=2, recovery_timeout_s=5.0, jitter_ratio=0.2, rng=random.Random(9))
    assert reg.pick_healthy(["blackwell:8111", "blackwell:8112"], now=100.0) == "blackwell:8111"

    b8111 = reg.get("blackwell:8111")
    b8111.record_failure("conn refused", now=100.0)
    assert b8111.state(now=100.0) is CircuitState.CLOSED
    b8111.record_failure("conn refused", now=100.5)
    assert b8111.state(now=100.5) is CircuitState.OPEN
    # Cooldown must be jittered within [4.0, 6.0]s around 5.0s
    cooldown = b8111.next_probe_at - b8111.opened_at
    assert 4.0 <= cooldown <= 6.0

    # Immediate failover to secondary :8112
    assert reg.pick_healthy(["blackwell:8111", "blackwell:8112"], now=101.0) == "blackwell:8112"

    # After cooldown -> HALF_OPEN -> success -> CLOSED
    t_half = b8111.next_probe_at + 0.01
    assert b8111.state(now=t_half) is CircuitState.HALF_OPEN
    assert reg.pick_healthy(["blackwell:8111", "blackwell:8112"], now=t_half) == "blackwell:8111"
    b8111.record_success(latency_ms=2.1, now=t_half)
    assert b8111.state(now=t_half) is CircuitState.CLOSED
    assert ("CLOSED", "OPEN") in b8111.transitions
    assert ("OPEN", "HALF_OPEN") in b8111.transitions
    assert ("HALF_OPEN", "CLOSED") in b8111.transitions

    # HALF_OPEN failure snaps straight back to OPEN; voice failover duplex -> gemini-4-live
    duplex = reg.get("gemini-live-duplex-1")
    duplex.record_failure("ws 503", now=200.0)
    duplex.record_failure("ws 503", now=200.1)
    assert duplex.state(now=200.1) is CircuitState.OPEN
    assert reg.pick_healthy(["gemini-live-duplex-1", "gemini-4-live"], now=200.2) == "gemini-4-live"
    t_retry = duplex.next_probe_at + 0.01
    assert duplex.state(now=t_retry) is CircuitState.HALF_OPEN
    duplex.record_failure("still 503", now=t_retry)
    assert duplex.state(now=t_retry) is CircuitState.OPEN
    assert ("HALF_OPEN", "OPEN") in duplex.transitions


def test_fleet_probe_all_uses_zero_cloud_http_calls(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-TEST-KEY-NEVER-SENT")

    async def _run():
        seen_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            if ":8111/" in str(request.url):
                return httpx.Response(503, json={"error": "reloading"})
            return httpx.Response(200, json={"data": [{"id": "ok"}]})

        reg = FleetCircuitRegistry(failure_threshold=1, recovery_timeout_s=5.0, rng=random.Random(2))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            snap = await reg.probe_all(http_client=client, timeout_s=0.5)

        # Only the 4 local/LAN HTTP endpoints are probed over HTTP; zero paid cloud HTTP probes!
        assert len(seen_urls) == 4
        assert all("googleapis.com" not in u and "openai.com" not in u for u in seen_urls)
        assert snap["blackwell:8111"]["state"] == "OPEN"
        assert snap["blackwell:8112"]["state"] == "CLOSED"
        assert snap["rig-vision:8301"]["state"] == "CLOSED"
        assert snap["clef-full:18121"]["state"] == "CLOSED"
        assert snap["google-jev"]["state"] == "CLOSED"
        assert snap["gemini-live-duplex-1"]["state"] == "CLOSED"
        assert snap["gemini-4-live"]["state"] == "CLOSED"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. `freefall doctor` CLI & zero secret value leakage
# ---------------------------------------------------------------------------


def test_doctor_diagnostics_and_cli_never_expose_secret_values(monkeypatch, tmp_path, capsys):
    secret_openai = "sk-SUPERSECRET-WAVE18-DO-NOT-PRINT-9999"
    secret_gemini = "AIza-SUPERSECRET-WAVE18-DO-NOT-PRINT-8888"
    monkeypatch.setenv("OPENAI_API_KEY", secret_openai)
    monkeypatch.setenv("GEMINI_API_KEY", secret_gemini)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    # Create 2 mock control sockets in tmp data_dir to verify active socket counting.
    (tmp_path / "control-101.sock").write_text("")
    (tmp_path / "control-102.sock").write_text("")
    cfg = Config(data_dir=str(tmp_path))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 9222 and request.url.path == "/json/list":
            return httpx.Response(200, json=[{"id": "t1", "type": "page"}, {"id": "t2", "type": "page"}])
        if request.url.host == "127.0.0.1":
            return httpx.Response(404)
        return httpx.Response(200, json={"data": []})

    async def _collect():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await collect_doctor_diagnostics(
                cfg,
                probe_fleet=True,
                probe_cdp=True,
                cdp_ports=(9222, 9223),
                http_client=client,
                timeout_s=0.3,
            )

    diag = asyncio.run(_collect())

    serialized = json.dumps(diag)
    assert secret_openai not in serialized
    assert secret_gemini not in serialized
    assert diag["auth_keys"]["openai"]["present"] is True
    assert diag["auth_keys"]["openai"]["env_var"] == "OPENAI_API_KEY"
    assert diag["auth_keys"]["gemini"]["present"] is True
    assert diag["auth_keys"]["anthropic"]["present"] is False
    assert diag["cdp"]["ready"] is True
    assert diag["cdp"]["ready_ports"] == [9222]
    assert diag["cdp"]["page_tabs"] == 2
    assert diag["runtime"]["active_control_sockets"] == 2
    assert diag["runtime"]["active_asyncio_tasks"] >= 1
    assert set(diag["fleet"].keys()) == set(DEFAULT_FLEET_ENDPOINTS.keys())

    # Also verify `cli.main(["doctor", "--json", "--no-fleet"])` emits valid JSON with zero secrets.
    monkeypatch.setattr(cli, "_config_from_args", lambda args: cfg)

    async def _fast_diag(*args, **kwargs):
        return diag

    import freefall.resilience as resilience_mod

    monkeypatch.setattr(resilience_mod, "collect_doctor_diagnostics", _fast_diag)
    rc = cli.main(["doctor", "--json", "--no-fleet"])
    out = capsys.readouterr().out
    assert rc == 0
    assert secret_openai not in out
    assert secret_gemini not in out
    parsed = json.loads(out)
    assert parsed["runtime"]["active_control_sockets"] == 2
    assert parsed["cdp"]["ready"] is True


# ---------------------------------------------------------------------------
# 4. 100-step zero-leak soak test (sockets + asyncio tasks + breakers)
# ---------------------------------------------------------------------------


def test_100_step_zero_leak_soak():
    """100-step resilience soak verifying zero leaked sockets, zero leaked asyncio tasks,
    and clean reconnect + circuit-breaker recovery across all 7 fleet endpoints.
    """
    async def _run():
        baseline_tasks = len(asyncio.all_tasks())
        rng = random.Random(20261218)

        tab_a = BrowserTab(
            target_id="soak-tab-0",
            title="Workspace",
            url="https://workspace.local/app",
            ws_url="ws://127.0.0.1:9222/devtools/page/soak-tab-0",
            browser="aside",
        )
        bridge = _FakeBridge([tab_a])
        ctrl = CdpReconnectController(
            bridge,  # type: ignore[arg-type]
            policy=ReconnectPolicy(base_delay_s=0.001, max_delay_s=0.01, max_retries=3),
            rng=rng,
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        await bridge.activate_tab(tab_a.target_id)
        ctrl.remember_tab(tab_a)

        registry = FleetCircuitRegistry(failure_threshold=2, recovery_timeout_s=1.0, jitter_ratio=0.2, rng=rng)
        sim_now = 1000.0
        endpoint_names = list(DEFAULT_FLEET_ENDPOINTS.keys())

        for step in range(100):
            sim_now += 0.25
            ep = endpoint_names[step % len(endpoint_names)]
            br = registry.get(ep)

            mode = step % 5
            if mode == 0:
                # Healthy CDP operation + healthy fleet observation.
                res = await ctrl.call_with_reconnect(lambda s=step: asyncio.sleep(0, result=f"ok-{s}"))
                assert res == f"ok-{step}"
                br.record_success(latency_ms=1.5, now=sim_now)

            elif mode == 1:
                # Navigation destroys execution context -> exact target_id reconnect.
                first = True

                async def nav_step(s=step) -> str:
                    nonlocal first
                    if first:
                        first = False
                        bridge.drop_socket()
                        raise RuntimeError("Execution context was destroyed")
                    return f"nav-recovered-{s}"

                assert await ctrl.call_with_reconnect(nav_step) == f"nav-recovered-{step}"

            elif mode == 2:
                # Renderer crash replaces target_id -> URL fallback reconnect.
                reborn = BrowserTab(
                    target_id=f"soak-tab-{step}",
                    title="Workspace",
                    url="https://workspace.local/app",
                    ws_url=f"ws://127.0.0.1:9222/devtools/page/soak-tab-{step}",
                    browser="aside",
                )
                bridge.tabs = [reborn]
                first = True

                async def crash_step(s=step) -> str:
                    nonlocal first
                    if first:
                        first = False
                        bridge.drop_socket()
                        raise RuntimeError("Inspector.targetCrashed")
                    return f"crash-recovered-{s}"

                assert await ctrl.call_with_reconnect(crash_step) == f"crash-recovered-{step}"
                assert ctrl.last_target_id == f"soak-tab-{step}"

            elif mode == 3:
                # Concurrent reconnect storm (4 coroutines) -> coalesces to 1 socket.
                bridge.drop_socket()
                attached = await asyncio.gather(*(ctrl.reconnect(reason="socket_closed") for _ in range(4)))
                assert all(t is not None for t in attached)
                assert bridge.ledger.active == 1

            else:
                # Circuit breaker fault injection -> OPEN -> cooldown -> probe -> CLOSED.
                br.record_failure("injected fault 1", now=sim_now)
                br.record_failure("injected fault 2", now=sim_now + 0.01)
                assert br.state(now=sim_now + 0.01) is CircuitState.OPEN
                t_probe = br.next_probe_at + 0.05
                assert br.state(now=t_probe) is CircuitState.HALF_OPEN
                ok = await br.probe(lambda: asyncio.sleep(0, result=True), timeout_s=0.5, now=t_probe)
                assert ok is True
                assert br.state(now=t_probe) is CircuitState.CLOSED
                sim_now = t_probe

            # Invariant at every single step: at most 1 open CDP socket!
            assert bridge.ledger.active <= 1

        await ctrl.close()
        await asyncio.sleep(0)

        # Zero-leak invariants across all 100 soak steps:
        assert bridge.ledger.max_active == 1
        assert bridge.ledger.active == 0
        assert bridge.ledger.opened == bridge.ledger.closed
        assert ctrl.stats["reconnect_successes"] >= 60
        assert ctrl.stats["coalesced_calls"] >= 60
        assert ctrl.stats["target_reattached_exact"] >= 20
        assert ctrl.stats["target_reattached_fallback"] >= 20
        assert len(asyncio.all_tasks()) == baseline_tasks

    asyncio.run(_run())
