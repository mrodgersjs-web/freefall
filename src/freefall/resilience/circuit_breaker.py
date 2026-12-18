"""Circuit breakers with jittered health probes and fleet/doctor diagnostics.

Covers all 7 RIG + Google endpoints:
- Blackwell primary/secondary: `:8111` <-> `:8112`
- RIG 256GB multimodal vision/clef: `rig-vision :8301`, `clef-full :18121`
- Google Decision/Live cascade: `google-jev`, `gemini-live-duplex-1`, `gemini-4-live`
"""

from __future__ import annotations

import asyncio
import glob
import os
import random
import socket
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import httpx


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


DEFAULT_FLEET_ENDPOINTS: dict[str, dict[str, Any]] = {
    "blackwell:8111": {
        "kind": "http",
        "url": "http://100.67.126.117:8111/v1/models",
        "group": "planner",
        "local_or_lan": True,
    },
    "blackwell:8112": {
        "kind": "http",
        "url": "http://100.67.126.117:8112/v1/models",
        "group": "planner",
        "local_or_lan": True,
    },
    "rig-vision:8301": {
        "kind": "http",
        "url": "http://rig-256gb-mac-studio.tail4d96b3.ts.net:8301/v1/models",
        "group": "vision",
        "local_or_lan": True,
    },
    "clef-full:18121": {
        "kind": "http",
        "url": "http://rig-256gb-mac-studio.tail4d96b3.ts.net:18121/v1/models",
        "group": "vision",
        "local_or_lan": True,
    },
    "google-jev": {
        "kind": "cloud",
        "env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "group": "decider",
        "local_or_lan": False,
    },
    "gemini-live-duplex-1": {
        "kind": "cloud",
        "env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "group": "voice",
        "local_or_lan": False,
    },
    "gemini-4-live": {
        "kind": "cloud",
        "env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "group": "voice",
        "local_or_lan": False,
    },
}


@dataclass
class CircuitBreaker:
    """Jittered CLOSED / OPEN / HALF_OPEN circuit breaker for one inference endpoint."""

    name: str
    failure_threshold: int = 3
    recovery_timeout_s: float = 10.0
    half_open_success_threshold: int = 1
    jitter_ratio: float = 0.2
    _state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    opened_at: float = 0.0
    next_probe_at: float = 0.0
    last_latency_ms: float | None = None
    last_error: str = ""
    transitions: list[tuple[str, str]] = field(default_factory=list)
    probes_ok: int = 0
    probes_failed: int = 0
    _rng: random.Random | None = None

    def _jittered_cooldown(self) -> float:
        base = max(0.01, float(self.recovery_timeout_s))
        if self.jitter_ratio <= 0:
            return base
        gen = self._rng if self._rng is not None else random
        delta = (gen.random() * 2.0 - 1.0) * self.jitter_ratio * base
        return max(0.01, base + delta)

    def _set_state(self, new_state: CircuitState) -> None:
        if new_state != self._state:
            self.transitions.append((self._state.value, new_state.value))
            if len(self.transitions) > 32:
                self.transitions = self.transitions[-32:]
            self._state = new_state

    def state(self, *, now: float | None = None) -> CircuitState:
        t = time.monotonic() if now is None else float(now)
        if self._state is CircuitState.OPEN and t >= self.next_probe_at:
            self._set_state(CircuitState.HALF_OPEN)
            self.consecutive_successes = 0
        return self._state

    def allow_request(self, *, now: float | None = None) -> bool:
        st = self.state(now=now)
        return st in (CircuitState.CLOSED, CircuitState.HALF_OPEN)

    def record_success(self, *, latency_ms: float | None = None, now: float | None = None) -> CircuitState:
        st = self.state(now=now)
        if latency_ms is not None:
            self.last_latency_ms = round(max(0.0, float(latency_ms)), 2)
        self.last_error = ""
        self.consecutive_failures = 0
        self.consecutive_successes += 1
        if st is CircuitState.HALF_OPEN:
            if self.consecutive_successes >= self.half_open_success_threshold:
                self._set_state(CircuitState.CLOSED)
        return self._state

    def record_failure(self, error: str = "", *, now: float | None = None) -> CircuitState:
        t = time.monotonic() if now is None else float(now)
        st = self.state(now=t)
        self.last_error = str(error)[:180]
        self.consecutive_successes = 0
        self.consecutive_failures += 1
        if st is CircuitState.HALF_OPEN or self.consecutive_failures >= self.failure_threshold:
            self.opened_at = t
            self.next_probe_at = t + self._jittered_cooldown()
            self._set_state(CircuitState.OPEN)
        return self._state

    async def probe(
        self,
        probe_fn: Callable[[], Awaitable[bool]],
        *,
        timeout_s: float = 1.5,
        now: float | None = None,
    ) -> bool:
        """Run a jittered health probe, transitioning OPEN -> HALF_OPEN -> CLOSED when healthy."""
        t0 = time.perf_counter()
        try:
            async with asyncio.timeout(timeout_s):
                ok = bool(await probe_fn())
        except Exception as exc:
            self.probes_failed += 1
            self.record_failure(f"{type(exc).__name__}: {exc}", now=now)
            return False
        ms = (time.perf_counter() - t0) * 1000.0
        if ok:
            self.probes_ok += 1
            if self._state is CircuitState.OPEN:
                self._set_state(CircuitState.HALF_OPEN)
            self.record_success(latency_ms=ms, now=now)
            return True
        self.probes_failed += 1
        self.record_failure("probe returned unhealthy", now=now)
        return False

    def as_dict(self, *, now: float | None = None) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state(now=now).value,
            "consecutive_failures": self.consecutive_failures,
            "last_latency_ms": self.last_latency_ms,
            "probes_ok": self.probes_ok,
            "probes_failed": self.probes_failed,
            "last_error": self.last_error,
        }


class FleetCircuitRegistry:
    """Manages circuit breakers + failover across all 7 RIG and Google endpoints."""

    def __init__(
        self,
        endpoints: dict[str, dict[str, Any]] | None = None,
        *,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 10.0,
        jitter_ratio: float = 0.2,
        rng: random.Random | None = None,
    ):
        self.endpoints = {k: dict(v) for k, v in (endpoints or DEFAULT_FLEET_ENDPOINTS).items()}
        self._rng = rng
        self.breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(
                name=name,
                failure_threshold=failure_threshold,
                recovery_timeout_s=recovery_timeout_s,
                jitter_ratio=jitter_ratio,
                _rng=rng,
            )
            for name in self.endpoints
        }

    def get(self, name: str) -> CircuitBreaker:
        if name not in self.breakers:
            self.breakers[name] = CircuitBreaker(name=name, _rng=self._rng)
        return self.breakers[name]

    def pick_healthy(self, candidates: Sequence[str], *, now: float | None = None) -> str | None:
        """Return first candidate whose breaker allows requests (CLOSED or HALF_OPEN)."""
        for name in candidates:
            if self.get(name).allow_request(now=now):
                return name
        return None

    async def probe_endpoint(
        self,
        name: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = 1.0,
    ) -> bool:
        spec = self.endpoints.get(name, {})
        br = self.get(name)
        kind = spec.get("kind", "http")
        if kind == "cloud":
            # Gate-D: never send paid cloud probe requests; check local key presence only!
            envs = spec.get("env") or ()
            has_key = any(bool(os.environ.get(e)) for e in envs)
            if has_key:
                br.record_success(latency_ms=0.0)
                return True
            br.last_error = f"key missing ({'|'.join(envs)})"
            return False

        url = str(spec.get("url") or "")
        if not url:
            return False

        async def _http_probe() -> bool:
            if http_client is not None:
                r = await http_client.get(url)
                return 200 <= r.status_code < 400
            async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as client:
                r = await client.get(url)
                return 200 <= r.status_code < 400

        return await br.probe(_http_probe, timeout_s=timeout_s)

    async def probe_all(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = 1.0,
    ) -> dict[str, dict[str, Any]]:
        names = list(self.endpoints.keys())
        await asyncio.gather(
            *(self.probe_endpoint(n, http_client=http_client, timeout_s=timeout_s) for n in names),
            return_exceptions=True,
        )
        return self.snapshot()

    def snapshot(self, *, now: float | None = None) -> dict[str, dict[str, Any]]:
        return {name: br.as_dict(now=now) for name, br in self.breakers.items()}


def _tcp_probe_ms(host: str, port: int, timeout_s: float = 0.25) -> tuple[bool, float | None]:
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True, round((time.perf_counter() - t0) * 1000.0, 2)
    except OSError:
        return False, None


async def collect_doctor_diagnostics(
    cfg: Any = None,
    *,
    probe_fleet: bool = True,
    probe_cdp: bool = True,
    fleet_registry: FleetCircuitRegistry | None = None,
    cdp_ports: Sequence[int] = (9222, 9223, 9333),
    http_client: httpx.AsyncClient | None = None,
    timeout_s: float = 0.5,
) -> dict[str, Any]:
    """Collect structured `freefall doctor` diagnostics without EVER exposing secret values."""
    # 1. Live local brain WS TCP latency
    brain_up, brain_ms = _tcp_probe_ms("127.0.0.1", 8765, timeout_s=min(0.25, timeout_s))

    # 2. Auth / API key presence ONLY (env var names + bool, NEVER secret values!)
    key_envs: dict[str, list[str]] = (
        dict(getattr(cfg, "key_envs", {}))
        if cfg is not None
        else {
            "openai": ["OPENAI_API_KEY"],
            "anthropic": ["ANTHROPIC_API_KEY"],
            "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            "openrouter": ["OPENROUTER_API_KEY"],
            "deepseek": ["DEEPSEEK_API_KEY"],
            "typesafe": ["TYPESAFE_API_KEY"],
        }
    )
    auth_presence: dict[str, dict[str, Any]] = {}
    for vendor, names in sorted(key_envs.items()):
        found_var = next((n for n in names if os.environ.get(n)), None)
        auth_presence[vendor] = {
            "present": found_var is not None,
            "env_var": found_var,
            "checked_vars": list(names),
        }

    # 3. CDP loopback readiness across Chrome/Brave/Arc/Aside ports
    cdp_ready_ports: list[int] = []
    cdp_tabs_total = 0
    if probe_cdp:
        async def _probe_port(port: int) -> tuple[int, int]:
            url = f"http://127.0.0.1:{port}/json/list"
            try:
                async with asyncio.timeout(timeout_s):
                    if http_client is not None:
                        r = await http_client.get(url)
                    else:
                        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as client:
                            r = await client.get(url)
                    if r.status_code == 200:
                        data = r.json()
                        pages = [t for t in data if isinstance(t, dict) and t.get("type") == "page"] if isinstance(data, list) else []
                        return port, len(pages)
            except Exception:
                pass
            return port, -1

        port_results = await asyncio.gather(*(_probe_port(p) for p in cdp_ports), return_exceptions=True)
        for item in port_results:
            if isinstance(item, tuple) and item[1] >= 0:
                cdp_ready_ports.append(item[0])
                cdp_tabs_total += item[1]

    # 4. Fleet circuit breaker health
    registry = fleet_registry or FleetCircuitRegistry()
    if probe_fleet:
        fleet_health = await registry.probe_all(http_client=http_client, timeout_s=timeout_s)
    else:
        fleet_health = registry.snapshot()

    # 5. Active local control sockets & active asyncio tasks (leak check)
    data_dir = Path(getattr(cfg, "data_dir", "~/.freefall")).expanduser()
    control_sockets = sorted(glob.glob(str(data_dir / "control-*.sock")))
    try:
        active_tasks = len(asyncio.all_tasks())
    except RuntimeError:
        active_tasks = 0

    return {
        "live_latency": {
            "brain_127_0_0_1_8765_up": brain_up,
            "brain_tcp_ms": brain_ms,
        },
        "auth_keys": auth_presence,
        "cdp": {
            "ready": bool(cdp_ready_ports),
            "ports_checked": list(cdp_ports),
            "ready_ports": cdp_ready_ports,
            "page_tabs": cdp_tabs_total,
        },
        "fleet": fleet_health,
        "runtime": {
            "active_control_sockets": len(control_sockets),
            "control_socket_paths": [Path(p).name for p in control_sockets],
            "active_asyncio_tasks": active_tasks,
        },
    }
