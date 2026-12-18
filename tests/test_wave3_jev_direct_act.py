"""Wave 3 tests: JEV direct-act (click/fill/select/scroll), CDP/Unix discovery,
sub-30ms post-action verification + 1 instant retry, safety-gate ordering, and Quartz/AX fallback.
"""

from __future__ import annotations

import asyncio
import json
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.server import serve

from freefall.act.events import HeldState
from freefall.act.executor import ExecResult
from freefall.brain.loop import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import Command
from freefall.config import Config
from freefall.live.agent import LiveAgent
from freefall.live.fake import FakeLiveBackend
from freefall.live.jev_browser import (
    BrowserSnapshot,
    JevActionResult,
    JevBrowserBridge,
    JevDirectAction,
    NodeHandle,
    discover_harness_sockets,
    normalize_node_handle,
    validate_cdp_url,
)
from freefall.live.resolve import Resolver
from freefall.providers.base import Provider
from freefall.safety.gate import SafetyGate, Verdict
from freefall.safety.killswitch import KillSwitch
from freefall.server.session import Session
from freefall.types import Frame


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_frame(w: int = 1280, h: int = 720) -> Frame:
    return Frame(b"\xff\xd8\xff\xd9", w, h, 0.0, seq=1, changed=True)


class _RecordingExecutor:
    """Fake Quartz/AX CommandSink recording every fallback execution."""

    def __init__(self, order_log: list[str] | None = None):
        self.held = HeldState()
        self.killswitch = KillSwitch()
        self.commands: list[Command] = []
        self.order_log = order_log

    async def execute(self, cmd: Command, frame: Frame | None) -> ExecResult:
        self.commands.append(cmd)
        if self.order_log is not None:
            self.order_log.append(f"executor:{cmd.verb}")
        return ExecResult(cmd, posted_t=0.01)

    def release_all(self) -> list:
        return []


class _OrderedGate(SafetyGate):
    """SafetyGate wrapper recording exact ordering vs browser bridge calls."""

    def __init__(
        self,
        order_log: list[str],
        *,
        action: str = "allow",
        reason: str = "",
        approve_confirm: bool = True,
    ):
        async def confirm_cb(cmd, v):
            order_log.append(f"gate.confirm:{cmd.verb}")
            return approve_confirm

        super().__init__(decider=None, live=True, confirm=confirm_cb)
        self._order_log = order_log
        self._forced_action = action
        self._forced_reason = reason
        self.seen_targets: list[list[dict]] = []

    async def assess(self, cmd, frame=None, context="", under="", targets=(), held=(), allow_fast=True, app=None):
        self._order_log.append(f"gate.assess:{cmd.verb}")
        self.seen_targets.append(list(targets))
        if self._forced_action == "real":
            return await super().assess(
                cmd, frame=frame, context=context, under=under, targets=targets, held=held, allow_fast=allow_fast, app=app
            )
        return Verdict(self._forced_action, self._forced_reason)

    async def finalize(self, cmd, v):
        self._order_log.append(f"gate.finalize:{cmd.verb}:{v.action}")
        return await super().finalize(cmd, v)


class _ScriptedProvider(Provider):
    name = "scripted-wave3"

    def __init__(self, turns: list[str]):
        self._turns = list(turns)

    async def stream(self, messages, images=(), max_tokens=200):
        reply = self._turns.pop(0) if self._turns else 'done "finished"'
        yield reply


def _start_mock_cdp_state(
    *,
    mutate_on_attempt: int = 1,
    stale_nodes: set[int] | None = None,
    aria_select: bool = False,
):
    """Build an in-process mock CDP WebSocket handler simulating jev_snapshot.js + Input.*."""
    state: dict[str, Any] = {
        "calls": [],
        "action_attempts": 0,
        "page_key_version": 1,
        "selected": "US",
        "scroll_y": 0,
        "stale_nodes": set(stale_nodes or ()),
        "guards": {
            7: [7, "button", "Submit"],
            8: [8, "textbox", "Email"],
            9: [9, "combobox", "Country"],
            10: [10, "region", "Results"],
        },
    }

    async def handler(ws):
        async for raw in ws:
            req = json.loads(raw)
            rid, method, params = req["id"], req["method"], req.get("params", {})
            state["calls"].append((method, params))
            if method == "Runtime.evaluate":
                expr = params.get("expression", "")
                if "window.__jevFast.pageKey()" in expr:
                    val = [1, "https://app.local/checkout", 0, state["scroll_y"], state["page_key_version"], state["selected"]]
                elif "window.__jevFast.hitTest(" in expr:
                    node_id = int(expr.split("hitTest(", 1)[1].split(")", 1)[0])
                    if node_id in state["stale_nodes"]:
                        val = None
                    else:
                        coords = {7: (212.0, 132.0), 8: (300.0, 180.0), 9: (300.0, 240.0), 10: (400.0, 400.0)}
                        vx, vy = coords.get(node_id, (200.0, 200.0))
                        val = {
                            "x": vx,
                            "y": vy,
                            "rect": {"x": vx - 20, "y": vy - 10, "w": 40, "h": 20},
                            "guard": state["guards"].get(node_id),
                        }
                elif "window.__jevFast.selectOption(" in expr:
                    inside = expr.split("selectOption(", 1)[1].split(")", 1)[0]
                    node_s, val_s = inside.split(",", 1)
                    node_id = int(node_s.strip())
                    wanted = json.loads(val_s.strip())
                    if node_id in state["stale_nodes"]:
                        val = None
                    elif wanted == "Nonexistent":
                        val = {"error": "option_not_found", "guard": state["guards"].get(node_id)}
                    else:
                        state["action_attempts"] += 1
                        if state["action_attempts"] >= mutate_on_attempt:
                            state["selected"] = str(wanted)
                            state["page_key_version"] += 1
                        val = {
                            "x": 300.0,
                            "y": 240.0,
                            "rect": {"x": 280, "y": 230, "w": 40, "h": 20},
                            "guard": state["guards"].get(node_id),
                            "value": str(wanted),
                            "label": str(wanted),
                            "selectedIndex": 1,
                            "needsClick": aria_select,
                        }
                else:
                    # SNAPSHOT_JS
                    val = {
                        "url": "https://app.local/checkout",
                        "title": "Checkout",
                        "text": "Submit Email Country Results",
                        "viewport": {
                            "w": 1280,
                            "h": 720,
                            "screenX": 0,
                            "screenY": 0,
                            "chromeLeft": 0,
                            "chromeTop": 0,
                            "dpr": 1,
                        },
                        "actions": [
                            {"node": 7, "role": "button", "label": "Submit", "kind": "click", "editable": False, "value": "", "rect": {"x": 192, "y": 122, "w": 40, "h": 20}},
                            {"node": 8, "role": "textbox", "label": "Email", "kind": "fill", "editable": True, "value": "", "rect": {"x": 250, "y": 165, "w": 100, "h": 30}},
                            {"node": 9, "role": "combobox", "label": "Country", "kind": "select", "editable": False, "value": state["selected"], "rect": {"x": 250, "y": 225, "w": 100, "h": 30}},
                            {"node": 10, "role": "region", "label": "Results", "kind": "click", "editable": False, "value": "", "rect": {"x": 200, "y": 300, "w": 400, "h": 200}},
                        ],
                        "guards": {str(k): v for k, v in state["guards"].items()},
                        "page_key": [1, "https://app.local/checkout", 0, state["scroll_y"], state["page_key_version"], state["selected"]],
                    }
                await ws.send(json.dumps({"id": rid, "result": {"result": {"value": val}}}))
            elif method == "Input.dispatchMouseEvent":
                ev_type = params.get("type")
                if ev_type == "mouseReleased":
                    state["action_attempts"] += 1
                    if state["action_attempts"] >= mutate_on_attempt:
                        state["page_key_version"] += 1
                elif ev_type == "mouseWheel":
                    state["action_attempts"] += 1
                    if state["action_attempts"] >= mutate_on_attempt:
                        state["scroll_y"] += int(params.get("deltaY", 0))
                        state["page_key_version"] += 1
                await ws.send(json.dumps({"id": rid, "result": {}}))
            elif method == "Input.insertText":
                state["action_attempts"] += 1
                if state["action_attempts"] >= mutate_on_attempt:
                    state["page_key_version"] += 1
                await ws.send(json.dumps({"id": rid, "result": {}}))
            else:
                await ws.send(json.dumps({"id": rid, "result": {}}))

    return handler, state


# ------------------------------------------------------------------ 1. Live loopback WS CDP server: select_node, scroll_page, fill_node, click_node
def test_live_loopback_ws_select_node_and_scroll_page_and_guards():
    handler, state = _start_mock_cdp_state(mutate_on_attempt=1, aria_select=True)

    async def scenario():
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            bridge = JevBrowserBridge(f"ws://127.0.0.1:{port}", auto_discover=False)
            try:
                snap = await bridge.observe()
                assert snap is not None and len(snap.handles) == 4
                assert all(isinstance(h, NodeHandle) and h.transport == "cdp_ws" for h in snap.handles)

                # select_node refuses stale guard and nonexistent option
                assert await bridge.select_node(9, "Canada", expected_guard=[9, "combobox", "STALE"]) is None
                assert await bridge.select_node(9, "Nonexistent", expected_guard=state["guards"][9]) is None

                # select_node succeeds and dispatches mouse click for ARIA needsClick=True
                sel = await bridge.select_node(9, "Canada", expected_guard=state["guards"][9])
                assert sel is not None
                assert sel["dom_node"] == 9 and sel["value"] == "Canada" and sel["selected_index"] == 1
                assert any(m == "Input.dispatchMouseEvent" and p["type"] == "mouseReleased" for m, p in state["calls"])

                # scroll_page on node + viewport-centered + stale refusal
                sc_node = await bridge.scroll_page(dx=0, dy=360, dom_node=10, expected_guard=state["guards"][10])
                assert sc_node == {"x": 400.0, "y": 400.0, "dx": 0, "dy": 360, "dom_node": 10}
                sc_page = await bridge.scroll_page(dx=10, dy=-120)
                assert sc_page is not None and sc_page["dx"] == 10 and sc_page["dy"] == -120 and sc_page["dom_node"] is None
                wheel_events = [p for m, p in state["calls"] if m == "Input.dispatchMouseEvent" and p.get("type") == "mouseWheel"]
                assert len(wheel_events) == 2 and wheel_events[0]["deltaY"] == 360.0

                state["stale_nodes"].add(10)
                assert await bridge.scroll_page(dy=120, dom_node=10) is None
            finally:
                await bridge.close()

    asyncio.run(scenario())


# ------------------------------------------------------------------ 2. Sub-30ms post-action verification + 1 instant retry (page_key & AX focus)
def test_act_verified_page_key_mutation_and_single_instant_retry():
    # Case A: First attempt does NOT mutate page_key, instant retry #1 DOES mutate!
    handler, state = _start_mock_cdp_state(mutate_on_attempt=2)

    async def scenario():
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            bridge = JevBrowserBridge(f"ws://127.0.0.1:{port}", auto_discover=False, verify_budget_ms=24.0)
            try:
                snap = await bridge.observe()
                assert snap is not None
                btn = snap.handles[0]
                res = await bridge.act_verified("click", handle=btn)
                assert isinstance(res, JevActionResult)
                assert res.ok is True
                assert res.retried is True
                assert res.verified is True
                assert res.verify_via == "page_key"
                assert res.ms < 30.0
                assert bridge.stats["retries"] == 1
                # Exactly 2 clicks total (1 initial + 1 retry)
                releases = [p for m, p in state["calls"] if m == "Input.dispatchMouseEvent" and p.get("type") == "mouseReleased"]
                assert len(releases) == 2
            finally:
                await bridge.close()

    asyncio.run(scenario())


def test_act_verified_never_retries_more_than_once_and_supports_ax_focus_delta():
    # Case B: DOM page_key never changes, AX focus delta proves click registered with 0 retries!
    handler, state = _start_mock_cdp_state(mutate_on_attempt=999)

    async def scenario():
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            bridge = JevBrowserBridge(f"ws://127.0.0.1:{port}", auto_discover=False, verify_budget_ms=20.0)
            try:
                snap = await bridge.observe()
                assert snap is not None
                focus_reads = [{"role": "AXWindow", "title": "Main"}, {"role": "AXTextField", "title": "Email"}]
                idx = {"n": 0}

                def ax_focus():
                    i = min(idx["n"], len(focus_reads) - 1)
                    idx["n"] += 1
                    return focus_reads[i]

                res_ax = await bridge.act_verified("click", handle=snap.handles[1], ax_focus_fn=ax_focus)
                assert res_ax.ok is True
                assert res_ax.verified is True
                assert res_ax.verify_via == "ax_focus"
                assert res_ax.retried is False
                assert res_ax.ms < 30.0

                # Case C: Neither page_key nor AX focus changes -> EXACTLY 1 retry, never loops.
                before_wheels = len([p for m, p in state["calls"] if m == "Input.dispatchMouseEvent" and p.get("type") == "mouseWheel"])
                res_scroll = await bridge.act_verified("scroll", dy=240, ax_focus_fn=lambda: {"role": "AXWindow"})
                after_wheels = len([p for m, p in state["calls"] if m == "Input.dispatchMouseEvent" and p.get("type") == "mouseWheel"])
                assert res_scroll.ok is True
                assert res_scroll.retried is True
                assert res_scroll.verified is False
                assert after_wheels - before_wheels == 2  # initial + exactly 1 retry
                assert res_scroll.ms < 30.0
            finally:
                await bridge.close()

    asyncio.run(scenario())


# ------------------------------------------------------------------ 3. Loopback CDP port auto-discovery (9222, 9223, 9333) + browser-harness Unix socket fallback
def test_loopback_cdp_port_auto_discovery_across_ports():
    handler, _ = _start_mock_cdp_state(mutate_on_attempt=1)
    dead_port_1 = _unused_loopback_port()
    dead_port_2 = _unused_loopback_port()

    async def scenario():
        async with serve(handler, "127.0.0.1", 0) as ws_server:
            ws_port = ws_server.sockets[0].getsockname()[1]

            async def http_json_list(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
                await reader.read(4096)
                payload = json.dumps([
                    {"type": "page", "url": "chrome://settings", "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/internal"},
                    {"type": "page", "url": "https://evil.example/x", "webSocketDebuggerUrl": "ws://evil.example:9333/bad"},
                    {"type": "page", "url": "https://app.local/checkout", "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/page1"},
                ]).encode("utf-8")
                resp = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + payload
                )
                writer.write(resp)
                await writer.drain()
                writer.close()
                await writer.wait_closed()

            http_server = await asyncio.start_server(http_json_list, "127.0.0.1", 0)
            live_http_port = http_server.sockets[0].getsockname()[1]
            async with http_server:
                bridge = JevBrowserBridge(
                    "auto",
                    cdp_ports=(dead_port_1, dead_port_2, live_http_port),
                    auto_discover=True,
                    harness_socket=None,
                )
                try:
                    snap = await bridge.observe()
                    assert snap is not None
                    assert snap.title == "Checkout"
                    assert bridge.transport == "cdp_ws"
                    assert bridge._ws_url.endswith("/page1")
                finally:
                    await bridge.close()

    asyncio.run(scenario())


def test_browser_harness_unix_socket_fallback_and_normalized_node_contract():
    dead1, dead2, dead3 = _unused_loopback_port(), _unused_loopback_port(), _unused_loopback_port()
    unix_calls: list[dict[str, Any]] = []
    pk_ver = {"v": 1}

    async def unix_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        raw = await reader.readline()
        req = json.loads(raw.decode("utf-8"))
        unix_calls.append(req)
        if req.get("meta") == "ping":
            out = {"pong": True, "pid": 4242}
        elif req.get("method") == "Runtime.evaluate":
            expr = (req.get("params") or {}).get("expression", "")
            if "window.__jevFast.pageKey()" in expr:
                val = [1, "https://harness.local", pk_ver["v"]]
            elif "window.__jevFast.hitTest(21)" in expr:
                val = {"x": 150.0, "y": 80.0, "rect": {"x": 100, "y": 60, "w": 100, "h": 40}, "guard": [21, "button", "Continue"]}
            else:
                val = {
                    "url": "https://harness.local",
                    "title": "Harness Page",
                    "text": "Continue",
                    "viewport": {"w": 1280, "h": 720, "screenX": 0, "screenY": 0, "chromeLeft": 0, "chromeTop": 0, "dpr": 1},
                    "actions": [{"node": 21, "role": "button", "label": "Continue", "kind": "click", "editable": False, "value": "", "rect": {"x": 100, "y": 60, "w": 100, "h": 40}}],
                    "guards": {"21": [21, "button", "Continue"]},
                    "page_key": [1, "https://harness.local", pk_ver["v"]],
                }
            out = {"result": {"result": {"value": val}}}
        elif req.get("method") == "Input.dispatchMouseEvent":
            if (req.get("params") or {}).get("type") == "mouseReleased":
                pk_ver["v"] += 1
            out = {"result": {}}
        else:
            out = {"result": {}}
        writer.write((json.dumps(out) + "\n").encode("utf-8"))
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def scenario():
        # AF_UNIX sun_path limit on macOS is 104 bytes: place temp socket directly under /tmp
        with tempfile.TemporaryDirectory(prefix="bh_", dir="/tmp") as td:
            sock_path = Path(td) / "bu.sock"
            srv = await asyncio.start_unix_server(unix_handler, path=str(sock_path))
            async with srv:
                assert sock_path in discover_harness_sockets(explicit=sock_path)
                assert validate_cdp_url(f"unix://{sock_path}") == f"unix://{sock_path}"
                bridge = JevBrowserBridge(
                    "auto",
                    cdp_ports=(dead1, dead2, dead3),
                    auto_discover=True,
                    harness_socket=sock_path,
                )
                try:
                    snap = await bridge.observe()
                    assert snap is not None and snap.title == "Harness Page"
                    assert bridge.transport == "unix_socket"
                    assert len(snap.handles) == 1
                    h = snap.handles[0]
                    assert isinstance(h, NodeHandle)
                    assert h.dom_node == 21 and h.transport == "unix_socket" and h.x == 150 and h.y == 80

                    # Normalized handle from Unix socket works identically in act_verified()
                    res = await bridge.act_verified("click", handle=h)
                    assert res.ok is True and res.verified is True and res.verify_via == "page_key"
                    assert res.transport == "unix_socket" and res.dom_node == 21 and res.ms < 30.0
                    assert any(c.get("meta") == "ping" for c in unix_calls)
                finally:
                    await bridge.close()

    asyncio.run(scenario())


# ------------------------------------------------------------------ 4. Safety-gate ordering + Quartz/AX fallback in LiveAgent.act() AND BrainLoop
class _OrderedMockBridge:
    def __init__(self, snap: BrowserSnapshot, order_log: list[str], *, fail_nodes: set[int] | None = None):
        self._snap = snap
        self.order_log = order_log
        self.fail_nodes = set(fail_nodes or ())
        self.transport = "cdp_ws"
        self.calls: list[dict[str, Any]] = []

    @property
    def last_snapshot(self) -> BrowserSnapshot:
        return self._snap

    @property
    def is_connected(self) -> bool:
        return True

    async def observe(self, *, force: bool = False):
        return self._snap

    async def verify_and_hit_test(self, dom_node: int, expected_guard=None):
        for h in self._snap.handles:
            if h.dom_node == dom_node:
                return h.x, h.y
        return None

    def match_point(self, x: int, y: int) -> NodeHandle | None:
        for h in self._snap.handles:
            if h.x - h.w / 2 <= x <= h.x + h.w / 2 and h.y - h.h / 2 <= y <= h.y + h.h / 2:
                return h
        return None

    async def act_verified(self, action: str, *, handle=None, text="", value="", dx=0, dy=0, x=None, y=None, **kw):
        dom_node = handle.dom_node if isinstance(handle, NodeHandle) else None
        self.order_log.append(f"browser.act_verified:{action}:{dom_node}")
        self.calls.append({"action": action, "dom_node": dom_node, "text": text, "value": value, "dx": dx, "dy": dy})
        if dom_node is not None and dom_node in self.fail_nodes:
            return JevActionResult(action=action, ok=False, handle=handle, dom_node=dom_node, fallback=True, reason="stale_or_covered")
        return JevActionResult(action=action, ok=True, handle=handle, dom_node=dom_node, x=float(x or 0), y=float(y or 0), verified=True, verify_via="page_key", ms=4.2)

    async def close(self):
        pass


def _sample_snapshot() -> BrowserSnapshot:
    h_btn = NodeHandle(dom_node=1, role="button", label="Save Draft", kind="click", x=200, y=100, w=80, h=30, guard=[1, "button", "Save Draft"])
    h_del = NodeHandle(dom_node=2, role="button", label="Delete Account", kind="click", x=400, y=100, w=100, h=30, guard=[2, "button", "Delete Account"])
    h_email = NodeHandle(dom_node=3, role="textbox", label="Email", kind="fill", x=200, y=200, w=160, h=30, editable=True, guard=[3, "textbox", "Email"])
    h_sel = NodeHandle(dom_node=4, role="combobox", label="Country", kind="select", x=200, y=300, w=160, h=30, guard=[4, "combobox", "Country"])
    h_list = NodeHandle(dom_node=5, role="region", label="Results", kind="click", x=600, y=400, w=300, h=200, guard=[5, "region", "Results"])
    handles = [h_btn, h_del, h_email, h_sel, h_list]
    return BrowserSnapshot(
        url="https://app.local/form",
        title="Form",
        text="Save Draft Delete Account Email Country Results",
        viewport={"w": 1280, "h": 720, "screenX": 0, "screenY": 0, "chromeLeft": 0, "chromeTop": 0, "dpr": 1},
        elements=[h.as_candidate() for h in handles],
        guards={str(h.dom_node): h.guard for h in handles},
        handles=handles,
    )


def test_brain_safety_gate_strictly_precedes_jev_bridge_and_blocks_denied():
    order: list[str] = []
    snap = _sample_snapshot()
    bridge = _OrderedMockBridge(snap, order)
    executor = _RecordingExecutor(order)
    ring = FrameRing()
    ring.push(_make_frame())
    # Real SafetyGate with declining confirmation callback -> risky "Delete Account" MUST be denied!
    gate = _OrderedGate(order, action="real", approve_confirm=False)

    brain = Brain(
        provider=_ScriptedProvider(["click 400 100\n", 'done "ok"\n']),
        decider=None,
        ring=ring,
        executor=executor,
        gate=gate,
        clock=SessionClock(),
        config=BrainConfig(dry_run=False, verify_done=False, max_turns=2, app_response_timeout_s=0.01),
        browser=bridge,
    )
    asyncio.run(brain.run("delete my account"))

    # SafetyGate MUST have seen the DOM candidate "Delete Account" and denied BEFORE bridge or executor!
    assert any(any(t.get("label") == "Delete Account" for t in tgts) for tgts in gate.seen_targets)
    assert len(bridge.calls) == 0
    assert len(executor.commands) == 0
    assert "gate.assess:click" in order and "gate.confirm:click" in order


def test_brain_loop_direct_acts_all_four_actions_and_falls_back_on_stale():
    order: list[str] = []
    snap = _sample_snapshot()
    bridge = _OrderedMockBridge(snap, order)
    executor = _RecordingExecutor(order)
    ring = FrameRing()
    ring.push(_make_frame())
    gate = _OrderedGate(order, action="allow")

    # Autonomous BrainLoop executes click(Save Draft), click(Email)+type(fill), click(Country)+type(select), scroll!
    script = (
        "click 200 100\n"
        "click 200 200\n"
        'type "ada@example.com"\n'
        "click 200 300\n"
        'type "Canada"\n'
        "scroll 600 400 0 240\n"
        'done "all four done"\n'
    )
    brain = Brain(
        provider=_ScriptedProvider([script]),
        decider=None,
        ring=ring,
        executor=executor,
        gate=gate,
        clock=SessionClock(),
        config=BrainConfig(dry_run=False, verify_done=False, max_turns=2, app_response_timeout_s=0.01),
        browser=bridge,
    )
    res = asyncio.run(brain.run("fill and submit form"))
    assert res.status == "done"
    assert [c["action"] for c in bridge.calls] == ["click", "click", "fill", "click", "select", "scroll"]
    assert bridge.calls[2]["text"] == "ada@example.com"
    assert bridge.calls[4]["value"] == "Canada"
    assert bridge.calls[5]["dy"] == 240
    # Zero Quartz/AX pointer or keyboard fallback calls when all direct actions succeed!
    assert [c for c in executor.commands if c.verb != "done"] == []
    # Verify strict ordering: every browser call came strictly after gate.finalize!
    for i, ev in enumerate(order):
        if ev.startswith("browser.act_verified:"):
            assert i > 0 and order[i - 1].startswith("gate.finalize:")

    # Now make node 1 stale -> BrainLoop MUST fall back automatically to Quartz/AX executor!
    order2: list[str] = []
    bridge_stale = _OrderedMockBridge(snap, order2, fail_nodes={1})
    exec_fb = _RecordingExecutor(order2)
    gate2 = _OrderedGate(order2, action="allow")
    brain2 = Brain(
        provider=_ScriptedProvider(["click 200 100\n", 'done "fallback ok"\n']),
        decider=None,
        ring=ring,
        executor=exec_fb,
        gate=gate2,
        clock=SessionClock(),
        config=BrainConfig(dry_run=False, verify_done=False, max_turns=2, app_response_timeout_s=0.01),
        browser=bridge_stale,
    )
    res2 = asyncio.run(brain2.run("save draft"))
    assert res2.status == "done"
    assert len(bridge_stale.calls) == 1
    assert [c.verb for c in exec_fb.commands if c.verb != "done"] == ["click"]
    assert order2[:4] == [
        "gate.assess:click",
        "gate.finalize:click:allow",
        "browser.act_verified:click:1",
        "executor:click",
    ]


def test_live_agent_act_wires_all_four_actions_with_gate_order_and_fallback():
    snap = _sample_snapshot()
    order: list[str] = []
    bridge = _OrderedMockBridge(snap, order)
    executor = _RecordingExecutor(order)
    gate = _OrderedGate(order, action="allow")

    class _MiniSession:
        def __init__(self, br, ex, g):
            self.ring = FrameRing()
            self.ring.push(_make_frame())
            self.clock = SessionClock()
            self.browser = br
            self.executor = ex
            self.gate = g
            self._pending_jev_action = None

        def live_turn(self):
            from contextlib import nullcontext

            return nullcontext(True)

        async def live_act(self, lines):
            pending = self._pending_jev_action
            self._pending_jev_action = None
            b = Brain(
                provider=_ScriptedProvider([]),
                decider=None,
                ring=self.ring,
                executor=self.executor,
                gate=self.gate,
                clock=self.clock,
                config=BrainConfig(dry_run=False, verify_done=False),
                browser=self.browser,
                pending_jev_action=pending,
            )
            b.task = "Direct commands"
            frame = self.ring.newest()
            from freefall.clock import ActionTiming
            from freefall.commands import parse_line

            for idx, ln in enumerate(lines, 1):
                cmd = parse_line(ln, width=frame.width, height=frame.height)
                t = self.clock.now()
                await b._dispatch(cmd, ActionTiming(1, idx, cmd.raw, frame.t, t, t, t, t), frame)
            return b.confirmed

    async def scenario():
        sess = _MiniSession(bridge, executor, gate)
        resolver = Resolver(ax_query=None, grounder=None, frame=sess.ring.newest, browser=bridge)
        agent = LiveAgent(sess, FakeLiveBackend(), resolver, decider=None)

        out = await agent.act([
            'click @"Save Draft"',
            'fill @"Email" "mike@rig.local"',
            'select @"Country" "Canada"',
            'scroll @"Results" 0 300',
        ])
        assert out["ok"] is True
        assert [c["action"] for c in bridge.calls] == ["click", "fill", "select", "scroll"]
        assert bridge.calls[1]["text"] == "mike@rig.local"
        assert bridge.calls[2]["value"] == "Canada"
        assert bridge.calls[3]["dy"] == 300
        assert len(executor.commands) == 0
        # Confirm every bridge call happened STRICTLY after gate.finalize
        for i, ev in enumerate(order):
            if ev.startswith("browser.act_verified:"):
                assert order[i - 1].startswith("gate.finalize:")

        # Fallback test on LiveAgent.act: stale Email node -> automatic Quartz click + type!
        order_fb: list[str] = []
        bridge_fb = _OrderedMockBridge(snap, order_fb, fail_nodes={3})
        exec_fb = _RecordingExecutor(order_fb)
        gate_fb = _OrderedGate(order_fb, action="allow")
        sess_fb = _MiniSession(bridge_fb, exec_fb, gate_fb)
        res_fb = Resolver(ax_query=None, grounder=None, frame=sess_fb.ring.newest, browser=bridge_fb)
        agent_fb = LiveAgent(sess_fb, FakeLiveBackend(), res_fb, decider=None)

        out_fb = await agent_fb.act(['fill @"Email" "fallback@rig.local"'])
        assert out_fb["ok"] is True
        assert [c.verb for c in exec_fb.commands] == ["click", "type"]
        assert exec_fb.commands[1].args["text"] == "fallback@rig.local"
        assert order_fb == [
            "gate.assess:type",
            "gate.finalize:type:allow",
            "browser.act_verified:fill:3",
            "executor:click",
            "executor:type",
        ]

        # Denied action on LiveAgent.act: risky "Delete Account" -> bridge NEVER called!
        order_deny: list[str] = []
        bridge_deny = _OrderedMockBridge(snap, order_deny)
        exec_deny = _RecordingExecutor(order_deny)
        gate_deny = _OrderedGate(order_deny, action="real", approve_confirm=False)
        sess_deny = _MiniSession(bridge_deny, exec_deny, gate_deny)
        res_deny = Resolver(ax_query=None, grounder=None, frame=sess_deny.ring.newest, browser=bridge_deny)
        agent_deny = LiveAgent(sess_deny, FakeLiveBackend(), res_deny, decider=None)

        out_deny = await agent_deny.act(['click @"Delete Account"'])
        assert out_deny["ok"] is False
        assert "denied" in out_deny["error"]
        assert len(bridge_deny.calls) == 0
        assert len(exec_deny.commands) == 0

    asyncio.run(scenario())


def test_normalize_node_handle_same_contract_across_transports():
    cdp_raw = {"dom_node": 14, "role": "button", "label": "Confirm", "kind": "click", "x": 100, "y": 50, "w": 80, "h": 20}
    bh_raw = {"node_id": "dom:14", "role": "button", "name": "Confirm", "x": 100, "y": 50, "w": 80, "h": 20}
    h1 = normalize_node_handle(cdp_raw, guard=[14, "button", "Confirm"], transport="cdp_ws")
    h2 = normalize_node_handle(bh_raw, guard=[14, "button", "Confirm"], transport="unix_socket")
    assert h1.dom_node == h2.dom_node == 14
    assert (h1.x, h1.y, h1.w, h1.h) == (h2.x, h2.y, h2.w, h2.h) == (140, 60, 80, 20)
    assert h1.role == h2.role == "button"
    assert h1.label == h2.label == "Confirm"
    assert h1.kind == h2.kind == "click"
    assert h1.transport == "cdp_ws" and h2.transport == "unix_socket"
    assert h1.as_candidate()["dom_node"] == h2.as_candidate()["dom_node"] == 14


def test_brain_dry_run_never_invokes_jev_browser_bridge_and_session_wires_browser():
    order: list[str] = []
    snap = _sample_snapshot()
    bridge = _OrderedMockBridge(snap, order)
    executor = _RecordingExecutor(order)
    ring = FrameRing()
    ring.push(_make_frame())
    gate = _OrderedGate(order, action="allow")

    brain = Brain(
        provider=_ScriptedProvider(["click 200 100\n", 'done "simulated"\n']),
        decider=None,
        ring=ring,
        executor=executor,
        gate=gate,
        clock=SessionClock(),
        config=BrainConfig(dry_run=True, verify_done=False, max_turns=2, app_response_timeout_s=0.01),
        browser=bridge,
    )
    res = asyncio.run(brain.run("dry run click"))
    assert res.status == "done"
    assert len(bridge.calls) == 0  # dry-run NEVER mutates real browser!
    assert any(c.verb == "click" for c in executor.commands)

    # Verify Session.brain() wires JevBrowserBridge + pending_jev_action and closes cleanly.
    cfg = Config(browser_cdp_url="auto")
    sess = Session(cfg, ws=None)
    sess.mode = "drive"
    sess._pending_jev_action = JevDirectAction(action="click", handle=snap.handles[0], x=200, y=100)
    b = sess.brain(provider="fake:ok", decider="local")
    assert isinstance(b.browser, JevBrowserBridge)
    assert b._pending_jev_action is not None and b._pending_jev_action.handle == snap.handles[0]
    assert sess._pending_jev_action is None
    asyncio.run(sess.close())
    assert sess._browser is None
