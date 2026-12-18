"""Wave 2 tests: Google latest voice-decision cascade + JEV browser instant screen/DOM resolver."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest

from freefall.config import Config
from freefall.decide import get_decider
from freefall.decide.base import Answer, MalformedDecision, Question
from freefall.decide.cascade import CascadeDecider, parse_stage_specs
from freefall.live.jev_browser import (
    BrowserSnapshot,
    JevBrowserBridge,
    format_jev_option,
    merge_dom_and_ax,
    snapshot_to_candidates,
    validate_cdp_url,
    viewport_rect_to_screen,
)
from freefall.live.resolve import Resolver, match_ax
from freefall.safety import egress
from freefall.types import Frame


class _FakeDecider:
    def __init__(self, name: str, *, text_only: bool = False, fail: Exception | None = None, choice_idx: int = 0):
        self.name = name
        self.text_only = text_only
        self.fail = fail
        self.choice_idx = choice_idx
        self.calls: list[dict[str, Any]] = []

    async def decide(self, questions, *, text="", images=(), state=None):
        self.calls.append({"questions": questions, "text": text, "images": list(images), "state": state})
        if self.fail is not None:
            raise self.fail
        out = []
        for q in questions:
            if q.kind == "choice" and q.options:
                picked = q.options[min(self.choice_idx, len(q.options) - 1)]
                out.append(Answer(q.name, "choice", choice=picked, probabilities={picked: 0.92}, confidence=0.92, backend=self.name))
            elif q.kind == "predicate":
                out.append(Answer(q.name, "predicate", probability=0.95, backend=self.name))
            else:
                out.append(Answer(q.name, "score", score=1.0, backend=self.name))
        return out


class _FakeBrowser:
    def __init__(self, snap: BrowserSnapshot | None, *, hit_xy: tuple[int, int] | None = None):
        self.snap = snap
        self.hit_xy = hit_xy
        self.observe_calls = 0
        self.hit_test_calls = 0

    async def observe(self, *, force: bool = False):
        self.observe_calls += 1
        return self.snap

    async def verify_and_hit_test(self, dom_node: int, expected_guard=None):
        self.hit_test_calls += 1
        return self.hit_xy

    async def close(self):
        pass


class _FakeGrounder:
    name = "fake-vision"

    def __init__(self, pt: tuple[int, int] | None):
        self.pt = pt
        self.calls = 0

    async def locate(self, target: str, frame: Frame):
        self.calls += 1
        return self.pt


# ------------------------------------------------------------------ CascadeDecider tests
def test_cascade_parse_presets_and_reject_nesting():
    assert parse_stage_specs("google-jev")[0] == "gemini-decision:gemini-decision-2"
    assert "jev:jev-latest" in parse_stage_specs("google-jev")
    assert parse_stage_specs("jev-google")[0] == "jev:jev-latest"
    assert parse_stage_specs("jev:jev-latest,local") == ["jev:jev-latest", "local"]
    with pytest.raises(ValueError, match="nested cascade"):
        parse_stage_specs("cascade:local,local")


def test_cascade_modality_routing_prefers_multimodal_on_images():
    text_only_edge = _FakeDecider("rig-edge:auto", text_only=True)
    google_mm = _FakeDecider("gemini-decision:gemini-decision-2", text_only=False)
    cas = CascadeDecider([("rig-edge:auto", text_only_edge), ("gemini-decision:gemini-decision-2", google_mm)])
    assert cas.text_only is False

    frame = Frame(b"\xff\xd8\xff", 100, 100, 0.0)
    q = Question("step_done", "predicate", "Did it finish?")
    ans = asyncio.run(cas.decide([q], images=[frame]))
    assert ans[0].backend == "gemini-decision:gemini-decision-2"
    assert len(google_mm.calls) == 1
    assert len(text_only_edge.calls) == 0


def test_cascade_failover_on_runtime_error_but_fail_closed_on_malformed():
    down_google = _FakeDecider("gemini-decision:gemini-decision-2", fail=RuntimeError("HTTP 503"))
    live_jev = _FakeDecider("typesafe:jev-latest")
    cas = CascadeDecider([("gemini-decision:gemini-decision-2", down_google), ("jev:jev-latest", live_jev)])
    q = Question("target", "choice", "Pick one", options=["[1] button 'Save'", "none of these"])
    ans = asyncio.run(cas.decide([q], state={"indexed_action_space": True}))
    assert ans[0].backend == "typesafe:jev-latest"
    assert cas.stats["failovers"] == 1

    malformed = _FakeDecider("gemini-decision:gemini-decision-2", fail=MalformedDecision("blocked"))
    cas2 = CascadeDecider([("gemini-decision:gemini-decision-2", malformed), ("local", _FakeDecider("local"))])
    with pytest.raises(MalformedDecision):
        asyncio.run(cas2.decide([q]))


def test_cascade_registry_and_egress_locality():
    cfg = Config()
    dec = get_decider("cascade:local,fake", cfg)
    assert isinstance(dec, CascadeDecider)
    assert egress.is_local("decider", "cascade:local,fake", cfg) is True
    assert egress.is_local("decider", "google-jev", cfg) is False
    assert egress.is_local("decider", "cascade:gemini-decision:gemini-decision-2,local", cfg) is False


# ------------------------------------------------------------------ JevBrowserBridge tests
def test_validate_cdp_url_loopback_only():
    assert validate_cdp_url("http://127.0.0.1:9222/") == "http://127.0.0.1:9222"
    assert validate_cdp_url("ws://localhost:9222/devtools/page/1") == "ws://localhost:9222/devtools/page/1"
    with pytest.raises(ValueError, match="loopback"):
        validate_cdp_url("http://192.168.68.90:9222")
    with pytest.raises(ValueError, match="loopback"):
        validate_cdp_url("http://evil.example.com:9222")
    with pytest.raises(ValueError, match="http:// or ws://"):
        validate_cdp_url("https://127.0.0.1:9222")


def test_snapshot_to_candidates_and_screen_mapping():
    raw = {
        "url": "https://flights.example.com/search",
        "title": "Flights",
        "text": "Nonstop flights to Denver\nFree cancellation",
        "viewport": {"w": 1200, "h": 800, "screenX": 100, "screenY": 50, "chromeLeft": 0, "chromeTop": 88, "dpr": 2},
        "actions": [
            {
                "node": 7,
                "role": "checkbox",
                "label": "Free cancellation",
                "kind": "click",
                "editable": False,
                "value": "",
                "checked": "false",
                "rect": {"x": 200, "y": 120, "w": 24, "h": 24},
            },
            {
                "node": 8,
                "role": "button",
                "label": "Search Flights",
                "kind": "click",
                "editable": False,
                "value": "",
                "rect": {"x": 500, "y": 120, "w": 120, "h": 40},
            },
        ],
        "guards": {"7": [7, "checkbox", "Free cancellation"], "8": [8, "button", "Search Flights"]},
    }
    snap = snapshot_to_candidates(raw)
    assert len(snap.elements) == 2
    cb = snap.elements[0]
    assert cb["x"] == 300 and cb["y"] == 258 and cb["w"] == 24 and cb["h"] == 24
    assert cb["source"] == "cdp_dom" and cb["dom_node"] == 7 and cb["checked"] == "false"
    opt = format_jev_option(1, cb)
    assert "[1] checkbox 'Free cancellation'" in opt and "checked=false" in opt and "web" in opt

    # Deduplication keeps DOM element over overlapping AX duplicate
    ax = [
        {"role": "AXCheckBox", "title": "Free cancellation", "x": 302, "y": 259, "w": 24, "h": 24},
        {"role": "AXButton", "title": "Back", "x": 20, "y": 60, "w": 30, "h": 30},
    ]
    merged = merge_dom_and_ax(snap.elements, ax)
    assert len(merged) == 3  # 2 DOM + 1 non-overlapping AX Back button
    assert sum(1 for c in merged if c["source"] == "cdp_dom") == 2


# ------------------------------------------------------------------ 4-Tier Resolver tests
def test_resolver_tier0_cdp_fast_hit_with_hit_test_verification():
    snap = BrowserSnapshot(
        url="https://example.com",
        title="App",
        text="Click Submit",
        viewport={"screenX": 0, "screenY": 0, "chromeLeft": 0, "chromeTop": 0, "dpr": 1},
        elements=[
            {"id": "dom:42", "dom_node": 42, "role": "button", "title": "Submit Order", "label": "Submit Order",
             "x": 400, "y": 300, "w": 100, "h": 40, "source": "cdp_dom"}
        ],
        guards={"42": [42, "button", "Submit Order"]},
    )
    browser = _FakeBrowser(snap, hit_xy=(452, 321))
    grounder = _FakeGrounder((999, 999))
    res = Resolver(ax_query=None, grounder=grounder, frame=lambda: None, browser=browser)

    found = asyncio.run(res.find("Submit Order button"))
    assert found is not None
    assert found.via == "cdp_dom"
    assert (found.x, found.y) == (452, 321)
    assert found.dom_node == 42
    assert res.stats["cdp_fast"] == 1
    assert browser.hit_test_calls == 1
    assert grounder.calls == 0


def test_resolver_tier1_jev_indexed_choice_skips_slow_ax_wait():
    snap = BrowserSnapshot(
        url="https://travel.example.com",
        title="Stays in Lisbon",
        text="Casa Flora - Design stay - Free cancellation",
        viewport={"screenX": 0, "screenY": 0, "chromeLeft": 0, "chromeTop": 0, "dpr": 1},
        elements=[
            {"id": "dom:11", "dom_node": 11, "role": "link", "title": "Hotel Alpha", "label": "Hotel Alpha",
             "x": 100, "y": 200, "w": 200, "h": 40, "source": "cdp_dom"},
            {"id": "dom:12", "dom_node": 12, "role": "link", "title": "Casa Flora", "label": "Casa Flora",
             "x": 100, "y": 260, "w": 200, "h": 40, "source": "cdp_dom"},
        ],
        guards={"12": [12, "link", "Casa Flora"]},
    )
    browser = _FakeBrowser(snap, hit_xy=(200, 280))
    # Chooser picks option index 1 (Casa Flora in reading order)
    chooser = _FakeDecider("typesafe:jev-latest", choice_idx=1)

    async def empty_ax():
        return []

    res = Resolver(ax_query=empty_ax, grounder=None, frame=lambda: None, chooser=chooser, browser=browser)
    # Semantic description with zero lexical overlap -> jumps straight to JEV indexed choice without 1.5s AX sleep!
    found = asyncio.run(res.find("the boutique design stay listing", wait_s=1.5))
    assert found is not None
    assert found.via == "jev+dom"
    assert (found.x, found.y) == (200, 280)
    assert found.dom_node == 12
    assert found.ms < 400  # proves it did NOT block on the 1.5s AX retry loop
    assert res.stats["jev_dom_choice"] == 1
    assert chooser.calls[0]["state"]["indexed_action_space"] is True
    assert chooser.calls[0]["state"]["page"]["title"] == "Stays in Lisbon"


def test_resolver_tier2_falls_back_to_vision_grounder_when_not_in_dom_or_ax():
    snap = BrowserSnapshot(url="https://canvas.example.com", title="Canvas", text="", viewport={}, elements=[])
    browser = _FakeBrowser(snap)
    grounder = _FakeGrounder((612, 344))
    frame = Frame(b"\xff\xd8\xff", 1280, 720, 0.0)
    res = Resolver(ax_query=None, grounder=grounder, frame=lambda: frame, browser=browser)

    found = asyncio.run(res.find("play icon inside video canvas"))
    assert found is not None
    assert found.via == "grounder:fake-vision"
    assert (found.x, found.y) == (612, 344)
    assert res.stats["grounder"] == 1


def test_jev_browser_bridge_live_loopback_cdp_websocket_observe_and_click():
    """End-to-end async WebSocket CDP test: observe -> verify -> guarded click -> stale guard refusal."""
    import json
    from websockets.asyncio.server import serve

    cdp_calls: list[tuple[str, dict[str, Any]]] = []

    async def cdp_handler(ws):
        async for raw in ws:
            req = json.loads(raw)
            rid, method, params = req["id"], req["method"], req.get("params", {})
            cdp_calls.append((method, params))
            if method == "Runtime.evaluate":
                expr = params.get("expression", "")
                if "hitTest(7)" in expr:
                    val = {
                        "x": 212.0,
                        "y": 132.0,
                        "rect": {"x": 200, "y": 120, "w": 24, "h": 24},
                        "guard": [7, "button", "Book Now"],
                    }
                else:
                    val = {
                        "url": "https://demo.local/book",
                        "title": "Demo Booking",
                        "text": "Book Now",
                        "viewport": {"w": 1280, "h": 800, "screenX": 10, "screenY": 20, "chromeLeft": 0, "chromeTop": 80, "dpr": 1},
                        "actions": [
                            {
                                "node": 7,
                                "role": "button",
                                "label": "Book Now",
                                "kind": "click",
                                "editable": False,
                                "value": "",
                                "rect": {"x": 200, "y": 120, "w": 24, "h": 24},
                            }
                        ],
                        "guards": {"7": [7, "button", "Book Now"]},
                        "page_key": [1, "https://demo.local/book"],
                    }
                await ws.send(json.dumps({"id": rid, "result": {"result": {"value": val}}}))
            else:
                await ws.send(json.dumps({"id": rid, "result": {}}))

    async def scenario():
        async with serve(cdp_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            bridge = JevBrowserBridge(f"ws://127.0.0.1:{port}", cache_ttl_s=0.5)
            try:
                snap = await bridge.observe()
                assert snap is not None and snap.title == "Demo Booking"
                assert len(snap.elements) == 1
                assert snap.ms < 200

                # Stale guard must refuse click!
                refused = await bridge.click_node(7, expected_guard=[7, "button", "CHANGED"])
                assert refused is None

                # Fresh guard executes mousePressed + mouseReleased!
                clicked = await bridge.click_node(7, expected_guard=[7, "button", "Book Now"])
                assert clicked == {"x": 212.0, "y": 132.0, "dom_node": 7}
                mouse_events = [p["type"] for m, p in cdp_calls if m == "Input.dispatchMouseEvent"]
                assert mouse_events == ["mousePressed", "mouseReleased"]
            finally:
                await bridge.close()

    asyncio.run(scenario())

