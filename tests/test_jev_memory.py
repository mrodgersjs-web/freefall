"""Wave 8 JEV Tier-0 selector memory tests: bounded LRU, privacy floors, and <5ms repeat clicks."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

from freefall.clock import SessionClock
from freefall.elements import ElementStore, ElementTable
from freefall.live.agent import LiveAgent
from freefall.live.jev_memory import (
    JevSelectorMemory,
    build_anchor_hint,
    normalize_phrase,
    normalize_scope,
)
from freefall.live.resolve import Resolver
from freefall.types import Frame


# ------------------------------------------------------------------ 1. Bounded LRU + Persistence
def test_jev_memory_bounded_lru_eviction_and_recency(tmp_path) -> None:
    path = tmp_path / "jev_selectors.json"
    mem = JevSelectorMemory(max_entries=3, path=path)

    mem.remember("https://app.example.com/a", "Submit button", role="button", label="Submit", hint="dom:button#sub")
    mem.remember("https://app.example.com/b", "Cancel button", role="button", label="Cancel", hint="dom:button#can")
    mem.remember("https://app.example.com/c", "Export CSV", role="button", label="Export CSV", hint="aria:Export CSV")
    assert len(mem) == 3

    # Touch "Submit button" so "Cancel button" becomes least recently used.
    hit = mem.lookup("https://app.example.com/other?x=1", "the submit button")
    assert hit is not None and hit.label == "Submit" and hit.role == "button"

    # Adding a 4th entry must evict "Cancel button", keeping Submit, Export CSV, Settings.
    mem.remember("app.example.com", "Settings", role="button", label="Settings", hint="dom:button#cfg")
    assert len(mem) == 3
    assert mem.stats["evictions"] == 1
    assert mem.lookup("app.example.com", "Cancel button") is None
    assert mem.lookup("app.example.com", "Submit button") is not None
    assert mem.lookup("app.example.com", "Settings") is not None

    # Persisted JSON reloads identically and stores strictly structural fields.
    reloaded = JevSelectorMemory(max_entries=3, path=path)
    assert len(reloaded) == 3
    raw_disk = json.loads(path.read_text(encoding="utf-8"))
    for entry in raw_disk["entries"]:
        assert set(entry.keys()) == {"scope", "phrase", "role", "label", "hint", "hits", "updated_t"}


# ------------------------------------------------------------------ 2. Strict Privacy Guarantees
def test_jev_memory_never_stores_secrets_typed_values_or_url_credentials(tmp_path) -> None:
    path = tmp_path / "jev_selectors.json"
    mem = JevSelectorMemory(max_entries=32, path=path)

    # URL scope must strip credentials, path, query, and tokens.
    assert normalize_scope("https://alice:s3cr3t@bank.example.com:8443/pay?token=eyJabc#frag") == "bank.example.com"
    assert normalize_phrase("Click the Search Button!") == "search button"

    # Reject password/secure roles and secret-looking labels/hints/phrases.
    assert mem.remember("bank.example.com", "password field", role="AXSecureTextField", label="Password") is None
    assert mem.remember("bank.example.com", "login input", role="password", label="Login") is None
    assert mem.remember("bank.example.com", "enter OTP", role="textbox", label="One-time code") is None
    fake_tok = "sk-" + "live" + "1234567890abcd"
    assert mem.remember("app.example.com", "API field", role="textbox", label=fake_tok) is None
    assert mem.remember("app.example.com", f"click {fake_tok}", role="button", label="Save") is None
    assert mem.remember("app.example.com", "Save", role="button", label="Save", hint=f"Bearer {fake_tok}") is None
    assert len(mem) == 0 and mem.stats["rejected"] == 6

    # build_anchor_hint must ignore `.value` (typed user text) completely.
    cand = {
        "role": "textbox",
        "title": "Search",
        "value": "my private medical note 12345",
        "id": "search-input",
        "x": 100,
        "y": 50,
        "w": 200,
        "h": 30,
    }
    role, label, hint = build_anchor_hint(cand)
    assert role == "textbox" and label == "Search" and hint == "dom:textbox#search-input"
    assert "private medical" not in (role + label + hint)

    # Disk file never contains typed values even after storing a valid anchor.
    mem.remember("app.example.com", "search box", role=role, label=label, hint=hint)
    disk_text = path.read_text(encoding="utf-8")
    assert "private medical" not in disk_text and fake_tok not in disk_text


# ------------------------------------------------------------------ 3. Tier-0 Resolver + LiveAgent Verified Clicks
class _FakeBrowser:
    def __init__(self, url: str, elements: list[dict], *, hit_ok: bool = True) -> None:
        self.transport = "cdp_ws"
        self.hit_ok = hit_ok
        self.observe_calls = 0
        self.hit_calls = 0
        self.last_snapshot = SimpleNamespace(
            url=url,
            title="Checkout",
            text="Submit",
            viewport={"w": 1280, "h": 720},
            elements=elements,
            guards={str(e["dom_node"]): e.get("guard") for e in elements if "dom_node" in e},
            page_key="v1",
            t=time.monotonic(),
            transport="cdp_ws",
        )

    async def observe(self, force: bool = False):
        self.observe_calls += 1
        return self.last_snapshot

    async def verify_and_hit_test(self, dom_node: int, expected_guard=None):
        self.hit_calls += 1
        if not self.hit_ok:
            return None
        for el in self.last_snapshot.elements:
            if el.get("dom_node") == dom_node:
                return int(el["x"] + el["w"] / 2), int(el["y"] + el["h"] / 2)
        return None


def test_jev_memory_tier0_hit_under_5ms_and_stale_invalidation() -> None:
    async def go():
        mem = JevSelectorMemory(max_entries=16)
        dom_el = {
            "role": "button",
            "label": "Submit Order",
            "title": "Submit Order",
            "id": "submit-order",
            "x": 800,
            "y": 400,
            "w": 120,
            "h": 44,
            "source": "cdp_dom",
            "dom_node": 7,
            "guard": [7, "button", "Submit Order"],
        }
        browser = _FakeBrowser("https://shop.example.com/checkout?session=xyz", [dom_el])
        ax_calls = 0

        async def ax_query():
            nonlocal ax_calls
            ax_calls += 1
            return []

        resolver = Resolver(ax_query, None, lambda: None, browser=browser, selector_memory=mem)

        # 1. Cold lookup uses CDP DOM and does NOT populate memory until click is verified.
        f1 = await resolver.find("submit order button")
        assert f1 is not None and f1.via == "cdp_dom"
        assert len(mem) == 0 and browser.observe_calls == 1

        # 2. Persist after verified click.
        anchor = resolver.record_verified_anchor("submit order button", f1)
        assert anchor is not None and anchor.role == "button" and anchor.label == "Submit Order"

        # 3. Repeat lookup hits Tier-0 JEV selector memory in <5ms WITHOUT calling observe() or ax_query().
        ax_before = ax_calls
        obs_before = browser.observe_calls
        t0 = time.perf_counter()
        f2 = await resolver.find("submit order button")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert f2 is not None and f2.via == "jev_memory"
        assert (f2.x, f2.y) == (860, 422)
        assert elapsed_ms < 5.0
        assert ax_calls == ax_before and browser.observe_calls == obs_before
        assert resolver.stats["memory_hit"] == 1

        # 4. If cached DOM node goes stale (hit_test fails), memory auto-invalidates and falls back cleanly.
        browser.hit_ok = False
        f3 = await resolver.find("submit order button")
        assert resolver.stats["memory_stale"] == 1
        assert mem.lookup("shop.example.com", "submit order button") is None
        assert f3 is not None and f3.via == "cdp_dom"

    asyncio.run(go())


def test_live_agent_persists_anchor_only_after_verified_click_not_denied() -> None:
    class _DummySession:
        def __init__(self, outcome: str) -> None:
            self.outcome = outcome
            self.clock = SessionClock()
            self.ring = SimpleNamespace(newest=lambda: Frame(b"\xff\xd8", 1280, 720, 1.0, seq=1))
            self.target_app = "Safari"

        def live_turn(self):
            from contextlib import nullcontext

            return nullcontext(True)

        async def live_act(self, lines):
            return [f"{lines[-1]} ({self.outcome})"]

        async def emit(self, *args, **kwargs):
            pass

    class _DummyBackend:
        name = "fake:live"
        model = "fake"
        full_duplex = False

    async def go():
        mem = JevSelectorMemory(max_entries=16)
        store = ElementStore()
        store.put(
            ElementTable(
                table="t1",
                frame_seq=1,
                width=1280,
                height=720,
                elements={1: {"role": "AXButton", "title": "Export", "x": 100, "y": 200, "w": 80, "h": 28}},
            )
        )

        async def ax_query():
            return list(store.latest.elements.values())

        # Denied click must NEVER save to selector memory.
        denied_sess = _DummySession("denied: user declined")
        r_denied = Resolver(ax_query, None, denied_sess.ring.newest, elements=store, selector_memory=mem, scope_fn=lambda: "Safari")
        agent_denied = LiveAgent(denied_sess, _DummyBackend(), r_denied, decider=None)
        res_denied = await agent_denied.act(['click @"Export"'])
        assert res_denied["ok"] is False
        assert len(mem) == 0

        # Verified successful click MUST save structural anchor, and repeat click hits Tier-0 jev_memory!
        ok_sess = _DummySession("ok")
        r_ok = Resolver(ax_query, None, ok_sess.ring.newest, elements=store, selector_memory=mem, scope_fn=lambda: "Safari")
        agent_ok = LiveAgent(ok_sess, _DummyBackend(), r_ok, decider=None)
        res_ok = await agent_ok.act(['click @"Export"'])
        assert res_ok["ok"] is True
        assert mem.lookup("Safari", "Export") is not None
        # Repeat click hits Tier-0 memory directly.
        res_ok2 = await agent_ok.act(['click @"Export"'])
        assert res_ok2["ok"] is True
        assert r_ok.stats["memory_hit"] >= 1

    asyncio.run(go())
