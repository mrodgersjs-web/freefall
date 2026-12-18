"""Wave 11 tests: recursive Shadow DOM + same-origin iframe traversal, sticky/virtualized
visibility accuracy in `jev_snapshot.js`, and multi-tab discovery + non-stealing
`find_tab` / `activate_tab` across Chrome, Brave, Arc, and Aside in `JevBrowserBridge`.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.server import serve

from freefall.live.jev_browser import (
    BrowserTab,
    JevBrowserBridge,
    identify_browser,
    score_tab_match,
    snapshot_to_candidates,
)

SNAPSHOT_JS_PATH = Path(__file__).resolve().parents[1] / "src" / "freefall" / "live" / "jev_snapshot.js"


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_snapshot_in_node(harness_js: str) -> dict[str, Any]:
    node = shutil.which("node")
    if not node:
        pytest.skip("node executable not available")
    snapshot_src = SNAPSHOT_JS_PATH.read_text(encoding="utf-8")
    script = harness_js.replace("__SNAPSHOT_JS__", snapshot_src)
    proc = subprocess.run(
        [node, "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# 1. Real JS execution tests for Shadow DOM, same-origin iframes, visibility
# ---------------------------------------------------------------------------


_DOM_HARNESS_PREAMBLE = r"""
class MockNode {
  constructor(tag, opts = {}) {
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.attrs = Object.assign({}, opts.attrs || {});
    this.style = Object.assign({display: 'block', visibility: 'visible', opacity: '1', position: 'static', overflow: 'visible'}, opts.style || {});
    this.rect = opts.rect || {x: 0, y: 0, width: 100, height: 30};
    this.parentElement = null;
    this.children = [];
    this.childNodes = [];
    this.ownerDocument = opts.ownerDocument || null;
    this.rootNode = null;
    this.isConnected = opts.isConnected !== false;
    this.shadowRoot = null;
    this.type = opts.type || this.attrs.type || '';
    this.value = opts.value ?? '';
    this.readOnly = !!opts.readOnly;
    this.disabled = !!opts.disabled;
    this.isContentEditable = this.attrs.contenteditable === 'true';
    this.offsetWidth = this.rect.width;
    this.offsetHeight = this.rect.height;
    this.innerText = opts.text || '';
    if (opts.text) {
      this.childNodes.push({nodeType: 3, textContent: opts.text, parentElement: this});
    }
    if (opts.crossOrigin) {
      Object.defineProperty(this, 'contentDocument', {
        get() { throw new Error('SecurityError: Blocked a frame with origin'); }
      });
    } else if (opts.contentDocument) {
      this.contentDocument = opts.contentDocument;
    }
  }
  append(child) {
    child.parentElement = this;
    child.ownerDocument = this.ownerDocument;
    child.rootNode = this.rootNode || this.ownerDocument;
    this.children.push(child);
    this.childNodes.push(child);
    return child;
  }
  attachShadow() {
    const sr = new MockRoot(this.ownerDocument, this);
    this.shadowRoot = sr;
    return sr;
  }
  getRootNode() { return this.rootNode || this.ownerDocument; }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); }
  getBoundingClientRect() {
    const r = this.rect;
    return {x: r.x, y: r.y, left: r.x, top: r.y, right: r.x + r.width, bottom: r.y + r.height, width: r.width, height: r.height};
  }
  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentElement;
    }
    return false;
  }
  matches(sel) {
    return sel.split(',').some(part => {
      const s = part.trim();
      if (!s) return false;
      if (s === '*') return true;
      if (s === ':disabled') return this.disabled || this.hasAttribute('disabled');
      if (s === 'a[href]') return this.tagName === 'A' && this.hasAttribute('href');
      if (s === '[contenteditable="true"]') return this.isContentEditable;
      const m = s.match(/^\[([a-z0-9_-]+)(?:="([^"]*)")?\]$/i);
      if (m) {
        if (!this.hasAttribute(m[1])) return false;
        return m[2] === undefined ? true : this.getAttribute(m[1]) === m[2];
      }
      return this.tagName === s.toUpperCase();
    });
  }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (cur.matches(sel)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const visit = n => {
      for (const c of n.children) {
        if (c.matches(sel)) out.push(c);
        visit(c);
      }
    };
    visit(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  getElementsByTagName(t) { return this.querySelectorAll(t); }
}

class MockRoot {
  constructor(ownerDocument, host = null) {
    this.ownerDocument = ownerDocument;
    this.host = host;
    this.children = [];
    this.childNodes = [];
    this.activeElement = null;
    this.hitFn = null;
  }
  append(child) {
    child.ownerDocument = this.ownerDocument;
    child.rootNode = this;
    this.children.push(child);
    this.childNodes.push(child);
    return child;
  }
  querySelectorAll(sel) {
    const out = [];
    const visit = list => {
      for (const c of list) {
        if (c.matches(sel)) out.push(c);
        visit(c.children);
      }
    };
    visit(this.children);
    return out;
  }
  getElementById(id) {
    return this.querySelectorAll('*').find(e => e.getAttribute('id') === id) || null;
  }
  elementFromPoint(x, y) {
    if (this.hitFn) return this.hitFn(x, y);
    const hits = this.querySelectorAll('*').filter(e => {
      if (e.style.display === 'none' || e.style.visibility === 'hidden') return false;
      const r = e.getBoundingClientRect();
      return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
    });
    return hits.length ? hits[hits.length - 1] : null;
  }
}

class MockDocument extends MockRoot {
  constructor(title = 'Test') {
    super(null, null);
    this.ownerDocument = this;
    this.title = title;
    this.body = new MockNode('body', {ownerDocument: this, rect: {x: 0, y: 0, width: 1280, height: 720}});
    this.body.rootNode = this;
    this.children.push(this.body);
    this.documentElement = {scrollTop: 0, scrollLeft: 0};
    this.defaultView = {
      getComputedStyle: el => el.style,
      NodeFilter: {SHOW_TEXT: 4},
      Event: class { constructor(t) { this.type = t; } },
    };
  }
  createTreeWalker() { return {nextNode: () => null}; }
}

globalThis.window = globalThis;
globalThis.innerWidth = 1280;
globalThis.innerHeight = 720;
globalThis.outerWidth = 1280;
globalThis.outerHeight = 800;
globalThis.screenX = 0;
globalThis.screenY = 0;
globalThis.scrollX = 0;
globalThis.scrollY = 0;
globalThis.devicePixelRatio = 1;
globalThis.location = {href: 'https://app.example.test/workspace'};
globalThis.performance = {timeOrigin: 1000};
globalThis.getComputedStyle = el => el.style;
globalThis.NodeFilter = {SHOW_TEXT: 4};
globalThis.Event = class { constructor(t) { this.type = t; } };
"""


def test_jev_snapshot_recursive_shadow_dom_and_same_origin_iframe_offsets():
    harness = (
        _DOM_HARNESS_PREAMBLE
        + r"""
const doc = new MockDocument('Nested App');
globalThis.document = doc;

// 1. Nested Open Shadow DOM (depth 1 + depth 2)
const host1 = doc.body.append(new MockNode('custom-card', {ownerDocument: doc, rect: {x: 20, y: 20, width: 300, height: 120}}));
const sr1 = host1.attachShadow();
const lbl = sr1.append(new MockNode('span', {ownerDocument: doc, attrs: {id: 'lbl-save'}, text: 'Save Shadow'}));
const host2 = sr1.append(new MockNode('inner-widget', {ownerDocument: doc, rect: {x: 40, y: 40, width: 120, height: 40}}));
const sr2 = host2.attachShadow();
const shadowBtn = sr2.append(new MockNode('button', {
  ownerDocument: doc,
  attrs: {'aria-label': 'Deep Shadow Submit'},
  rect: {x: 40, y: 40, width: 120, height: 40},
}));
const directShadowBtn = sr1.append(new MockNode('button', {
  ownerDocument: doc,
  attrs: {'aria-labelledby': 'lbl-save'},
  rect: {x: 180, y: 40, width: 100, height: 36},
}));

// Hidden shadow host (aria-hidden on host hides descendants across shadow boundary)
const hiddenHost = doc.body.append(new MockNode('div', {
  ownerDocument: doc,
  attrs: {'aria-hidden': 'true'},
  rect: {x: 20, y: 200, width: 100, height: 40},
}));
const hiddenSr = hiddenHost.attachShadow();
hiddenSr.append(new MockNode('button', {ownerDocument: doc, text: 'Hidden Shadow Button', rect: {x: 20, y: 200, width: 100, height: 40}}));

// 2. Nested same-origin iframes with border + padding offsets:
// Outer iframe: (100, 80), border=4, padding=6 -> content origin (110, 90)
// Inner iframe: local (50, 30), border=2, padding=3 -> accumulated origin (165, 125)
// Inner button: local (20, 15, 80, 30) -> absolute top-level rect (185, 140, 80, 30), center (225, 155)
const innerDoc = new MockDocument('Inner Frame');
const innerBtn = innerDoc.body.append(new MockNode('button', {
  ownerDocument: innerDoc,
  text: 'Pay Invoice',
  rect: {x: 20, y: 15, width: 80, height: 30},
}));

const outerDoc = new MockDocument('Outer Frame');
const innerIframe = outerDoc.body.append(new MockNode('iframe', {
  ownerDocument: outerDoc,
  contentDocument: innerDoc,
  rect: {x: 50, y: 30, width: 300, height: 200},
  style: {borderLeftWidth: '2px', borderTopWidth: '2px', borderRightWidth: '2px', borderBottomWidth: '2px',
          paddingLeft: '3px', paddingTop: '3px', paddingRight: '3px', paddingBottom: '3px'},
}));

const outerIframe = doc.body.append(new MockNode('iframe', {
  ownerDocument: doc,
  contentDocument: outerDoc,
  rect: {x: 100, y: 80, width: 500, height: 360},
  style: {borderLeftWidth: '4px', borderTopWidth: '4px', borderRightWidth: '4px', borderBottomWidth: '4px',
          paddingLeft: '6px', paddingTop: '6px', paddingRight: '6px', paddingBottom: '6px'},
}));

// 3. Cross-origin iframe throws SecurityError -> must not crash snapshot
doc.body.append(new MockNode('iframe', {
  ownerDocument: doc,
  crossOrigin: true,
  rect: {x: 700, y: 80, width: 300, height: 200},
}));

const snap = __SNAPSHOT_JS__;
const byLabel = Object.fromEntries(snap.actions.map(a => [a.label, a]));
const hits = {};
for (const a of snap.actions) {
  hits[a.label] = window.__jevFast.hitTest(a.node);
}
console.log(JSON.stringify({byLabel, hits}));
"""
    )
    out = _run_snapshot_in_node(harness)
    by_label = out["byLabel"]
    hits = out["hits"]

    assert "Hidden Shadow Button" not in by_label

    # Depth 1 shadow button (aria-labelledby inside shadowRoot)
    save_btn = by_label["Save Shadow"]
    assert save_btn["shadow_depth"] == 1
    assert save_btn["frame_depth"] == 0
    assert hits["Save Shadow"]["x"] == 230
    assert hits["Save Shadow"]["y"] == 58

    # Depth 2 nested shadow button
    deep_btn = by_label["Deep Shadow Submit"]
    assert deep_btn["shadow_depth"] == 2
    assert deep_btn["rect"] == {"x": 40, "y": 40, "w": 120, "h": 40}
    assert hits["Deep Shadow Submit"]["x"] == 100
    assert hits["Deep Shadow Submit"]["y"] == 60

    # Depth 2 nested same-origin iframe button with accumulated border+padding geometry
    pay_btn = by_label["Pay Invoice"]
    assert pay_btn["frame_depth"] == 2
    assert len(pay_btn["frame_path"]) == 2
    assert pay_btn["rect"] == {"x": 185, "y": 140, "w": 80, "h": 30}
    assert pay_btn["click_point"] == {"x": 225, "y": 155}
    assert hits["Pay Invoice"]["x"] == 225
    assert hits["Pay Invoice"]["y"] == 155


def test_jev_snapshot_virtualized_list_clipping_and_sticky_header_occlusion():
    harness = (
        _DOM_HARNESS_PREAMBLE
        + r"""
const doc = new MockDocument('Virtualized Board');
globalThis.document = doc;

// Scrollable virtualized list container clipped to y=[0..300]
const scroller = doc.body.append(new MockNode('div', {
  ownerDocument: doc,
  rect: {x: 0, y: 0, width: 600, height: 300},
  style: {overflowY: 'auto', position: 'relative'},
}));

// Row 1: completely under sticky header (y=0..48) -> occluded, must NOT be returned
const coveredRow = scroller.append(new MockNode('button', {
  ownerDocument: doc,
  text: 'Covered Under Sticky',
  rect: {x: 20, y: 10, width: 200, height: 32},
}));

// Row 2: partially overlapped by sticky header (y=32..80; exposed y=48..80) -> click point must escape below y=48
const partialRow = scroller.append(new MockNode('button', {
  ownerDocument: doc,
  text: 'Partial Under Sticky',
  rect: {x: 20, y: 32, width: 200, height: 48},
}));

// Row 3: fully visible inside scroll viewport (y=140..180)
const clearRow = scroller.append(new MockNode('button', {
  ownerDocument: doc,
  text: 'Visible Row',
  rect: {x: 20, y: 140, width: 200, height: 40},
}));

// Row 4: virtualized buffer row mounted below scroll viewport (y=360..400, outside container height 300)
const offscreenRow = scroller.append(new MockNode('button', {
  ownerDocument: doc,
  text: 'Offscreen Virtualized Row',
  rect: {x: 20, y: 360, width: 200, height: 40},
}));

// Sticky header painted on top at y=[0..48]
const stickyHeader = doc.body.append(new MockNode('header', {
  ownerDocument: doc,
  rect: {x: 0, y: 0, width: 600, height: 48},
  style: {position: 'sticky', top: '0px', zIndex: '50'},
}));

// Custom hit-test honoring sticky header z-index above rows
doc.hitFn = (x, y) => {
  if (x >= 0 && x <= 600 && y >= 0 && y <= 48) return stickyHeader;
  for (const el of [clearRow, partialRow, coveredRow]) {
    const r = el.getBoundingClientRect();
    if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom && y <= 300) return el;
  }
  return doc.body;
};

const snap = __SNAPSHOT_JS__;
const byLabel = Object.fromEntries(snap.actions.map(a => [a.label, a]));
const partialHit = byLabel['Partial Under Sticky'] ? window.__jevFast.hitTest(byLabel['Partial Under Sticky'].node) : null;
console.log(JSON.stringify({byLabel, partialHit}));
"""
    )
    out = _run_snapshot_in_node(harness)
    by_label = out["byLabel"]
    partial_hit = out["partialHit"]

    # Fully occluded and virtualized offscreen rows must be excluded
    assert "Covered Under Sticky" not in by_label
    assert "Offscreen Virtualized Row" not in by_label

    # Clean visible row gets full visibility score
    vis = by_label["Visible Row"]
    assert vis["visibility_score"] == 1.0
    assert vis["occluded"] is False

    # Partially occluded row shifts click_point cleanly below the sticky header (y > 48)
    part = by_label["Partial Under Sticky"]
    assert part["occluded"] is False
    assert part["click_point"]["y"] > 48
    assert 0.0 < part["visibility_score"] < 1.0
    assert partial_hit is not None and partial_hit["y"] > 48


# ---------------------------------------------------------------------------
# 2. Unit tests: browser identification, tab scoring, candidate visibility
# ---------------------------------------------------------------------------


def test_identify_browser_and_tab_match_scoring():
    assert identify_browser({"Browser": "Aside/1.4 Chrome/134.0"}) == "aside"
    assert identify_browser({"Browser": "Chrome/134.0", "User-Agent": "Mozilla/5.0 Arc/1.78"}) == "arc"
    assert identify_browser({"Browser": "Brave/1.75 Chrome/133.0"}) == "brave"
    assert identify_browser({"Browser": "Chrome/134.0.6998.88"}) == "chrome"
    assert identify_browser(None, default_port=9333) == "aside"

    tabs = [
        BrowserTab("t1", "Linear - Sprint Board", "https://linear.app/rig/board", "ws://127.0.0.1:9222/t1", "chrome", 9222),
        BrowserTab("t2", "Billing Dashboard", "https://stripe.com/billing", "ws://127.0.0.1:9223/t2", "brave", 9223),
        BrowserTab("t3", "Zephium Work Canvas", "http://127.0.0.1:4950/", "ws://127.0.0.1:9333/t3", "aside", 9333),
        BrowserTab("t4", "Extensions", "chrome://extensions", "ws://127.0.0.1:9222/t4", "chrome", 9222),
    ]
    assert score_tab_match(tabs[0], "linear") > 0.8
    assert score_tab_match(tabs[1], "brave billing") > score_tab_match(tabs[0], "brave billing")
    assert score_tab_match(tabs[2], "aside canvas") > 0.7
    assert score_tab_match(tabs[0], "t1") == 1.0
    # Internal chrome:// URLs are down-weighted
    assert score_tab_match(tabs[3], "extensions") < 0.4


def test_snapshot_to_candidates_filters_occluded_and_maps_click_point():
    raw = {
        "url": "https://example.test",
        "title": "Demo",
        "text": "",
        "viewport": {"w": 1280, "h": 720, "screenX": 0, "screenY": 0, "chromeLeft": 0, "chromeTop": 80, "dpr": 1},
        "actions": [
            {
                "node": 1,
                "role": "button",
                "label": "Occluded",
                "rect": {"x": 20, "y": 10, "w": 100, "h": 30},
                "visibility_score": 0.0,
                "occluded": True,
            },
            {
                "node": 2,
                "role": "button",
                "label": "Partial",
                "rect": {"x": 20, "y": 50, "w": 100, "h": 30},
                "click_point": {"x": 70, "y": 72},
                "visibility_score": 0.72,
                "visible_ratio": 0.72,
                "occluded": False,
                "shadow_depth": 1,
                "frame_depth": 2,
                "frame_path": [10, 11],
            },
        ],
        "guards": {},
    }
    snap = snapshot_to_candidates(raw)
    assert len(snap.elements) == 1
    el = snap.elements[0]
    assert el["label"] == "Partial"
    assert el["y"] == 80 + 72  # uses unoccluded click_point shifted by chromeTop
    assert el["visibility_score"] == 0.72
    assert el["shadow_depth"] == 1
    assert el["frame_depth"] == 2
    assert el["frame_path"] == [10, 11]


# ---------------------------------------------------------------------------
# 3. Live loopback multi-browser HTTP + WebSocket CDP tests
# ---------------------------------------------------------------------------


class _MockBrowserCDP:
    """Loopback HTTP (/json/version, /json/list, /json/activate/<id>) + WS server for one browser."""

    def __init__(self, browser_banner: str, tabs: list[dict[str, Any]], *, support_http_activate: bool = True):
        self.browser_banner = browser_banner
        self.tabs = tabs
        self.support_http_activate = support_http_activate
        self.http_port = _unused_port()
        self.ws_port = _unused_port()
        self.http_activated: list[str] = []
        self.cdp_activated: list[str] = []
        self._httpd: HTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._ws_server: Any = None

    async def start(self) -> None:
        parent = self

        async def _ws_handler(ws):
            path = ws.request.path
            tab = next((t for t in parent.tabs if path.endswith("/" + t["id"])), parent.tabs[0])
            async for raw in ws:
                req = json.loads(raw)
                rid = req["id"]
                method = req["method"]
                params = req.get("params") or {}
                if method == "Target.activateTarget":
                    parent.cdp_activated.append(str(params.get("targetId") or ""))
                    await ws.send(json.dumps({"id": rid, "result": {}}))
                elif method == "Runtime.evaluate":
                    val = {
                        "url": tab["url"],
                        "title": tab["title"],
                        "text": tab["title"],
                        "viewport": {"w": 1280, "h": 720, "screenX": 0, "screenY": 0, "chromeLeft": 0, "chromeTop": 80, "dpr": 1},
                        "actions": [
                            {
                                "node": 1,
                                "role": "button",
                                "label": tab["button"],
                                "kind": "click",
                                "editable": False,
                                "value": "",
                                "rect": {"x": 100, "y": 100, "w": 120, "h": 40},
                                "click_point": {"x": 160, "y": 120},
                                "visibility_score": 1.0,
                                "occluded": False,
                                "shadow_depth": tab.get("shadow_depth", 0),
                                "frame_depth": tab.get("frame_depth", 0),
                            }
                        ],
                        "guards": {"1": [1, "button", tab["button"]]},
                        "page_key": [tab["id"], 1],
                    }
                    await ws.send(json.dumps({"id": rid, "result": {"result": {"value": val}}}))
                else:
                    await ws.send(json.dumps({"id": rid, "result": {}}))

        self._ws_server = await serve(_ws_handler, "127.0.0.1", self.ws_port)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/json/version":
                    body = json.dumps({"Browser": parent.browser_banner, "User-Agent": parent.browser_banner}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/json/list":
                    items = []
                    for t in parent.tabs:
                        items.append(
                            {
                                "id": t["id"],
                                "type": t.get("type", "page"),
                                "title": t["title"],
                                "url": t["url"],
                                "webSocketDebuggerUrl": t.get(
                                    "ws_override", f"ws://127.0.0.1:{parent.ws_port}/devtools/page/{t['id']}"
                                ),
                            }
                        )
                    body = json.dumps(items).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/json/activate/"):
                    tid = self.path.split("/json/activate/", 1)[1]
                    if parent.support_http_activate:
                        parent.http_activated.append(tid)
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(b"Target activated")
                    else:
                        self.send_response(404)
                        self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

        self._httpd = HTTPServer(("127.0.0.1", self.http_port), Handler)
        self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._http_thread.start()

    async def stop(self) -> None:
        if self._ws_server is not None:
            self._ws_server.close()
            await self._ws_server.wait_closed()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


def test_multi_tab_discovery_find_tab_and_non_stealing_activate_across_four_browsers():
    async def run():
        chrome = _MockBrowserCDP(
            "Chrome/134.0.6998.88",
            [
                {"id": "chr-1", "title": "GitHub Pull Requests", "url": "https://github.com/org/repo/pulls", "button": "Merge PR"},
                {"id": "chr-evil", "title": "Remote Spoof", "url": "https://evil.example", "button": "Nope", "ws_override": "ws://evil.example:9222/page/1"},
            ],
        )
        brave = _MockBrowserCDP(
            "Brave/1.75 Chrome/133.0",
            [{"id": "brv-1", "title": "Stripe Billing", "url": "https://dashboard.stripe.com/billing", "button": "Download Invoice"}],
        )
        arc = _MockBrowserCDP(
            "Chrome/134.0 Arc/1.78",
            [{"id": "arc-1", "title": "Linear Issues", "url": "https://linear.app/rig/issues", "button": "Create Issue", "shadow_depth": 1}],
            support_http_activate=False,  # exercises CDP Target.activateTarget fallback
        )
        aside = _MockBrowserCDP(
            "Aside/1.4 Chrome/134.0",
            [{"id": "asd-1", "title": "Zephium Studio", "url": "http://127.0.0.1:4950/studio", "button": "Run Flow", "frame_depth": 1}],
        )
        servers = [chrome, brave, arc, aside]
        for srv in servers:
            await srv.start()
        bridge = JevBrowserBridge(
            "auto",
            cdp_ports=tuple(srv.http_port for srv in servers),
            auto_discover=True,
            timeout_s=1.0,
        )
        try:
            tabs = await bridge.list_tabs()
            # Must discover all 4 loopback tabs and reject the non-loopback spoofed target
            assert {t.target_id for t in tabs} == {"chr-1", "brv-1", "arc-1", "asd-1"}
            assert {t.browser for t in tabs} == {"chrome", "brave", "arc", "aside"}

            # Fast tab matching across browsers
            found_brave = await bridge.find_tab("stripe billing")
            assert found_brave is not None and found_brave.target_id == "brv-1" and found_brave.browser == "brave"

            found_arc = await bridge.find_tab("arc linear")
            assert found_arc is not None and found_arc.target_id == "arc-1" and found_arc.browser == "arc"

            found_aside = await bridge.find_tab("zephium", browser="aside")
            assert found_aside is not None and found_aside.target_id == "asd-1"

            # Activate Brave tab via loopback HTTP /json/activate + direct WS switch (cursor-free)
            activated = await bridge.activate_tab("brv-1")
            assert activated is not None and activated.active is True
            assert brave.http_activated == ["brv-1"]
            snap1 = await bridge.observe(force=True)
            assert snap1 is not None and snap1.title == "Stripe Billing"
            assert snap1.elements[0]["label"] == "Download Invoice"

            # Switch directly to Arc tab (HTTP activate returns 404 -> falls back to CDP Target.activateTarget)
            activated_arc = await bridge.activate_tab("arc-1")
            assert activated_arc is not None and bridge.active_tab.target_id == "arc-1"
            assert arc.cdp_activated == ["arc-1"]
            snap2 = await bridge.observe(force=True)
            assert snap2 is not None and snap2.title == "Linear Issues"
            assert snap2.elements[0]["label"] == "Create Issue"
            assert snap2.elements[0]["shadow_depth"] == 1
            assert bridge.stats["tab_switches"] == 2
        finally:
            await bridge.close()
            for srv in servers:
                await srv.stop()

    asyncio.run(run())
