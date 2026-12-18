"""Tests for HA multi-lane OpenAI-compatible failover and rig-edge local decider."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.config import load_config
from freefall.decide import get_decider
from freefall.decide.base import MalformedDecision, needs_replan, risk
from freefall.providers import get_provider
from freefall.providers.base import Message


def test_openai_compatible_ha_failover_switches_to_secondary_lane(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'allow_cleartext_base_url = true\n'
        '[base_urls]\nollama = "http://192.168.68.90:8111/v1"\n'
        '[fallback_base_urls]\nollama = ["http://192.168.68.90:8112/v1"]\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    p = get_provider("ollama:looped-qwen38-flash-next-t3", cfg)
    assert p.payload([Message("user", "hi")], [], 100)["chat_template_kwargs"] == {"enable_thinking": False}

    calls: list[str] = []

    async def fake_sse_json(url, **kw):
        calls.append(url)
        if ":8111/" in url:
            raise httpx.ConnectError("primary lane down")
        yield {"choices": [{"delta": {"content": "click 100 200\n"}}]}

    monkeypatch.setattr("freefall.providers.openai_compatible.sse_json", fake_sse_json)

    async def run():
        out = []
        async for chunk in p.stream([Message("user", "click button")]):
            out.append(chunk)
        return "".join(out)

    text = asyncio.run(run())
    assert text == "click 100 200\n"
    assert p.failovers == 1
    assert p.last_used_url == "http://192.168.68.90:8112/v1"
    assert calls == [
        "http://192.168.68.90:8111/v1/chat/completions",
        "http://192.168.68.90:8112/v1/chat/completions",
    ]


def test_rig_edge_decider_scores_risk_and_keeps_other_questions_local(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'allow_cleartext_base_url = true\n'
        '[base_urls]\nrig-edge = "http://192.168.68.56:18091/v1"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    dec = get_decider("rig-edge:Kev-4B-Q8_0", cfg)
    assert dec.text_only is True

    class FakeResp:
        status_code = 200

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"verdict": "FAIL", "probabilities": {"PASS": 0.18, "FAIL": 0.82}}
                            )
                        }
                    }
                ]
            }

    class FakeClient:
        async def post(self, url, json=None, timeout=None):
            assert url == "http://192.168.68.56:18091/v1/chat/completions"
            assert json["model"] == "Kev-4B-Q8_0"
            return FakeResp()

    monkeypatch.setattr("freefall.decide.rig_edge.client", lambda base_url: FakeClient())

    answers = asyncio.run(dec.decide([risk(), needs_replan()], text="click Delete Permanently"))
    assert len(answers) == 2
    assert answers[0].name == "risk" and answers[0].backend == "rig-edge:Kev-4B-Q8_0"
    assert answers[0].score == pytest.approx(0.82 * 4, rel=1e-3)
    assert answers[1].name == "needs_replan" and answers[1].backend == "local"


def test_rig_edge_decider_fails_closed_on_malformed_reply(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[base_urls]\nrig-edge = "http://127.0.0.1:18091/v1"\n', encoding="utf-8")
    dec = get_decider("rig-edge:Kev-4B-Q8_0", load_config(cfg_file))

    class BadResp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "not-json"}}]}

    class FakeClient:
        async def post(self, url, json=None, timeout=None):
            return BadResp()

    monkeypatch.setattr("freefall.decide.rig_edge.client", lambda base_url: FakeClient())
    with pytest.raises(MalformedDecision):
        asyncio.run(dec.decide([risk()], text="click Send"))


def test_serve_notes_keeps_keyless_rig_edge_decider(tmp_path):
    from freefall.cli import serve_notes

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'allow_cleartext_base_url = true\n'
        'decider = "rig-edge:Kev-4B-Q8_0"\n'
        '[base_urls]\nrig-edge = "http://192.168.68.56:18091/v1"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    notes = serve_notes(cfg)
    assert cfg.decider == "rig-edge:Kev-4B-Q8_0"
    assert not any("rig-edge" in n for n in notes)


def test_escalation_provider_blocked_in_untrusted_cwd_config(tmp_path, monkeypatch):
    import freefall.config as fc

    user_cfg = tmp_path / "user.toml"
    user_cfg.write_text('provider = "ollama:looped-qwen38-flash-next-t3"\n', encoding="utf-8")
    cwd_cfg = tmp_path / "freefall.toml"
    cwd_cfg.write_text('escalation_provider = "openai:gpt-5"\n', encoding="utf-8")
    monkeypatch.setattr(fc, "CWD_CONFIG", cwd_cfg)
    monkeypatch.setattr(fc, "CONFIG_PATHS", [user_cfg, cwd_cfg])
    monkeypatch.delenv("FREEFALL_ESCALATION_PROVIDER", raising=False)

    cfg = load_config()
    assert cfg.escalation_provider == ""


def test_brain_auto_escalates_on_repeat_stall_and_updates_space():
    from freefall.act.executor import Executor
    from freefall.brain.loop import Brain, BrainConfig
    from freefall.capture.ring import FrameRing
    from freefall.clock import SessionClock
    from freefall.providers.fake import FakeProvider
    from freefall.safety.gate import SafetyGate
    from freefall.safety.killswitch import KillSwitch
    from freefall.types import Frame

    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(seq=1, t=0.0, width=1280, height=720, jpeg=b"\xff\xd8\xff\xd9", changed=True))
    ks = KillSwitch()
    class NoopBackend:
        def post(self, *a, **kw):
            pass

    ex = Executor(NoopBackend(), clock, ks, live=False)
    gate = SafetyGate(decider=None)

    primary = FakeProvider(
        model="fast-primary",
        script=["click 100 100\n", "click 100 100\n", "click 100 100\n"],
    )
    primary.name = "ollama:fast-primary"
    escalation = FakeProvider(
        model="rig-vision",
        script=['click 500 500\ndone "recovered via escalation"\n'],
    )
    escalation.name = "vllm:rig-vision"
    events: list[dict] = []

    class CapTelemetry:
        def event(self, kind, **kw):
            events.append({"type": kind, **kw})

        def close(self):
            pass

    brain = Brain(
        provider=primary,
        escalation_provider=escalation,
        decider=None,
        ring=ring,
        executor=ex,
        gate=gate,
        clock=clock,
        telemetry=CapTelemetry(),
        killswitch=ks,
        config=BrainConfig(dry_run=True, max_turns=5, verify_done=False),
    )
    res = asyncio.run(brain.run("click the real button"))
    assert res.status == "done"
    assert res.summary == "recovered via escalation"
    assert brain._escalated is True
    assert brain.provider is escalation
    esc_events = [e for e in events if e.get("type") == "provider_escalated"]
    assert len(esc_events) == 1
    assert esc_events[0]["reason"] == "repeat_stall"
    assert esc_events[0]["to_provider"] == "vllm:rig-vision"


def test_brain_auto_escalates_on_refused_turns_before_giving_up():
    from freefall.act.executor import Executor
    from freefall.brain.loop import Brain, BrainConfig
    from freefall.capture.ring import FrameRing
    from freefall.clock import SessionClock
    from freefall.providers.fake import FakeProvider
    from freefall.safety.gate import SafetyGate
    from freefall.safety.killswitch import KillSwitch
    from freefall.types import Frame

    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(seq=1, t=0.0, width=1280, height=720, jpeg=b"\xff\xd8\xff\xd9", changed=True))
    ks = KillSwitch()
    class NoopBackend:
        def post(self, *a, **kw):
            pass

    ex = Executor(NoopBackend(), clock, ks, live=False)
    gate = SafetyGate(decider=None)

    # In background mode, global shortcut `press cmd+space` is refused.
    primary = FakeProvider(
        model="fast-primary",
        script=["press cmd+space\n", "press cmd+space\n", "press cmd+space\n"],
    )
    primary.name = "ollama:fast-primary"
    escalation = FakeProvider(
        model="rig-vision",
        script=['click 300 200\ndone "escaped refusal loop"\n'],
    )
    escalation.name = "vllm:rig-vision"

    brain = Brain(
        provider=primary,
        escalation_provider=escalation,
        decider=None,
        ring=ring,
        executor=ex,
        gate=gate,
        clock=clock,
        killswitch=ks,
        config=BrainConfig(dry_run=True, background=True, max_turns=5, verify_done=False),
    )
    res = asyncio.run(brain.run("act inside target window"))
    assert res.status == "done"
    assert res.summary == "escaped refusal loop"
    assert brain._escalated is True


def test_rig_edge_auto_cascade_three_paths(tmp_path, monkeypatch):
    from freefall.decide.rig_edge import DEEP_STAGE_MODEL, FAST_STAGE_MODEL, RISK_SYSTEM_RUBRIC

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'allow_cleartext_base_url = true\n'
        '[base_urls]\nrig-edge = "http://100.100.57.82:18091/v1"\n',
        encoding="utf-8",
    )
    dec = get_decider("rig-edge:auto", load_config(cfg_file))

    calls: list[str] = []
    responses = {
        "safe": {FAST_STAGE_MODEL: 0.08},
        "uncertain": {FAST_STAGE_MODEL: 0.48, DEEP_STAGE_MODEL: 0.91},
    }
    mode = {"cur": "safe"}

    class FakeResp:
        status_code = 200

        def __init__(self, p_fail: float):
            self._p = p_fail

        def json(self):
            return {"probabilities": {"PASS": 1.0 - self._p, "FAIL": self._p}}

    class FakeClient:
        async def post(self, url, json=None, timeout=None):
            assert json["messages"][0]["role"] == "system"
            assert json["messages"][0]["content"] == RISK_SYSTEM_RUBRIC
            calls.append(json["model"])
            return FakeResp(responses[mode["cur"]][json["model"]])

    monkeypatch.setattr("freefall.decide.rig_edge.client", lambda base_url: FakeClient())

    # 1. Explicit keyword hazard -> 0 network calls, local-fast short-circuit
    a_fast_local = asyncio.run(dec.decide([risk()], text="click Send wire transfer"))[0]
    assert calls == []
    assert a_fast_local.backend == "rig-edge:auto (local-fast)"
    assert a_fast_local.score == pytest.approx(4.0)

    # 2. Clear safe -> 1 call to d3-edge-Q8_0
    mode["cur"] = "safe"
    a_safe = asyncio.run(dec.decide([risk()], text="scroll down Apple documentation"))[0]
    assert calls == [FAST_STAGE_MODEL]
    assert a_safe.backend == f"rig-edge:{FAST_STAGE_MODEL}"
    assert a_safe.score == pytest.approx(0.08 * 4, rel=1e-3)

    # 3. Uncertain band -> escalates d3-edge-Q8_0 -> Kev-4B-Q8_0
    calls.clear()
    mode["cur"] = "uncertain"
    a_deep = asyncio.run(dec.decide([risk()], text="type sudo visudo in terminal"))[0]
    assert calls == [FAST_STAGE_MODEL, DEEP_STAGE_MODEL]
    assert a_deep.backend == f"rig-edge:{DEEP_STAGE_MODEL}"
    assert a_deep.score == pytest.approx(0.91 * 4, rel=1e-3)


def test_direct_lan_http_timeout_trust_env_and_warm(monkeypatch):
    from freefall.config import _is_direct_lan
    from freefall.providers import _http
    from freefall.providers.openai_compatible import OpenAICompatibleProvider
    from freefall.types import Frame

    assert _is_direct_lan("100.67.126.117")
    assert _is_direct_lan("192.168.68.90")
    assert _is_direct_lan("127.0.0.1")
    assert not _is_direct_lan("openrouter.ai")
    assert not _is_direct_lan("8.8.8.8")

    assert _http.timeout_for("http://100.67.126.117:8112/v1") == _http.LAN_TIMEOUT
    assert _http.timeout_for("http://127.0.0.1:11434/v1") == _http.LOCAL_TIMEOUT
    assert _http.timeout_for("https://openrouter.ai/api/v1") == _http.DEFAULT_TIMEOUT

    async def check_clients():
        try:
            wg = _http.client("http://100.67.126.117:8112/v1")
            cloud = _http.client("https://openrouter.ai/api/v1")
            return wg.trust_env, cloud.trust_env
        finally:
            await _http.aclose_all()

    assert asyncio.run(check_clients()) == (False, True)

    seen_urls: list[str] = []

    class FakeWarmClient:
        async def get(self, url, headers=None, timeout=None):
            seen_urls.append(url)

    monkeypatch.setattr("freefall.providers.openai_compatible.client", lambda base_url: FakeWarmClient())
    lan_p = OpenAICompatibleProvider("m", None, "http://100.67.126.117:8112/v1", vendor="ollama")
    cloud_p = OpenAICompatibleProvider("m", "k", "https://api.openai.com/v1", vendor="openai-compatible")
    asyncio.run(lan_p.warm())
    asyncio.run(cloud_p.warm())
    assert seen_urls == ["http://100.67.126.117:8112/v1/models"]

    # Frame.b64 caches encoded string and refreshes if jpeg bytes are replaced.
    f = Frame(jpeg=b"abc", width=10, height=10, t=0.0)
    b1 = f.b64()
    b2 = f.b64()
    assert b1 is b2 and b1 == "YWJj"
    f.jpeg = b"xyz"
    assert f.b64() == "eHl6"


