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
