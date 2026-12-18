"""Wave 6 macOS & Brain UX correctness regression tests (#2048, #2033, #2034)."""

from __future__ import annotations

import asyncio

import pytest

from freefall.brain.loop import moves_focus
from freefall.commands import parse_line
from freefall.decide.base import Answer, Question
from freefall.elements import ElementStore
from freefall.providers.base import Message, StreamTiming
from test_brain import _live
from test_gate_round3 import STATE, lag, run as run_gate
from test_server import send

BAR = dict(role="AXTextField", title="Address and search bar")
COMPOSER = dict(role="AXTextArea", title="Message")


# ------------------------------------------------------------------ #2048
def _report_focus_after_every_line(focus: dict | None):
    async def on_cmd(ws, c, ran):
        await asyncio.sleep(0.05)
        if focus is not None:
            await send(ws, "client.state", **STATE, ax_focus=dict(focus, after_cmd=c["cmd_id"]))

    return on_cmd


def test_2048_moves_focus_allows_plain_type_and_flags_tab_or_newline() -> None:
    assert moves_focus(parse_line('type "youtube.com"')) is False
    assert moves_focus(parse_line('type "hello world"')) is False
    assert moves_focus(parse_line('type "youtube.com\\t"')) is True
    assert moves_focus(parse_line('type "youtube.com\\n"')) is True
    assert moves_focus(parse_line("click 100 200")) is True
    assert moves_focus(parse_line("press cmd+l")) is True


@pytest.mark.parametrize(
    "script",
    [
        ['press return\ndone "x"\n'],
        ['type "youtube.com"\n', 'press return\ndone "x"\n'],
        ['type "youtube.com"\npress return\ndone "x"\n'],
        ['press cmd+l\n', 'type "youtube.com"\npress return\ndone "x"\n'],
    ],
    ids=["return-alone", "type|return", "type+return", "cmd+l|type+return"],
)
def test_2048_return_after_type_in_address_bar_runs_without_confirmation(monkeypatch, script) -> None:
    lag(monkeypatch)
    ran, asked = run_gate(
        monkeypatch,
        [],
        script,
        focus=BAR,
        on_cmd=_report_focus_after_every_line(BAR),
        step_done=0.0,
        delay_s=0.05,
    )
    assert asked == [] and "press return" in ran, (ran, asked)


def test_2048_return_after_type_in_chat_composer_still_confirms(monkeypatch) -> None:
    lag(monkeypatch)
    ran, asked = run_gate(
        monkeypatch,
        [],
        ['type "hi there"\npress return\ndone "x"\n'],
        focus=COMPOSER,
        on_cmd=_report_focus_after_every_line(COMPOSER),
        step_done=0.0,
        delay_s=0.05,
    )
    assert asked and any("press return" in a for a in asked), (ran, asked)


def test_2048_return_after_type_with_unknown_focus_or_tab_still_confirms(monkeypatch) -> None:
    lag(monkeypatch)
    ran, asked = run_gate(
        monkeypatch,
        [],
        ['type "youtube.com"\npress return\ndone "x"\n'],
        focus=None,
        on_cmd=_report_focus_after_every_line(None),
        step_done=0.0,
        delay_s=0.05,
    )
    assert asked and any("focused element is unknown" in a for a in asked), (ran, asked)

    ran2, asked2 = run_gate(
        monkeypatch,
        [],
        ['type "youtube.com\\t"\npress return\ndone "x"\n'],
        focus=BAR,
        on_cmd=_report_focus_after_every_line(BAR),
        step_done=0.0,
        delay_s=0.05,
    )
    assert asked2 and any("press return" in a for a in asked2), (ran2, asked2)


# ------------------------------------------------------------------ #2033
class _ControlledProvider:
    name = "fake:wave6"
    supports_images = True
    supports_audio_in = False

    def __init__(self, turns: list[list[str]], turn2_stream_done: asyncio.Event) -> None:
        self._turns = list(turns)
        self._idx = 0
        self.turn2_stream_done = turn2_stream_done
        self.timing = StreamTiming()

    async def stream(self, messages: list[Message], images=None, max_tokens: int = 256):
        self.timing = StreamTiming()
        chunks = self._turns[min(self._idx, len(self._turns) - 1)]
        turn_num = self._idx + 1
        self._idx += 1
        for chunk in chunks:
            self.timing.mark_token()
            yield chunk
            await asyncio.sleep(0)
        self.timing.mark_done()
        if turn_num == 2:
            # Signal after the final chunk is yielded and parsed on the next tick.
            asyncio.get_running_loop().call_soon(self.turn2_stream_done.set)


class _HeldStepDoneDecider:
    name = "fake:held-step-done"

    def __init__(self, score: float, gate_event: asyncio.Event) -> None:
        self.score = score
        self.gate_event = gate_event
        self.step_done_calls = 0

    async def decide(
        self, questions: list[Question], *, text: str = "", images=(), state: dict | None = None
    ) -> list[Answer]:
        out: list[Answer] = []
        for q in questions:
            a = Answer(q.name, q.kind, backend=self.name)
            if q.name == "step_done":
                self.step_done_calls += 1
                if self.step_done_calls == 1:
                    await self.gate_event.wait()
                a.probability = self.score
            else:
                a.probability = 0.0
            out.append(a)
        return out


def _run_scroll_then_held(
    turn2_chunks: list[str],
    step_done_score: float,
    *,
    stop_while_held: bool = False,
):
    async def go():
        stream_done = asyncio.Event()
        release_verdict = asyncio.Event()
        decider = _HeldStepDoneDecider(step_done_score, release_verdict)
        brain, _, backend, _ = _live(
            "",
            decider=decider,
            max_turns=3,
            early_done_threshold=0.80,
            verify_done=True,
        )
        brain.provider = _ControlledProvider(
            [["scroll 30 20 0 32\n"], turn2_chunks],
            stream_done,
        )

        async def coordinator():
            await stream_done.wait()
            # Let _turn flush & set _held_stream_done before releasing step_done.
            await asyncio.sleep(0.02)
            if stop_while_held:
                brain.killswitch.trigger("user")
            release_verdict.set()

        coord = asyncio.create_task(coordinator())
        try:
            res = await brain.run("How many entries?")
        finally:
            release_verdict.set()
            await coord
        return res, brain, backend, decider

    return asyncio.run(go())


@pytest.mark.parametrize("score", [0.79, 0.80, 1.00])
def test_2033_post_scroll_early_done_preserves_parsed_answer_and_done(score: float) -> None:
    res, brain, backend, _ = _run_scroll_then_held(
        ['answer "Two entries"\n', 'done "Checked the list"\n'],
        score,
    )
    assert res.status == "done"
    assert res.summary == "Checked the list"
    assert "Two entries" in brain.said
    assert any("answer" in c for c in brain.confirmed)
    assert sum(1 for e in backend.posted if e.kind == "scroll") == 1


@pytest.mark.parametrize("score", [0.79, 0.80, 1.00])
def test_2033_post_scroll_early_done_preserves_parsed_clarification_question(score: float) -> None:
    res, brain, backend, _ = _run_scroll_then_held(
        ['say "Which list?"\n'],
        score,
    )
    assert res.status == "asked"
    assert res.summary == "Which list?"
    assert "Which list?" in brain.said
    assert sum(1 for e in backend.posted if e.kind == "scroll") == 1


def test_2033_post_scroll_early_done_still_blocks_second_action_and_mixed_reply() -> None:
    # Second scroll must still be suppressed at >= 0.80.
    res_scroll, _, backend_scroll, _ = _run_scroll_then_held(
        ['scroll 30 20 0 32\n', 'done "More"\n'],
        0.85,
    )
    assert res_scroll.status == "done"
    assert sum(1 for e in backend_scroll.posted if e.kind == "scroll") == 1

    # Below threshold (0.79), second scroll runs as usual.
    res_low, _, backend_low, _ = _run_scroll_then_held(
        ['scroll 30 20 0 32\n', 'done "More"\n'],
        0.79,
    )
    assert res_low.status == "done"
    assert sum(1 for e in backend_low.posted if e.kind == "scroll") == 2

    # Mixed reply (answer + mutating click) stays suppressed under early_done.
    res_mixed, brain_mixed, backend_mixed, _ = _run_scroll_then_held(
        ['answer "Half"\n', "click 100 100\n", 'done "x"\n'],
        0.90,
    )
    assert res_mixed.status == "done"
    assert "Half" not in brain_mixed.said
    assert sum(1 for e in backend_mixed.posted if e.kind == "mouse_down") == 0


def test_2033_stop_remains_authoritative_while_reply_is_held() -> None:
    res, brain, _, _ = _run_scroll_then_held(
        ['answer "Two entries"\n', 'done "Checked the list"\n'],
        0.90,
        stop_while_held=True,
    )
    assert res.status == "stopped"
    assert "Two entries" not in brain.said


# ------------------------------------------------------------------ #2034 (Python receiver parity)
def test_2034_element_store_tracks_truncation_transitions() -> None:
    store = ElementStore()
    els = [{"n": 1, "role": "button", "name": "OK", "x": 10, "y": 10, "w": 40, "h": 20}]
    store.receive({"table": "t1", "frame_seq": 1, "frame": [800, 600], "elements": els})
    t1 = store.for_frame(800, 600)
    assert t1 is not None and t1.truncated is False

    # Full table with truncated=True updates flag cleanly.
    store.receive({"table": "t2", "frame_seq": 2, "frame": [800, 600], "elements": els, "truncated": True})
    t2 = store.for_frame(800, 600)
    assert t2 is not None and t2.truncated is True

    # Stable unchanged keeps truncated=True.
    store.receive({"table": "t2", "frame_seq": 3, "frame": [800, 600], "unchanged": True})
    t3 = store.for_frame(800, 600)
    assert t3 is not None and t3.truncated is True and t3.frame_seq == 3

    # Full table with truncated omitted clears flag.
    store.receive({"table": "t3", "frame_seq": 4, "frame": [800, 600], "elements": els})
    t4 = store.for_frame(800, 600)
    assert t4 is not None and t4.truncated is False
