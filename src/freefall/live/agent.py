"""The always-on live session: one realtime model hears the user and watches
the screen; its function calls become Freefall line commands.

    mic PCM ──────────────┐
    screen frames (≤fps) ─┼─> LiveBackend (Gemini Live / OpenAI Realtime / Qwen)
                          │         │ tool calls          │ transcripts, audio
                          │         v                     v
                          │   act / find / check / say / task   -> client bubble, speaker
                          │     │      │      │            └─ delegate -> planner loop
                          │     │      │      └─ Decider (Decisions API)
                          │     │      └─ Resolver: AX tree -> grounding model
                          │     └─ Session.live_act -> safety gate -> computer.commands
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from PIL import Image, ImageChops

from .. import draw
from ..audio.utterance import is_stop
from ..commands import POINTER, VERB_ALIASES, Command, Rejected, parse_line, quote
from ..decide.base import Question
from ..routines import RoutineStore, WrittenRoutine, build_routine_prompt
from ..types import Frame, ToolSpec
from .base import PER_MINUTE, LiveBackend, LiveEvent, Usage
from .jev_browser import JevDirectAction
from .resolve import Found, Resolver

LIVE_PROMPT = f"""You are Freefall, a voice and screen assistant on the user's {"Windows PC" if sys.platform == "win32" else "Mac"}. You hear the user live and see their screen as a video (about one frame per second; the newest frame is the current screen).

Act with tools as soon as the request is clear, even mid-sentence; harmless steps need no permission. Keep spoken replies to a few words and never read out coordinates.

Tools:
- act(lines): run Freefall command lines in order, one per item:
    click @"target"    double @"target"    move @"target"    scroll @"target" 0 5
    type "text"        press enter         press {"ctrl" if sys.platform == "win32" else "cmd"}+a       wait 300
  @"target" is a short description of a visible element ("search field", "Search button", "second result"); Freefall locates it. A ref from find (@t1) also works. Never write pixel coordinates.
  To fill a field: click @"the field", then type "text", then press enter if it should submit.
- find(target): check whether an element exists and where; returns a ref like t1.
- check(question): yes/no question about the current screen, answered by a fast verifier. Use it to confirm an outcome instead of guessing.
- say(text): show a short message on screen (for things the user must read).
- draw(lines): draw on the user's screen to show where, never acting, one line per item:
    circle @"target" 30    step 1 @"target" "Type here"    label @"target" "This one"    arrow 40 40 @"target"
    answer "a written answer with details"    clear
  @"target" becomes the target's centre. Drawings fade after a few seconds; Esc clears them.
- task(op, text): op "delegate" hands long or multi-app jobs to the planner (it works while you keep talking; you get a note when it ends), "add" notes a task for later, "status" lists tasks, "stop" stops the delegated job.

If a tool fails, fix it or tell the user in a few words. If the user corrects you, follow the correction. Spelled letters ("J E V") mean that exact word."""

ACT_LINE_LIMIT = 12
OUT_RATE = 24_000  # the agent's voice, PCM16 mono, to the client
# Agent voice counts as still playing this long after its estimated end:
# the client starts playing a little after the audio arrives here.
PLAYBACK_SLACK_S = 1.0
NOT_PLAYING = float("-inf")
BARGED_IN = "stopped: the user started talking over you"
HEARD_STOP = "refused: the user said stop; nothing runs until they ask again"

TOOLS = [
    ToolSpec(
        "act",
        'Run Freefall command lines in order (click @"target", type "text", press KEY, scroll, wait). Use @"description" or a find ref instead of coordinates.',
        {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"One command per item, at most {ACT_LINE_LIMIT} per call.",
                }
            },
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "find",
        "Locate a visible UI element by description. Returns a ref (t1, t2...) for act, or found=false.",
        {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
    ),
    ToolSpec(
        "check",
        "Ask a fast verifier a yes/no question about the current screen, e.g. 'Does the result list show Jev?'.",
        {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    ),
    ToolSpec(
        "say",
        "Show a short message to the user on screen.",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    ),
    ToolSpec(
        "draw",
        'Draw on the user\'s screen to show where (circle, arrow, step badge, label, answer card, clear). Never acts. Use @"description" for a place.',
        {
            "type": "object",
            "properties": {
                "lines": {"type": "array", "items": {"type": "string"}, "description": "One draw line per item."}
            },
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "task",
        "Task list and delegation. op: delegate (background parallel worker or planner), add, status, stop.",
        {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["delegate", "add", "status", "stop"]},
                "text": {"type": "string"},
                "background": {"type": "boolean", "description": "Run concurrently in an isolated CDP tab or Private-mode app without moving the foreground cursor."},
                "isolation": {"type": "string", "enum": ["auto", "cdp_tab", "private_app"]},
                "target_app": {"type": "string", "description": "App name for Private-mode background delegation."},
                "max_steps": {"type": "integer", "description": "Per-task step budget for background delegation."},
                "worker_id": {"type": "string", "description": "Specific background worker id to inspect or stop."},
            },
            "required": ["op"],
        },
    ),
]

_VERB = re.compile(r"^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?([A-Za-z_]+)\b")
_DIRECT_REF_VAL = re.compile(
    r'^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?(fill|select)\s+@(?:"([^"]+)"|\'([^\']+)\'|(t\d+)\b)\s+(.+?)\s*`?$',
    re.I,
)
REF = re.compile(r'(?:(?<=^)|(?<=[\s(,]))@(?:"([^"]+)"|\'([^\']+)\'|(t\d+)\b)')
# Lines whose @"target" / @tN become coordinates: pointer actions, and
# Guide's `point` (it shows a place, never acts), whose target is only the
# word right after it: `point "instruction"` is text and stays verbatim.
REF_VERBS = POINTER | {"point"}
RAW_TOLERANCE_PX = 16


@dataclass
class LiveMetrics:
    started_t: float = 0.0
    frames_sent: int = 0
    frames_skipped: int = 0
    crops_sent: int = 0
    audio_s: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    decisions: int = 0
    decision_tokens: int = 0
    interrupts: int = 0
    prewarms: int = 0
    barge_in_detections: int = 0
    barge_in_cancels: int = 0
    pivot_cancels: int = 0
    cancel_latencies_ms: list[float] = field(default_factory=list)
    socket_continuities: int = 0
    socket_teardowns: int = 0
    confirm_micro_turns: int = 0
    confirm_approved: int = 0
    confirm_denied: int = 0
    confirm_latencies_ms: list[float] = field(default_factory=list)
    acoustic_vad_starts: int = 0
    acoustic_voiced_frames: int = 0
    turn_latencies_ms: list[float] = field(default_factory=list)
    audio_flushes: int = 0
    last_audio_flush_ms: float = 0.0
    echo_suppressed_chunks: int = 0
    voice_fallback_transitions: int = 0
    voice_fallback_utterances_recovered: int = 0
    errors: list[str] = field(default_factory=list)
    speech_events: list[tuple[float, bool]] = field(default_factory=list)


_PIVOT_RE = re.compile(r"\b(wait|actually|no|cancel|choose)\b", re.IGNORECASE)
_YES_NO_SHORT_RE = re.compile(
    r"^\s*(yes|yeah|yep|yup|sure|proceed|confirm|go ahead|do it|ok|okay|no|nope|nah|cancel|don't|do not|stop)\b[\s.!?,]*$",
    re.IGNORECASE,
)


def is_pivot_command(text: str) -> str | None:
    """Detect proactive mid-execution voice pivot keywords (`wait`, `actually`, `no`, `cancel`, `choose`)."""
    m = _PIVOT_RE.search(text or "")
    return m.group(1).lower() if m else None


def _median_ms(samples: list[float]) -> float | None:
    if not samples:
        return None
    s = sorted(samples)
    mid = len(s) // 2
    val = s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0
    return round(val, 2)


def voiced(pcm: bytes, threshold: float = 0.01) -> bool:
    """Cheap energy check on PCM16LE (RMS over full scale)."""
    import array
    import math

    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2][:4800])  # first 100 ms is plenty
    if not a:
        return False
    return math.sqrt(sum(x * x for x in a[::4]) / len(a[::4])) / 32768 > threshold


def diff_box(
    prev: Image.Image | None, cur: Image.Image, threshold: int = 24
) -> tuple[float, tuple[int, int, int, int] | None]:
    """(changed fraction 0..1, bounding box in `cur` pixels) between frames."""
    if prev is None or prev.size != cur.size:
        return 1.0, (0, 0, cur.width, cur.height)
    w = 160
    h = max(1, round(cur.height * w / cur.width))
    a = prev.convert("L").resize((w, h))
    b = cur.convert("L").resize((w, h))
    d = ImageChops.difference(a, b).point(lambda v: 255 if v > threshold else 0)
    box = d.getbbox()
    if box is None:
        return 0.0, None
    sx, sy = cur.width / w, cur.height / h
    full = (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx) + 1, int(box[3] * sy) + 1)
    frac = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
    return frac, full


QUEUED_AFTER_DENY = "skipped: an earlier action was denied, so this one did not run"

# Outcome words that mean the line did not run. They also appear inside text
# the user asked to type, so only the outcome is inspected, never the command.
_ACT_FAIL = ("denied", "error", "skipped", "busy", "refused")


def _escaped(text: str, i: int) -> bool:
    """Whether the quote at text[i] is escaped: an odd run of backslashes
    before it. quote() writes a name ending in a backslash as two backslashes
    and then the closing quote, which is not escaped."""
    n = 0
    while i - n - 1 >= 0 and text[i - n - 1] == "\\":
        n += 1
    return n % 2 == 1


def _trailing_group(text: str) -> str | None:
    """The text inside the last balanced parenthesis group at the end of
    `text`, or None. Parentheses inside double-quoted text (element names,
    typed text; inner quotes are backslash-escaped) do not count."""
    if not text.endswith(")"):
        return None
    depth, quoted = 0, False
    for i in range(len(text) - 1, -1, -1):
        c = text[i]
        if c == '"' and not _escaped(text, i):
            quoted = not quoted
        elif quoted:
            continue
        elif c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                return text[i + 1 : -1]
    return None


def act_denied(status: str) -> bool:
    """True when one `act` or `draw` result says the safety gate or the user
    denied that line: a bare `denied: ...` or the brain's trailing
    `(denied: ...)` group."""
    text = (status or "").strip()
    if text.startswith("denied"):
        return True
    return (_trailing_group(text) or "").startswith("denied")


def act_failed(status: str) -> bool:
    """True when one `act` result says that line did not run.

    A result is either a bare outcome (`busy: ...`, `denied: ...`) or a command
    plus the outcome the brain appends (`type "busy" (ok)`,
    `click 1 2 (denied: risk 1.00 (not confirmed))`).
    """
    text = (status or "").strip()
    if not text or text == "no result":
        return True
    # Only the brain's own trailing group counts: a reason can quote an
    # element name such as button "Send (ok)", which must never read as ok.
    outcome = _trailing_group(text)
    if outcome is None or not outcome.startswith((*_ACT_FAIL, "ok", "pointer ")):
        # No outcome group the brain wrote (bare "busy: ...", or a status
        # that cannot be read): fail closed, so it never lets a batch go on.
        return not text.endswith("(ok)")
    if outcome.startswith("ok"):
        return False
    if outcome.startswith("pointer "):
        kind = outcome.split()[1].rstrip(",") if len(outcome.split()) > 1 else ""
        return kind not in {"done", "pressed"}
    return outcome.startswith(_ACT_FAIL)


class LiveAgent:
    def __init__(
        self,
        session,
        backend: LiveBackend,
        resolver: Resolver,
        decider,
        *,
        crop_below: float = 0.3,
        keepalive_s: float = 60.0,
        idle_gap_s: float = 3.0,
        busy_hold_s: float = 4.0,
        burst_s: float = 2.0,
        speak: bool = False,
        visual_decider=None,
        prewarm_interval_s: float = 0.35,
        routine_store: RoutineStore | None = None,
        background_workers=None,
        jitter_buffer=None,
        local_voice_fallback=None,
    ):
        self.s = session
        self.backend = backend
        self.resolver = resolver
        self.decider = decider
        self.visual_decider = visual_decider
        self.prewarm_interval_s = max(0.0, float(prewarm_interval_s))
        self.routine_store = routine_store
        self.background_workers = background_workers
        from ..audio.jitter import StreamingJitterBuffer

        self.jitter = jitter_buffer if jitter_buffer is not None else StreamingJitterBuffer()
        self.local_voice_fallback = local_voice_fallback
        self._user_vad_active: bool = False
        self._fallback_active: bool = False
        self._audio_flush_seq: int = 0
        self.worker_notices: list[str] = []
        self.crop_below = crop_below
        self.keepalive_s = keepalive_s
        # Frame pacing (LiveKit-style): the backend's max fps while the user
        # speaks or the agent acts, one frame per `idle_gap_s` otherwise.
        self.idle_gap_s = idle_gap_s
        self.busy_hold_s = busy_hold_s
        # For `burst_s` after an act line ran, changed frames go out at the
        # backend's `burst_fps` (public #71): the next step usually depends
        # on what the action just changed on screen.
        self.burst_s = burst_s
        # Spoken replies are opt-in: the model's voice goes to the client only
        # when it asked for it (live.start speak: true); transcripts always do.
        self.speak = speak
        self.last_voice_t = -1e9
        self.last_tool_t = -1e9
        self.trace: list[dict[str, Any]] = []
        self.metrics = LiveMetrics()
        self.refs: dict[str, Found] = {}
        self.tasks: set[asyncio.Task] = set()
        self._tool_tasks: dict[str, asyncio.Task] = {}
        self._cancelled_calls: set[str] = set()
        # Answers to finished calls by id (the newest 64): a call the
        # server delivers again, after a reconnect, gets its answer again
        # and never runs a second time.
        self._answered: dict[str, dict] = {}
        self.repeated_calls = 0
        self.loops: list[asyncio.Task] = []
        self.audio_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=500)
        self.act_lock = asyncio.Lock()
        # Bumped when an act or draw line is denied. A call queued behind the
        # denied one (waiting on act_lock) sees it change and does not run.
        self.denials = 0
        self.last_act_t: float | None = None
        self.agent_text = ""
        self.user_text = ""
        self.closed = False
        # Full-duplex models (gemini-live-duplex-1) send no `interrupted` and
        # cancel no tool calls: the agent does both when the user talks.
        self.duplex = getattr(backend, "full_duplex", False) is True
        self.playing_until = NOT_PLAYING  # session clock: estimated end of the voice sent
        self._barged: set[str] = set()  # call ids cancelled by a barge-in
        # Set by a spoken "stop" until the user speaks again: the agent's
        # voice is dropped and its tool calls (duplex ones come late) refused.
        self.heard_stop = False
        self._last_dom_handle: Any = None
        self._resolved_direct_action: JevDirectAction | None = None
        self._resolved_next_dom: Any = None
        self._resolved_click_target: tuple[str, Found] | None = None
        self._prewarm_task: asyncio.Task | None = None
        self._last_prewarm_t: float = -1e9
        self._in_user_turn: bool = False
        self._pivot_epoch: int = 0
        self._pivot_triggered_turn: bool = False
        self._last_user_end_t: float | None = None
        self._turn_responded: bool = True
        self._pending_confirm: tuple[str, str] | None = None
        self.triggered_routines: list[str] = []

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        await self.backend.connect(LIVE_PROMPT, TOOLS)
        self.metrics.started_t = self.s.clock.now()
        self.loops = [
            asyncio.create_task(self._events()),
            asyncio.create_task(self._frames()),
            asyncio.create_task(self._audio()),
        ]

    async def close(self) -> None:
        self.closed = True
        self._cancel_prewarm()
        self.cancel_tools()
        # A provider disconnect initiates shutdown from the event loop task itself.
        others = [t for t in self.loops if t is not asyncio.current_task()]
        for t in others:
            t.cancel()
        await asyncio.gather(*others, return_exceptions=True)
        await self.backend.close()

    def _cancel_prewarm(self) -> None:
        t, self._prewarm_task = self._prewarm_task, None
        if t is not None and not t.done():
            t.cancel()

    def _schedule_prewarm(self) -> None:
        """Throttle speculative CDP+AX pre-warming while partial `transcript_in` speech arrives."""
        if self.closed or self.heard_stop or self.resolver is None:
            return
        prewarm_fn = getattr(self.resolver, "prewarm", None)
        if prewarm_fn is None:
            return
        now = time.monotonic()
        if (now - self._last_prewarm_t) < self.prewarm_interval_s:
            return
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return
        self._last_prewarm_t = now

        async def _run() -> None:
            try:
                if await prewarm_fn(min_interval_s=self.prewarm_interval_s):
                    self.metrics.prewarms += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

        task = asyncio.create_task(_run())
        self._prewarm_task = task
        task.add_done_callback(lambda t: setattr(self, "_prewarm_task", None) if self._prewarm_task is t else None)

    def cancel_tools(self) -> list[asyncio.Task]:
        """Cancel the running tool calls and return them, so a caller can wait
        until they have let go of the session. The calling task is left
        alone: `task stop` is itself a tool and has to finish Session.stop
        and send its reply."""
        caller = asyncio.current_task()
        cancelled = [t for t in list(self.tasks) if t is not caller and not t.done()]
        for t in cancelled:
            t.cancel()
        return cancelled

    def feed_audio(self, pcm: bytes) -> None:
        """Client mic PCM16 24 kHz. Retains pre-roll utterance bytes and never blocks receive."""
        if pcm:
            self.jitter.push_user_pcm(pcm)
        try:
            self.audio_q.put_nowait(pcm)
        except asyncio.QueueFull:
            pass

    # ------------------------------------------------------------------- pumps
    async def _audio(self) -> None:
        while True:
            pcm = await self.audio_q.get()
            if pcm is None:
                return
            self.metrics.audio_s += len(pcm) / 2 / 24000
            if voiced(pcm):
                self.last_voice_t = self.s.clock.now()
                self.metrics.acoustic_voiced_frames += 1
            await self.backend.send_audio(pcm, 24000)

    def frame_gap(self) -> float:
        """Seconds between frames right now (see __init__)."""
        now = self.s.clock.now()
        fast = 1.0 / max(0.05, self.backend.max_fps)
        if self.last_act_t is not None and now - self.last_act_t < self.burst_s:
            burst = getattr(self.backend, "burst_fps", self.backend.max_fps)
            return min(fast, 1.0 / max(0.05, burst))
        busy = now - self.last_voice_t < 1.0 or now - self.last_tool_t < self.busy_hold_s or bool(self.tasks)
        return fast if busy else max(fast, self.idle_gap_s)

    def frame_held(self, f: Frame) -> bool:
        """True while the client holds frames, or for a frame from before the
        hold cleared (Session.frame_hold): such a frame is never sent, at any
        rate. Without a session hold check, nothing counts as held."""
        hold = getattr(self.s, "frame_hold", None)
        return hold is not None and hold(f) is not None

    async def _frames(self) -> None:
        """Change-gated frames at <= the backend's fps (paced by activity);
        crops of small changes for backends that bill each image separately."""
        ring = self.s.ring
        last_seq, last_sent, prev = 0, -1e9, None
        while True:
            f = await ring.wait_for(lambda f, after=last_seq: f.seq > after, timeout=5)
            if f is None:
                f = ring.newest()
                idle = getattr(self.backend, "idle_s", 0.0)
                # While the client holds frames the newest one may be stale:
                # never resend it as if it were the screen now.
                held = getattr(self.s, "frames_held", None) is not None or (f is not None and self.frame_held(f))
                if f is not None and prev is not None and idle > self.keepalive_s and not held:
                    await self.backend.send_frame(f)  # keeps the 120 s idle timer away
                continue
            # Wait out the gap, but wake early when the user starts talking.
            while (wait := self.frame_gap() - (time.monotonic() - last_sent)) > 0:
                await asyncio.sleep(min(wait, 0.1))
            f = ring.newest()
            last_seq = f.seq
            if self.frame_held(f):
                self.metrics.frames_skipped += 1
                continue
            try:
                with Image.open(BytesIO(f.jpeg)) as im:
                    img = im.convert("RGB")
            except Exception:
                continue
            frac, box = diff_box(prev, img)
            if box is None:
                self.metrics.frames_skipped += 1
                continue
            send, note = f, ""
            if self.backend.prefers_crops and prev is not None and frac < self.crop_below:
                send, note = self._crop(f, img, box)
                self.metrics.crops_sent += 1
            if await self.backend.send_frame(send, note):
                self.metrics.frames_sent += 1
                last_sent = time.monotonic()
                prev = img

    def _crop(self, f: Frame, img: Image.Image, box) -> tuple[Frame, str]:
        x0, y0, x1, y1 = box
        pad = 24
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(img.width, x1 + pad), min(img.height, y1 + pad)
        buf = BytesIO()
        img.crop((x0, y0, x1, y1)).save(buf, "JPEG", quality=75)
        note = f"Screen update: only the region x={x0} y={y0} w={x1 - x0} h={y1 - y0} of the {img.width}x{img.height} screen changed; this image is that region."
        return Frame(
            buf.getvalue(), x1 - x0, y1 - y0, f.t, seq=f.seq, meta=dict(f.meta, crop=[x0, y0, x1 - x0, y1 - y0])
        ), note

    async def _events(self) -> None:
        async for ev in self.backend.events():
            try:
                await self._on_event(ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.metrics.errors.append(f"{type(exc).__name__}: {exc}"[:200])
            if ev.kind == "closed":
                if not self.closed and self.local_voice_fallback is not None:
                    await self.trigger_local_voice_fallback(reason="cloud_socket_closed")
                    return
                if self.s.live is self:
                    await self.s.live_stop(disconnected=True)
                return

    async def emit_audio_flush(self, *, reason: str = "barge_in") -> dict[str, Any]:
        """Flush queued 24kHz playback output in <20ms and emit deterministic `audio_flush` event."""
        info = self.jitter.flush(reason=reason)
        self._audio_flush_seq += 1
        self.playing_until = NOT_PLAYING
        self.agent_text = ""
        self.metrics.audio_flushes += 1
        self.metrics.last_audio_flush_ms = float(info["flush_ms"])
        await self.s.emit(
            "audio_flush",
            seq=self._audio_flush_seq,
            generation=info["generation"],
            reason=reason,
            flush_ms=info["flush_ms"],
            dropped_ms=info["dropped_ms"],
            preroll_retained_bytes=info["preroll_retained_bytes"],
        )
        return info

    async def trigger_local_voice_fallback(self, *, reason: str = "cloud_voice_dropped") -> dict[str, Any]:
        """Auto-fallback from cloud voice (`gemini-live-duplex-1`) to local Whisper (:18092) + Kokoro (:18093)."""
        from ..audio.jitter import LocalVoiceFallback

        t0 = time.perf_counter()
        fb = self.local_voice_fallback or LocalVoiceFallback()
        self.local_voice_fallback = fb
        buffered_pcm = self.jitter.snapshot_preroll(clear=True)
        self._fallback_active = True
        fb.active = True
        fb.transitions += 1
        self.metrics.voice_fallback_transitions += 1

        recovered_text = ""
        if buffered_pcm:
            try:
                recovered_text = await fb.transcribe(buffered_pcm)
            except Exception as exc:
                self.metrics.errors.append(f"fallback_asr: {type(exc).__name__}: {exc}"[:200])

        transition_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fb.last_transition_ms = transition_ms
        await self.s.emit(
            "live.voice.fallback",
            from_backend=self.backend.name,
            asr="whisper:18092",
            tts="kokoro:18093",
            reason=reason,
            buffered_bytes=len(buffered_pcm),
            recovered_text=recovered_text,
            transition_ms=transition_ms,
        )
        if recovered_text:
            fb.utterances_recovered += 1
            self.metrics.voice_fallback_utterances_recovered += 1
            await self._on_event(LiveEvent("transcript_in", text=recovered_text, final=True))
        return {
            "ok": True,
            "active": True,
            "reason": reason,
            "buffered_bytes": len(buffered_pcm),
            "recovered_text": recovered_text,
            "transition_ms": transition_ms,
        }

    async def speak_local_fallback(self, text: str) -> bytes:
        """Synthesize reply via local Kokoro (:18093), honoring echo/ducking guard and jitter buffer."""
        if not text.strip() or self.local_voice_fallback is None:
            return b""
        pcm = await self.local_voice_fallback.synthesize(text)
        if not pcm:
            return b""
        if self._user_vad_active:
            self.metrics.echo_suppressed_chunks += 1
            return b""
        self.jitter.push(pcm)
        for chunk in self.jitter.drain_ready(force=True):
            await self.s.emit_media(3, chunk)
        return pcm

    def _record_turn_latency(self) -> None:
        last_end = getattr(self, "_last_user_end_t", None)
        if not getattr(self, "_turn_responded", True) and last_end is not None:
            dt_ms = max(0.0, (self.s.clock.now() - last_end) * 1000.0)
            self.metrics.turn_latencies_ms.append(round(dt_ms, 2))
            self._turn_responded = True

    def active_confirmation(self) -> tuple[str, str] | None:
        """Return `(confirm_id, summary)` if a confirmation micro-turn is awaiting Yes/No."""
        session_confirm = getattr(self.s, "active_confirm", None)
        if isinstance(session_confirm, tuple) and len(session_confirm) == 2 and session_confirm[0]:
            return (str(session_confirm[0]), str(session_confirm[1]))
        if self._pending_confirm is not None:
            return self._pending_confirm
        return None

    async def handle_spoken_confirmation(
        self,
        utterance: str,
        *,
        confirm_id: str | None = None,
        summary: str = "",
    ) -> bool | None:
        """Resolve an active `Are you sure? -> Yes/No` micro-turn via `gemini-decision-2` / `jev` predicate."""
        active = self.active_confirmation()
        cid = confirm_id or (active[0] if active else None)
        desc = summary or (active[1] if active else "")
        if not cid:
            return None
        from ..decide.base import Question

        t0 = time.perf_counter()
        self.metrics.confirm_micro_turns += 1
        q = Question(
            name="confirm_approved",
            kind="predicate",
            instructions=(
                f"The user was asked 'Are you sure?' to confirm: {desc or 'the requested action'}. "
                f"The user spoke: {utterance!r}. "
                "Did the user explicitly approve (Yes) to proceed?"
            ),
        )
        # Prefer `google-jev` / `gemini-decision-2` (`visual_decider`), else primary `decider` (`jev` / etc.).
        backends = [b for b in (self.visual_decider, self.decider) if b is not None]
        prob: float | None = None
        for backend in backends:
            try:
                async with asyncio.timeout(3.0):
                    ans = await backend.decide(
                        [q],
                        text=utterance,
                        state={"confirm_micro_turn": True, "summary": desc},
                    )
                if ans and ans[0].probability is not None:
                    prob = float(ans[0].probability)
                    self.metrics.decisions += 1
                    break
            except Exception:
                continue

        approved: bool | None = None
        if prob is not None:
            if prob >= 0.70:
                approved = True
            elif prob <= 0.30:
                approved = False
        if approved is None:
            return None

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.metrics.confirm_latencies_ms.append(elapsed_ms)
        if approved:
            self.metrics.confirm_approved += 1
        else:
            self.metrics.confirm_denied += 1
        if self._pending_confirm is not None and self._pending_confirm[0] == cid:
            self._pending_confirm = None
        if getattr(self.s, "active_confirm", None) and self.s.active_confirm[0] == cid:
            self.s.active_confirm = None
        if hasattr(self.s, "resolve"):
            self.s.resolve(cid, approved)
        self.trace.append(
            {
                "t": round(self.s.clock.now(), 3),
                "confirm_micro_turn": True,
                "confirm_id": cid,
                "approved": approved,
                "ms": elapsed_ms,
            }
        )
        await self.s.emit(
            "live.confirm.resolved",
            confirm_id=cid,
            approved=approved,
            via="voice_predicate",
            ms=elapsed_ms,
        )
        return approved

    async def cancel_pending_tools(
        self,
        *,
        reason: str = "user_pivot",
        timeout_s: float = 0.045,
    ) -> dict[str, Any]:
        """Non-teardown <50ms abort of queued/in-flight tool lines on user barge-in or pivot."""
        t0 = time.perf_counter()
        s = self.s
        self._pivot_epoch += 1
        self.metrics.barge_in_detections += 1

        caller = asyncio.current_task()
        cancelled_ids: list[str] = []
        tasks_to_await: list[asyncio.Task] = []

        for cid, task in list(self._tool_tasks.items()):
            if task is not caller and not task.done():
                self._barged.add(cid)
                cancelled_ids.append(cid)
                self.metrics.barge_in_cancels += 1
                task.cancel()
                tasks_to_await.append(task)

        for task in list(self.tasks):
            if task is not caller and not task.done() and task not in tasks_to_await:
                task.cancel()
                tasks_to_await.append(task)

        if reason.startswith("pivot:") or reason == "user_pivot":
            self.metrics.pivot_cancels += 1

        if tasks_to_await:
            try:
                async with asyncio.timeout(max(0.005, min(timeout_s, 0.045))):
                    await asyncio.gather(*tasks_to_await, return_exceptions=True)
            except TimeoutError:
                pass

        # Notify backend WITHOUT tearing down or closing the live voice WebSocket.
        backend_cancelled: list[str] = []
        cancel_fn = getattr(self.backend, "cancel_pending_tools", None)
        if callable(cancel_fn):
            try:
                async with asyncio.timeout(0.025):
                    backend_cancelled = list(await cancel_fn(cancelled_ids or None, reason=reason))
            except Exception:
                backend_cancelled = []

        # Verify socket continuity (never closed on barge-in/pivot).
        ws_closed = bool(getattr(self.backend, "_closed", False))
        if ws_closed:
            self.metrics.socket_teardowns += 1
        else:
            self.metrics.socket_continuities += 1

        # Drop any active agent voice output immediately and emit deterministic `audio_flush`.
        if s.clock.now() < self.playing_until + PLAYBACK_SLACK_S or self.agent_text or self.jitter.buffered_ms > 0:
            await self.emit_audio_flush(reason=reason)
            self.metrics.interrupts += 1
            await s.emit("live.activity", who="agent", active=False, interrupted=True)

        cancel_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.metrics.cancel_latencies_ms.append(cancel_ms)
        self.trace.append(
            {
                "t": round(s.clock.now(), 3),
                "barge_in": True,
                "reason": reason,
                "cancelled": cancelled_ids or backend_cancelled,
                "cancel_ms": cancel_ms,
                "socket_preserved": not ws_closed,
            }
        )
        return {
            "ok": True,
            "reason": reason,
            "cancelled_ids": cancelled_ids,
            "backend_cancelled": backend_cancelled,
            "cancel_ms": cancel_ms,
            "socket_preserved": not ws_closed,
        }

    async def _on_event(self, ev: LiveEvent) -> None:
        s = self.s
        if ev.kind == "tool_call":
            self._record_turn_latency()
            if ev.call_id and (ev.call_id in self._tool_tasks or ev.call_id in self._answered):
                # The same call again (a reconnect that resends it): never a
                # second click. A running call answers when it finishes.
                self.repeated_calls += 1
                self.trace.append({"t": round(s.clock.now(), 3), "repeated_call": ev.name})
                if ev.call_id in self._answered:
                    await self._reply(ev, self._answered[ev.call_id])
                return
            if ev.call_id and (ev.call_id in self._cancelled_calls or ev.call_id in self._barged):
                self._cancelled_calls.discard(ev.call_id)
                barged = ev.call_id in self._barged
                self._barged.discard(ev.call_id)
                await self._reply(ev, {"ok": False, "error": BARGED_IN if barged else "cancelled"})
                return
            if self.heard_stop:
                self.trace.append({"t": round(s.clock.now(), 3), "refused_after_stop": ev.name})
                await self._reply(ev, {"ok": False, "error": HEARD_STOP})
                return
            t = asyncio.create_task(self._tool(ev))
            self.tasks.add(t)
            if ev.call_id:
                self._tool_tasks[ev.call_id] = t

            def _done(task: asyncio.Task, cid: str = ev.call_id) -> None:
                self.tasks.discard(task)
                if cid:
                    self._cancelled_calls.discard(cid)
                    self._barged.discard(cid)
                    # Cancelled before it answered: still never run again.
                    self._answered.setdefault(cid, {"ok": False, "error": "cancelled"})
                    if self._tool_tasks.get(cid) is task:
                        self._tool_tasks.pop(cid, None)

            t.add_done_callback(_done)
        elif ev.kind == "tool_cancel":
            for cid in ev.args.get("ids") or ():
                cid_str = str(cid)
                task = self._tool_tasks.get(cid_str)
                if task is not None and not task.done():
                    self._cancelled_calls.add(cid_str)
                    task.cancel()
        elif ev.kind == "transcript_in":
            confirm_active = self.active_confirmation()
            if self.duplex and not self._in_user_turn and ev.text.strip():
                # Post-resumption transcript delta without a prior start event still counts as barge-in.
                self._in_user_turn = True
                self.user_text = ""
                self._pivot_triggered_turn = False
                self.heard_stop = False
                if confirm_active is None:
                    await self._barge_in()
            self.user_text = (self.user_text + ev.text) if not ev.final else ev.text
            self.trace.append({"t": round(s.clock.now(), 3), "user": self.user_text[-200:]})
            await s.emit("live.transcript", role="user", text=self.user_text[-400:], final=ev.final)

            # 1. Active spoken confirmation micro-turn ('Are you sure? -> Yes/No'): resolve via predicate
            # without blocking on mouse clicks or tearing down the waiting tool prematurely.
            if confirm_active is not None:
                cid, summary = confirm_active
                should_check = ev.final or bool(_YES_NO_SHORT_RE.match(self.user_text))
                if should_check and self.user_text.strip():
                    resolved_confirm = await self.handle_spoken_confirmation(
                        self.user_text, confirm_id=cid, summary=summary
                    )
                    if resolved_confirm is not None:
                        self.user_text = ""
                        if ev.final:
                            self._in_user_turn = False
                        return

            # 2. Proactive course-correction pivot ('wait', 'actually', 'no', 'cancel', 'choose')
            # cancels queued/in-flight tool lines within <50ms without tearing down the live voice socket.
            pivot_kw = is_pivot_command(self.user_text) if confirm_active is None else None
            if pivot_kw and not self._pivot_triggered_turn:
                has_inflight = any(not t.done() for t in self._tool_tasks.values()) or bool(
                    getattr(self.backend, "_pending_tool_calls", None)
                )
                if has_inflight or self.playing_until > NOT_PLAYING or self.agent_text:
                    self._pivot_triggered_turn = True
                    await self.cancel_pending_tools(reason=f"pivot:{pivot_kw}")

            if not ev.final and ev.text.strip() and not self.heard_stop:
                self._schedule_prewarm()
            if ev.final:
                self._in_user_turn = False
                self._pivot_triggered_turn = False
                self._last_user_end_t = s.clock.now()
                self._turn_responded = False
                if self.duplex and is_stop(ev.text):
                    await self._spoken_stop()
                elif not self.heard_stop and not is_stop(ev.text):
                    await self._maybe_trigger_written_routine(ev.text)
        elif ev.kind == "transcript_out":
            if self.heard_stop:
                return
            self._record_turn_latency()
            self.agent_text += ev.text
            await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=False)
        elif ev.kind == "audio_out":
            if self.speak and not self.heard_stop:
                # Full-duplex echo/ducking guard: suppress local TTS playback while user VAD is active.
                if self.duplex and self._user_vad_active:
                    self.metrics.echo_suppressed_chunks += 1
                    return
                self._record_turn_latency()
                self.jitter.push(ev.audio)
                now = s.clock.now()
                self.playing_until = max(now, self.playing_until) + len(ev.audio) / 2 / OUT_RATE
                chunks = self.jitter.drain_ready(force=True)
                for chunk in chunks:
                    await s.emit_media(3, chunk)
        elif ev.kind == "activity":
            self.metrics.speech_events.append((s.clock.now(), ev.active))
            self.trace.append({"t": round(s.clock.now(), 3), "vad": "start" if ev.active else "end"})
            self._in_user_turn = bool(ev.active)
            self._user_vad_active = bool(ev.active)
            if ev.active:
                self.metrics.acoustic_vad_starts += 1
                self.user_text = ""
                self._pivot_triggered_turn = False
                if self.duplex:
                    self.heard_stop = False
                    if self.active_confirmation() is None:
                        await self._barge_in()
            else:
                self._last_user_end_t = s.clock.now()
                self._turn_responded = False
            await s.emit("live.activity", who="user", active=ev.active)
        elif ev.kind == "interrupted":
            # Discard the partial reply before either turn_complete or the next reply arrives.
            if self.playing_until > NOT_PLAYING or self.jitter.buffered_ms > 0 or self.jitter.stats.get("bytes_in", 0) > 0:
                await self.emit_audio_flush(reason="interrupted")
            else:
                self.playing_until = NOT_PLAYING
                self.agent_text = ""
            self.metrics.interrupts += 1
            await s.emit("live.activity", who="agent", active=False, interrupted=True)
        elif ev.kind == "turn_complete":
            if self.agent_text.strip():
                self.trace.append({"t": round(s.clock.now(), 3), "agent": self.agent_text[-200:]})
                await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=True)
            self.agent_text = ""
        elif ev.kind == "usage" and ev.usage:
            self.metrics.usage.add(ev.usage)
        elif ev.kind == "error":
            self.metrics.errors.append(ev.text[:200])

    async def trigger_routine(
        self, routine: WrittenRoutine | str, values: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Run a saved written routine through the session planner/Guide loop."""
        store = self.routine_store
        if isinstance(routine, str):
            if store is None:
                return {"ok": False, "error": "no routine store configured"}
            found = store.get(routine)
            if found is None:
                return {"ok": False, "error": f"unknown routine {routine!r}"}
            routine = found
        prompt = build_routine_prompt(routine, values)
        mode = "guide" if routine.mode == "review" else None
        try:
            t = await self.s.start(prompt, mode=mode, user=True)
        except TypeError:
            t = await self.s.start(prompt, user=True)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        self.triggered_routines.append(routine.name)
        self.trace.append({"t": round(self.s.clock.now(), 3), "routine_triggered": routine.name, "mode": routine.mode})
        await self.s.emit("say", text=f"Running routine: {routine.name}")
        return {"ok": True, "routine": routine.name, "mode": routine.mode, "task": t}

    async def _maybe_trigger_written_routine(self, transcript: str) -> bool:
        """Trigger a saved written routine when final Live speech matches its exact name."""
        if self.routine_store is None:
            return False
        hit = self.routine_store.match_voice(transcript)
        if hit is None:
            return False
        routine, values = hit
        try:
            res = await self.trigger_routine(routine, values)
        except Exception as exc:
            self.metrics.errors.append(f"routine:{exc}"[:200])
            return False
        return bool(res.get("ok"))

    async def _barge_in(self) -> None:
        """The user started talking on a full-duplex backend, which sends no
        `interrupted` and cancels nothing itself: abort queued/in-flight tools
        without tearing down the socket and drop playback."""
        await self.cancel_pending_tools(reason="barge_in")

    async def _spoken_stop(self) -> None:
        """The user's whole utterance was a stop word ("stop", "arrête"...):
        stop like Esc twice (tools, a delegated job), drop the agent's queued
        voice, and refuse its tool calls until the user speaks again."""
        s = self.s
        self.heard_stop = True
        self._cancel_prewarm()
        self.playing_until = NOT_PLAYING
        self.agent_text = ""
        self.trace.append({"t": round(s.clock.now(), 3), "spoken_stop": True})
        await s.emit("live.activity", who="agent", active=False, interrupted=True)
        await s.stop()

    # ------------------------------------------------------------------- tools
    async def _tool(self, ev: LiveEvent) -> None:
        t0 = self.s.clock.now()
        self.last_tool_t = t0
        handler = {
            "act": self.tool_act,
            "find": self.tool_find,
            "check": self.tool_check,
            "say": self.tool_say,
            "task": self.tool_task,
            "draw": self.tool_draw,
        }.get(ev.name)
        try:
            result = await handler(**ev.args) if handler else {"ok": False, "error": f"unknown tool {ev.name}"}
        except asyncio.CancelledError:
            if ev.call_id in self._cancelled_calls:
                self._cancelled_calls.discard(ev.call_id)
                raise
            barged = ev.call_id in self._barged
            self._barged.discard(ev.call_id)
            result = {"ok": False, "error": BARGED_IN if barged else "stopped by the user"}
            await self._reply(ev, result)
            raise
        except TypeError as exc:
            result = {"ok": False, "error": f"bad arguments: {exc}"[:200]}
        except Exception as exc:
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
        done = self.s.clock.now()
        self.last_tool_t = done
        self.metrics.tool_calls.append(
            {"t": t0, "done_t": done, "name": ev.name, "args": ev.args, "ok": bool(result.get("ok", True))}
        )
        self.trace.append(
            {"t": round(t0, 3), "ms": round((done - t0) * 1000), "tool": ev.name, "args": ev.args, "result": result}
        )
        # brain.log (stderr): an action tool's result, or any tool's refusal —
        # Live otherwise writes nothing there (public #1359).
        from ..server.session import log

        err = result.get("error")
        if err is not None:
            log(f"live tool {ev.name}: refused ({str(err)[:160]})")
        elif ev.name in ("act", "draw", "task"):
            d = result.get("done")
            summary = "; ".join(str(s) for s in d)[:160] if isinstance(d, list) else "ok"
            log(f"live tool {ev.name}: {summary}")
        await self._reply(ev, result)

    async def _reply(self, ev: LiveEvent, result: dict) -> None:
        if ev.call_id:
            self._answered[ev.call_id] = result
            while len(self._answered) > 64:
                self._answered.pop(next(iter(self._answered)))
        try:
            await self.backend.send_tool_result(ev.call_id, ev.name, result)
        except Exception as exc:
            self.metrics.errors.append(f"tool reply: {exc}"[:200])

    def _ref(self, found: Found) -> str:
        key = f"t{len(self.refs) + 1}"
        self.refs[key] = found
        return key

    async def tool_find(self, target: str = "") -> dict:
        f = await self.resolver.find(target, wait_s=0.6)
        if f is None:
            return {"ok": True, "found": False, "target": target}
        await self.s.emit(
            "ink.draw",
            shape="circle",
            params={"x": f.x - 14, "y": f.y - 14, "w": 28, "h": 28},
            color="#4285ff",
            ttl_ms=900,
        )
        return {"ok": True, "found": True, "ref": self._ref(f), "label": f.label, "via": f.via}

    @staticmethod
    def _unquote_arg(raw: str) -> str:
        s = raw.strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
            inner = s[1:-1]
            return inner.replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\")
        return s

    async def _resolve_line_with_action(
        self, line: str, *, last_dom_handle: Any = None
    ) -> tuple[str | None, str | None, JevDirectAction | None, Any]:
        """Resolve @"target" / @tN and attach a typed JevDirectAction when a browser node matches.

        Returns `(resolved_line, error, direct_action, next_dom_handle)`.
        """
        frame = self.s.ring.newest()
        w = frame.width if frame else None
        h = frame.height if frame else None

        m_dir = _DIRECT_REF_VAL.match(line)
        if m_dir:
            verb = m_dir.group(1).lower()
            desc = m_dir.group(2) or m_dir.group(3)
            if desc:
                f = await self.resolver.find(desc)
                if f is None:
                    return None, f"could not find {desc!r} on screen", None, None
                self._ref(f)
            else:
                f = self.refs.get(m_dir.group(4))
                if f is None:
                    return None, f"unknown ref {m_dir.group(4)}", None, None
            arg_val = self._unquote_arg(m_dir.group(5))
            if verb == "fill":
                resolved = f"type {quote(arg_val)}"
                p = parse_line(resolved, width=w, height=h)
                if isinstance(p, Rejected):
                    return None, f"bad line {line!r}: {p.reason}", None, None
                if p is None:
                    return None, f"not a command: {line!r}", None, None
                action = JevDirectAction(
                    action="fill",
                    handle=getattr(f, "handle", None),
                    text=arg_val,
                    x=f.x,
                    y=f.y,
                    fallback_click_xy=(f.x, f.y),
                )
                return resolved, None, action, getattr(f, "handle", None)
            # select @"target" "value" -> safety-gated through click X Y with target + option metadata
            resolved = f"click {f.x} {f.y}"
            p = parse_line(resolved, width=w, height=h)
            if isinstance(p, Rejected):
                return None, f"bad line {line!r}: {p.reason}", None, None
            action = JevDirectAction(
                action="select",
                handle=getattr(f, "handle", None),
                value=arg_val,
                x=f.x,
                y=f.y,
                fallback_click_xy=(f.x, f.y),
            )
            return resolved, None, action, getattr(f, "handle", None)

        m_verb = _VERB.match(line)
        verb = VERB_ALIASES.get(m_verb.group(1).lower(), m_verb.group(1).lower()) if m_verb else ""
        resolved = line
        matched_found: Found | None = None
        matched_desc: str | None = None
        if verb in REF_VERBS and REF.search(resolved):
            parts: list[str] = []
            pos = 0
            target_at = len(line) - len(line[m_verb.end() :].lstrip())
            for m in REF.finditer(resolved):
                if verb == "point" and m.start() != target_at:
                    continue
                parts.append(resolved[pos : m.start()])
                desc = m.group(1) or m.group(2)
                if desc:
                    f = await self.resolver.find(desc)
                    if f is None:
                        return None, f"could not find {desc!r} on screen", None, None
                    self._ref(f)
                    matched_desc = desc
                else:
                    f = self.refs.get(m.group(3))
                    if f is None:
                        return None, f"unknown ref {m.group(3)}", None, None
                matched_found = f
                parts.append(f"{f.x} {f.y}")
                pos = m.end()
            parts.append(resolved[pos:])
            resolved = "".join(parts)
        p = parse_line(resolved, width=w, height=h)
        if isinstance(p, Rejected):
            return None, f"bad line {line!r}: {p.reason}", None, None
        if p is None:
            return None, f"not a command: {line!r}", None, None
        if p.verb in ("click", "double") and matched_desc and matched_found is not None:
            self._resolved_click_target = (matched_desc, matched_found)
        if p.verb in POINTER:
            pts = (
                [(p.args["x1"], p.args["y1"]), (p.args["x2"], p.args["y2"])]
                if p.verb == "drag"
                else [(p.args["x"], p.args["y"])]
            )
            for x, y in pts:
                near = any(
                    abs(f.x - x) <= RAW_TOLERANCE_PX and abs(f.y - y) <= RAW_TOLERANCE_PX for f in self.refs.values()
                )
                if not near:
                    return None, f'{line!r}: use @"description" or a find ref, not raw coordinates', None, None

        direct: JevDirectAction | None = None
        next_handle = last_dom_handle
        found_handle = getattr(matched_found, "handle", None) if matched_found is not None else None
        has_browser = getattr(getattr(self, "resolver", None), "browser", None) is not None
        if p.verb == "click" and found_handle is not None:
            direct = JevDirectAction(action="click", handle=found_handle, x=p.args["x"], y=p.args["y"])
            next_handle = found_handle if (found_handle.editable or found_handle.kind == "select") else None
        elif p.verb == "click":
            next_handle = None
        elif p.verb == "type" and last_dom_handle is not None and has_browser:
            if getattr(last_dom_handle, "kind", "") == "select":
                direct = JevDirectAction(action="select", handle=last_dom_handle, value=p.args["text"])
            elif getattr(last_dom_handle, "editable", False):
                direct = JevDirectAction(action="fill", handle=last_dom_handle, text=p.args["text"])
        elif p.verb == "scroll" and (found_handle is not None or has_browser):
            direct = JevDirectAction(
                action="scroll",
                handle=found_handle,
                dx=p.args["dx"],
                dy=p.args["dy"],
                x=p.args["x"],
                y=p.args["y"],
            )
        return resolved, None, direct, next_handle

    async def _resolve_line(self, line: str) -> tuple[str | None, str | None]:
        """Replace @"target" / @tN with coordinates. Returns (line, error)."""
        resolved, err, direct, next_dom = await self._resolve_line_with_action(
            line, last_dom_handle=getattr(self, "_last_dom_handle", None)
        )
        self._resolved_direct_action = direct
        self._resolved_next_dom = next_dom
        return resolved, err

    async def act(self, lines: list[str] | str = ()) -> dict:
        """Alias for `tool_act` so callers can invoke `LiveAgent.act(lines)` directly."""
        return await self.tool_act(lines)

    async def tool_act(self, lines: list[str] | str = ()) -> dict:
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        # Refuse an oversized batch before taking the turn or sending a line.
        # Running only its first lines and reporting success would make the
        # model retry the whole batch and repeat the part that already ran.
        if len(lines) > ACT_LINE_LIMIT:
            return {"ok": False, "done": [], "error": f"act accepts at most {ACT_LINE_LIMIT} lines. No lines ran."}
        batch = tuple(lines)  # the checked batch, unchanged across awaits
        done: list[str] = []
        denials = self.denials
        async with self.act_lock:
            if self.denials != denials:
                return {"ok": False, "done": done, "error": QUEUED_AFTER_DENY}
            # One turn for the whole batch: a typed request, an instant
            # command or a delegated task cannot start between two lines
            # (while the next target is looked up) and act in the middle.
            with self.s.live_turn() as held:
                if not held:
                    return {
                        "ok": False,
                        "done": done,
                        "error": "busy: another action is running (task stop to cancel it)",
                    }
                pivot_epoch = getattr(self, "_pivot_epoch", 0)
                for line in batch:
                    if getattr(self, "_pivot_epoch", 0) != pivot_epoch:
                        return {"ok": False, "done": done, "error": BARGED_IN}
                    self._resolved_direct_action = None
                    self._resolved_next_dom = getattr(self, "_last_dom_handle", None)
                    self._resolved_click_target = None
                    resolved, err = await self._resolve_line(line.strip())
                    if err:
                        return {"ok": False, "done": done, "error": err}
                    direct = self._resolved_direct_action
                    next_dom = self._resolved_next_dom
                    click_target = self._resolved_click_target
                    self._resolved_direct_action = None
                    self._resolved_click_target = None
                    had_attr = hasattr(self.s, "_pending_jev_action")
                    prev_pending = getattr(self.s, "_pending_jev_action", None)
                    if direct is not None:
                        try:
                            setattr(self.s, "_pending_jev_action", direct)
                        except Exception:
                            pass
                    try:
                        out = await self.s.live_act([resolved])
                    finally:
                        if direct is not None:
                            try:
                                if had_attr:
                                    setattr(self.s, "_pending_jev_action", prev_pending)
                                else:
                                    delattr(self.s, "_pending_jev_action")
                            except Exception:
                                pass
                    status = out[-1] if out else "no result"
                    done.append(status)
                    self.last_act_t = self.s.clock.now()
                    if act_failed(status):
                        self._last_dom_handle = None
                        if act_denied(status):
                            self.denials += 1
                        return {"ok": False, "done": done, "error": status}
                    if click_target is not None:
                        phrase, found_hit = click_target
                        record_fn = getattr(getattr(self, "resolver", None), "record_verified_anchor", None)
                        if callable(record_fn):
                            record_fn(phrase, found_hit)
                    self._last_dom_handle = next_dom
        return {"ok": True, "done": done}

    async def tool_draw(self, lines: list[str] | str = ()) -> dict:
        """Draw lines only (draw.py), through the same path as act: the brain's
        draw limits, the client's checks. @"target" becomes its centre."""
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        frame = self.s.ring.newest()
        ready: list[str] = []
        for line in lines[:12]:
            line = line.strip()
            while m := REF.search(line):
                desc = m.group(1) or m.group(2)
                f = await self.resolver.find(desc) if desc else self.refs.get(m.group(3))
                if f is None:
                    return {"ok": False, "error": f"could not find {desc or m.group(3)!r} on screen"}
                if desc:
                    self._ref(f)
                line = line[: m.start()] + f"{f.x} {f.y}" + line[m.end() :]
            p = parse_line(line, width=frame.width if frame else None, height=frame.height if frame else None)
            if not isinstance(p, Command) or p.verb not in draw.ALL_DRAW_VERBS:
                reason = p.reason if isinstance(p, Rejected) else "not a draw line"
                return {"ok": False, "error": f"{line!r}: {reason}"}
            ready.append(p.raw)
        denials = self.denials
        async with self.act_lock:
            if self.denials != denials:
                return {"ok": False, "done": [], "error": QUEUED_AFTER_DENY}
            out = await self.s.live_act(ready)
            if any(act_denied(o) for o in out):
                self.denials += 1
        failed = any(o.startswith("busy") or "denied" in o or "error" in o or "not drawn" in o for o in out)
        return {"ok": not failed, "done": out}

    async def visual_confirm(
        self,
        question: str = "",
        *,
        frame: Frame | None = None,
        wait_after_act: bool = True,
    ) -> dict:
        """Multimodal 0-output-token visual confirmation routed through `google-jev` / `gemini-decision-2`
        with instant failover to `jev` then `rig-edge:auto`."""
        if frame is None:
            if wait_after_act and self.last_act_t is not None:
                # look at a frame taken after the last action
                await self.s.ring.wait_for(lambda f: f.t > self.last_act_t + 0.15, timeout=1.2)
            frame = self.s.ring.newest()
        if frame is None:
            return {"ok": False, "error": "no screen frame"}
        decider = self.visual_decider or self.decider
        if decider is None:
            return {"ok": False, "error": "no decider"}
        q = Question(name="check", kind="predicate", instructions=question or "Is the task done?")
        state: dict[str, Any] | None = None
        browser = getattr(self.resolver, "browser", None) if self.resolver is not None else None
        snap = getattr(browser, "last_snapshot", None) if browser is not None else None
        if snap is not None:
            state = {"page": {"url": snap.url, "title": snap.title, "text": snap.text[:1200]}}
        async with asyncio.timeout(8):
            if state is not None:
                try:
                    answers = await decider.decide([q], images=[frame], state=state)
                except TypeError:
                    answers = await decider.decide([q], images=[frame])
            else:
                answers = await decider.decide([q], images=[frame])
        self.metrics.decisions += 1
        a = answers[0] if answers else None
        p = a.probability if a else None
        if p is None:
            return {"ok": False, "error": "no answer"}
        backend = (
            getattr(a, "backend", None)
            or getattr(decider, "last_backend", None)
            or getattr(decider, "name", "")
        )
        out_tokens = int(getattr(decider, "last_output_tokens", getattr(decider, "output_tokens", 0)) or 0)
        return {
            "ok": True,
            "answer": "yes" if p >= 0.5 else "no",
            "probability": round(p, 2),
            "backend": backend,
            "output_tokens": out_tokens,
        }

    async def tool_check(self, question: str = "") -> dict:
        return await self.visual_confirm(question, wait_after_act=True)

    async def tool_say(self, text: str = "") -> dict:
        await self.s.emit("say", text=text[:300])
        return {"ok": True}

    async def notify_worker_complete(self, rec, *, notice: str | None = None) -> None:
        """Emit concise HUD + voice/text completion notification for an isolated background worker."""
        from ..tasks.workers import format_completion_notice

        msg = notice or format_completion_notice(rec)
        self.worker_notices.append(msg)
        self.trace.append({"t": round(self.s.clock.now(), 3), "worker_complete": rec.worker_id, "notice": msg})
        await self.s.emit("live.worker.notice", worker_id=rec.worker_id, task_id=rec.task_id, status=rec.status, text=msg)
        if getattr(self.backend, "text_turns", True):
            try:
                await self.backend.send_text(f"[Freefall note] {msg}"[:300])
            except Exception:
                pass
        else:
            await self.s.emit("say", text=msg[:220])

    async def tool_task(
        self,
        op: str = "status",
        text: str = "",
        *,
        background: bool = False,
        isolation: str = "auto",
        target_app: str | None = None,
        max_steps: int = 20,
        worker_id: str | None = None,
    ) -> dict:
        s = self.s
        pool = self.background_workers or getattr(s, "workers", None)
        if op == "delegate":
            if not text.strip():
                return {"ok": False, "error": "delegate needs text"}
            use_bg = (
                bool(background)
                or isolation in ("cdp_tab", "private_app")
                or bool(target_app)
                or self.background_workers is not None
            )
            if use_bg:
                try:
                    if hasattr(s, "delegate_background") and self.background_workers is None:
                        info = await s.delegate_background(
                            text,
                            isolation=isolation,
                            target_app=target_app,
                            max_steps=max_steps,
                        )
                        return {
                            "ok": True,
                            "background": True,
                            **info,
                            "note": "running in isolated background worker; you can keep working",
                        }
                    if pool is not None:
                        rec = await pool.delegate(
                            text,
                            isolation=isolation,
                            target_app=target_app,
                            max_steps=max_steps,
                        )
                        return {
                            "ok": True,
                            "background": True,
                            "worker_id": rec.worker_id,
                            "task_id": rec.task_id,
                            "state": rec.status,
                            "isolation": rec.isolation,
                            "tab_id": rec.tab_id,
                            "target_app": rec.target_app,
                            "max_steps": rec.max_steps,
                            "note": "running in isolated background worker; you can keep working",
                        }
                except ValueError as exc:
                    return {"ok": False, "error": str(exc)}
            try:
                # The live model wrote this text: never a user task for memory.
                t = await s.start(text, user=False)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            watcher = asyncio.create_task(self._watch_delegate(t["task_id"]))
            self.tasks.add(watcher)
            watcher.add_done_callback(self.tasks.discard)
            return {
                "ok": True,
                "task_id": t["task_id"],
                "state": t["state"],
                "note": "the planner is working; you will get a note when it ends",
            }
        if op == "add":
            t = s.tasks.add(text)
            await s.publish_tasks()
            return {"ok": True, "task_id": t.id}
        if op == "stop":
            target_wid = worker_id or (text.strip() if text.strip().startswith("bg-") else None)
            if target_wid and pool is not None:
                cancelled = await pool.cancel(target_wid)
                return {"ok": cancelled, "worker_id": target_wid, "cancelled": cancelled}
            await s.stop()
            if pool is not None and pool.active_count() > 0:
                await pool.cancel_all()
            return {"ok": True}
        out: dict[str, Any] = {"ok": True, "tasks": [s.describe(t) for t in s.tasks.recent(8)]}
        if pool is not None:
            workers = pool.status(worker_id) if worker_id else pool.status()
            if workers:
                out["workers"] = workers
        return out

    async def _watch_delegate(self, task_id: int) -> None:
        job = self.s.job
        if job is not None:
            await asyncio.gather(job, return_exceptions=True)
        d = self.s.describe(self.s.tasks.get(task_id))
        note = (d.get("notes") or [""])[-1]
        await self.backend.send_text(f"[Freefall note] Delegated task #{task_id} ended ({d['state']}): {note}"[:500])

    # ----------------------------------------------------------------- report
    def summary(self) -> dict[str, Any]:
        m = self.metrics
        mins = max(1e-6, (self.s.clock.now() - m.started_t) / 60)
        return {
            "provider": self.backend.name,
            "frames_sent": m.frames_sent,
            "frames_per_min": round(m.frames_sent / mins, 1),
            "crops_sent": m.crops_sent,
            "audio_s": round(m.audio_s, 1),
            "tool_calls": len(m.tool_calls),
            "usage": json.loads(json.dumps(m.usage.__dict__)),
            "cost_usd": round(m.usage.cost(self.backend.model) + mins * PER_MINUTE.get(self.backend.model, 0.0), 5),
            "resolver": dict(self.resolver.stats),
            "decisions": m.decisions,
            "interrupts": m.interrupts,
            "barge_in_detections": m.barge_in_detections,
            "barge_in_cancels": m.barge_in_cancels,
            "pivot_cancels": m.pivot_cancels,
            "cancel_latency_p50_ms": _median_ms(m.cancel_latencies_ms),
            "socket_continuities": m.socket_continuities,
            "socket_teardowns": m.socket_teardowns,
            "confirm_micro_turns": m.confirm_micro_turns,
            "confirm_approved": m.confirm_approved,
            "confirm_denied": m.confirm_denied,
            "confirm_latency_p50_ms": _median_ms(m.confirm_latencies_ms),
            "acoustic_vad_starts": m.acoustic_vad_starts,
            "acoustic_voiced_frames": m.acoustic_voiced_frames,
            "turn_latency_p50_ms": _median_ms(m.turn_latencies_ms),
            "audio_flushes": m.audio_flushes,
            "last_audio_flush_ms": m.last_audio_flush_ms,
            "echo_suppressed_chunks": m.echo_suppressed_chunks,
            "voice_fallback_transitions": m.voice_fallback_transitions,
            "voice_fallback_utterances_recovered": m.voice_fallback_utterances_recovered,
            "jitter": self.jitter.telemetry(),
            "errors": m.errors[-5:],
        }
