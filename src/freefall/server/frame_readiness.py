"""Fresh-frame and capture-hold state for a session.

The client may hold screen frames while it hides a password field or waits for
Accessibility.  A clear report is not enough: callers must also wait for a
frame from the post-clear generation before planning or sending input.
"""

from __future__ import annotations

from ..types import Frame


class FrameReadiness:
    """Own the capture-hold generation and fresh-frame invariant.

    ``ring`` is deliberately supplied by the session.  The module owns the
    readiness state and waiting predicate, while the ring remains responsible
    for storing and waking on frames.
    """

    def __init__(self, clock, ring):
        self._clock = clock
        self._ring = ring
        self._frames_held: tuple[str, float] | None = None
        self._frame_hold: tuple[str, float] | None = None
        self._frame_generation = 0
        self._fresh_after: float | None = None

    @property
    def frames_held(self) -> tuple[str, float] | None:
        return self._frames_held

    @property
    def fresh_after(self) -> float | None:
        return self._fresh_after

    @fresh_after.setter
    def fresh_after(self, value: float | None) -> None:
        self._fresh_after = value

    def note_frames_held(self, reason: str | None) -> None:
        """Record a client hold or its clear report."""
        if reason is None:
            self._frames_held = None
            self._ring.notify()
            return
        if not isinstance(reason, str) or not reason or len(reason) > 200 or not reason.isprintable():
            raise ValueError("invalid frames_held")
        if self._frames_held is None:
            self._frame_generation += 1
        self._frames_held = (reason, self._frames_held[1] if self._frames_held else self._clock.now())
        self._frame_hold = self._frames_held
        self._ring.notify()

    def frame_meta(self) -> dict[str, int]:
        """Return metadata for a frame entering the session ring."""
        if not self._frame_generation:
            return {}
        return {"hold_generation": self._frame_generation if self._frames_held is None else -1}

    def frame_hold(self, frame: Frame | None = None) -> tuple[str, float] | None:
        """Return the active hold for a frame, including post-clear recovery."""
        if self._frames_held is not None:
            return self._frames_held
        frame = frame if frame is not None else self._ring.newest()
        if self._frame_hold and (frame is None or frame.meta.get("hold_generation", 0) != self._frame_generation):
            return self._frame_hold
        return None

    def is_ready(self, frame: Frame) -> bool:
        return self.frame_hold(frame) is None and (self._fresh_after is None or frame.t > self._fresh_after)

    def held_message(self) -> str:
        if self._frames_held is not None:
            return f"held: the app is not sending the screen ({self._frames_held[0]}); wait until it does"
        return "held: waiting for a fresh frame after the app resumed sending the screen"

    async def wait(self, *, allow_held: bool = False) -> None:
        """Wait until a frame is usable, preserving the current hold semantics."""
        while True:
            if self._frames_held is not None:
                if allow_held:
                    return
                raise ValueError(self.held_message())
            after = self._fresh_after
            if after is None and self.frame_hold() is None:
                return
            generation = self._frame_generation
            if not await self._ring.wait_for(
                lambda f, after=after, generation=generation: (
                    self._frames_held is not None
                    or self._frame_generation != generation
                    or (self.frame_hold(f) is None and (after is None or f.t > after))
                ),
                5,
            ):
                raise ValueError("waiting for a fresh frame")
            if self._frame_generation != generation and not allow_held:
                raise ValueError(self.held_message())
            if self._frames_held is not None or self._frame_generation != generation or self._fresh_after != after:
                continue
            self._fresh_after = None
            return
