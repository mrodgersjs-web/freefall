from __future__ import annotations

import asyncio

from freefall.capture.ring import FrameRing
from freefall.server.frame_readiness import FrameReadiness
from freefall.types import Frame


class Clock:
    def __init__(self, value=10.0):
        self.value = value

    def now(self):
        return self.value


def frame(meta=None, t=10.0):
    return Frame(b"jpeg", 1, 1, t, meta=meta or {})


def test_a_cleared_hold_rejects_pre_hold_frame_but_accepts_post_clear_frame():
    clock = Clock()
    readiness = FrameReadiness(clock, FrameRing())
    before = frame(readiness.frame_meta())

    readiness.note_frames_held("password field")
    readiness.note_frames_held(None)
    after = frame(readiness.frame_meta())

    assert readiness.frame_hold(before) == ("password field", 10.0)
    assert readiness.frame_hold(after) is None
    assert after.meta["hold_generation"] == 1
    assert readiness.held_message() == "held: waiting for a fresh frame after the app resumed sending the screen"


def test_a_planner_can_enter_while_the_client_hold_is_still_active():
    async def run():
        readiness = FrameReadiness(Clock(), FrameRing())
        readiness.note_frames_held("password field")
        await readiness.wait(allow_held=True)

    asyncio.run(run())


def test_fresh_after_requires_a_frame_after_the_invalidation_time():
    async def run():
        clock = Clock(10.0)
        ring = FrameRing()
        readiness = FrameReadiness(clock, ring)
        ring.push(frame(t=9.0))
        readiness.fresh_after = 10.0
        work = asyncio.create_task(readiness.wait())
        await asyncio.sleep(0)
        assert not work.done()
        ring.push(frame(t=11.0))
        await work
        assert readiness.fresh_after is None

    asyncio.run(run())
