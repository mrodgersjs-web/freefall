"""A failed bench client start must not leak the log file or the child."""

import asyncio
import sys
from pathlib import Path

import pytest

from freefall import bench_live
from freefall.bench_live import Bench
from freefall.config import Config


class _Hub:
    sessions: set = set()


def test_client_up_closes_the_log_and_reaps_the_child_when_it_never_connects(tmp_path, monkeypatch):
    if sys.platform == "win32":
        fake = tmp_path / "freefall.cmd"
        fake.write_text("@exit /b 3\r\n", encoding="utf-8")
    else:
        fake = tmp_path / "freefall"
        fake.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
        fake.chmod(0o755)
    bench = Bench(Config(), freefall=fake, fixture=tmp_path, out_dir=tmp_path)
    bench.hub = _Hub()

    opened = []
    real_open = Path.open

    def tracking_open(self, *args, **kwargs):
        fh = real_open(self, *args, **kwargs)
        opened.append(fh)
        return fh

    monkeypatch.setattr(Path, "open", tracking_open)

    procs = []
    real_exec = asyncio.create_subprocess_exec

    async def tracking_exec(*args, **kwargs):
        proc = await real_exec(*args, **kwargs)
        procs.append(proc)
        return proc

    async def fast_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", tracking_exec)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    offloaded = []
    real_to_thread = asyncio.to_thread

    async def tracking_to_thread(func, /, *args, **kwargs):
        offloaded.append(func)
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", tracking_to_thread)

    async def scenario():
        with pytest.raises(RuntimeError):
            await bench.client_up(tmp_path / "client.log")

    asyncio.run(scenario())
    assert opened and all(fh.closed for fh in opened)
    assert procs and procs[0].returncode is not None
    # Log open and read stay off the event loop (#1955).
    assert len(offloaded) == 2


def test_fixture_up_runs_commands_without_blocking_the_loop(tmp_path, monkeypatch):
    bench = Bench(Config(), freefall=tmp_path, fixture=tmp_path / "FixtureApp.app", out_dir=tmp_path)
    commands = []

    class _Proc:
        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        commands.append(args)
        return _Proc()

    async def fast_sleep(_seconds):
        return None

    async def opened_label(_name):
        return "Nothing opened"

    def blocking_run(*args, **kwargs):
        raise AssertionError("subprocess.run blocks the event loop")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(bench_live.subprocess, "run", blocking_run)
    monkeypatch.setattr(bench, "read_label", opened_label)

    asyncio.run(bench.fixture_up())
    assert commands == [
        ("pkill", "-x", "FixtureApp"),
        ("open", "-g", "-n", str(tmp_path / "FixtureApp.app")),
    ]
