"""The Mac app stops the brain it started with SIGTERM (`BrainProcess.stopNow`,
and `exit_with_app` when the app goes away). The brain then shuts down the way
Ctrl+C does: it closes its sessions and removes its control socket, instead of
dying at once and leaving ~/.freefall/control-<port>.sock behind (public #1931).

A real `freefall serve` in a subprocess with a temporary HOME and the fake
provider: no key, no network beyond loopback, no screen."""

import asyncio
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and the unix control socket")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def home():
    # Short, like tests/ws_test_server.py: a unix socket path has a ~104 byte limit.
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        os.chmod(d, 0o700)
        yield Path(d)


def start_brain(home, port, *, like_the_app=False):
    """like_the_app: started the way Freefall.app starts it, with
    FREEFALL_EXIT_WITH_APP=1 and its stdin held open by the app."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update(HOME=str(home), PYTHONUNBUFFERED="1")
    env.pop("FREEFALL_EXIT_WITH_APP", None)
    if like_the_app:
        env["FREEFALL_EXIT_WITH_APP"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "freefall", "serve", "--port", str(port), "--provider", "fake", "--decider", "fake"],
        env=env,
        stdin=subprocess.PIPE if like_the_app else subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        # Ctrl+C reaches it as in a terminal, even when pytest runs as a background job.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )
    control = home / ".freefall" / f"control-{port}.sock"
    deadline = time.monotonic() + 20
    while not control.exists():
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            raise AssertionError(f"the brain did not start: {proc.communicate()[1][-2000:]}")
        time.sleep(0.05)
    return proc, control


def stop(proc, sig):
    proc.send_signal(sig)
    try:
        code = proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise AssertionError("the brain did not exit within 10 s") from None
    return code, proc.stderr.read()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_the_brain_shuts_down_cleanly_and_removes_its_control_socket(home, sig):
    proc, control = start_brain(home, free_port())
    code, err = stop(proc, sig)
    assert code == 0, err
    assert "Traceback" not in err
    assert not control.exists()


@pytest.mark.parametrize("how", ["quit", "app went away"])
def test_a_brain_started_like_the_app_stops_cleanly(home, how):
    """Quit or restart: the app sends SIGTERM. Crash or force quit: the app's
    end of stdin closes, and exit_with_app sends SIGTERM itself. Either way the
    brain shuts down cleanly, with no "Fatal Python error" about stdin at
    interpreter shutdown from the thread that watches it."""
    proc, control = start_brain(home, free_port(), like_the_app=True)
    if how == "quit":
        proc.send_signal(signal.SIGTERM)
    else:
        proc.stdin.close()
    try:
        code = proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise AssertionError("the brain did not exit within 10 s") from None
    err = proc.stderr.read()
    assert code == 0, err
    assert "Fatal Python error" not in err and "Traceback" not in err
    assert not control.exists()


def test_a_connected_app_session_is_closed_not_dropped(home):
    """Session.close() runs: the app's connection gets a closing handshake
    (1001, going away), not a dropped TCP connection (1006)."""
    port = free_port()
    proc, control = start_brain(home, port)

    async def run():
        async with connect(f"ws://127.0.0.1:{port}/v1/session", proxy=None) as ws:
            await ws.send(json.dumps({"type": "session.create", "data": {"mode": "dry-run", "modes": ["dry-run"]}}))
            async with asyncio.timeout(10):
                while json.loads(await ws.recv())["type"] != "session.created":
                    pass
            proc.send_signal(signal.SIGTERM)
            with pytest.raises(ConnectionClosed) as closed:
                async with asyncio.timeout(10):
                    while True:
                        await ws.recv()
            return closed.value.rcvd

    try:
        rcvd = asyncio.run(run())
    finally:
        try:
            code = proc.wait(10)  # already asked to stop: a second SIGTERM would kill it
        except subprocess.TimeoutExpired:
            proc.kill()
            raise AssertionError("the brain did not exit within 10 s") from None
        err = proc.stderr.read()
    assert rcvd is not None and rcvd.code == 1001, rcvd
    assert code == 0, err
    assert not control.exists()


def hold_a_client(port):
    """A client that completes the websocket handshake and then never answers
    a close, so the brain's shutdown waits on it: a shutdown that hangs."""
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall(
        (
            f"GET /v1/session HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ).encode()
    )
    head = b""
    while b"\r\n\r\n" not in head:
        head += s.recv(4096)
    assert head.startswith(b"HTTP/1.1 101"), head[:80]
    return s


def test_a_second_sigterm_kills_a_brain_stuck_in_shutdown(home):
    """The first SIGTERM asks for a clean shutdown; a second one is the
    default action again, so nothing can keep the brain running."""
    port = free_port()
    proc, _ = start_brain(home, port)
    with hold_a_client(port):
        proc.send_signal(signal.SIGTERM)
        time.sleep(1)
        assert proc.poll() is None  # still waiting on the client
        proc.send_signal(signal.SIGTERM)
        started = time.monotonic()
        assert proc.wait(5) == -signal.SIGTERM
        assert time.monotonic() - started < 2


def test_a_brain_stuck_in_shutdown_still_ends_after_the_grace_period(home):
    """One SIGTERM and a shutdown that hangs: the hard stop ends the brain
    about TERM_GRACE_S later, with its control socket already removed."""
    from freefall.cli import TERM_GRACE_S

    port = free_port()
    proc, control = start_brain(home, port)
    with hold_a_client(port):
        started = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(TERM_GRACE_S + 10) == 143
        took = time.monotonic() - started
    assert TERM_GRACE_S - 1 < took < TERM_GRACE_S + 5, took
    assert not control.exists()


def test_a_shutdown_that_hangs_ends_after_the_grace_period():
    """A brain whose app went away must never outlive it, even if its
    shutdown hangs: the guard started by SIGTERM exits regardless."""
    code = "import time; from freefall.cli import hard_stop_after; hard_stop_after(0.2); time.sleep(30)"
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-c", code], timeout=20)
    assert done.returncode == 143
    assert time.monotonic() - started < 10


def test_a_socket_that_is_no_longer_ours_is_left_alone(home):
    """Only the control socket this brain made is removed: a path some other
    process has put there since is not."""
    from freefall.server import _remove_if_ours

    path = home / "control-1.sock"
    with socket.socket(socket.AF_UNIX) as s:
        s.bind(str(path))
        ours = path.stat()
    path.unlink()
    path.write_text("someone else's")  # a different file in the same place
    _remove_if_ours(path, ours)
    assert path.read_text() == "someone else's"

    with socket.socket(socket.AF_UNIX) as s:
        path.unlink()
        s.bind(str(path))
        ours = path.stat()
    _remove_if_ours(path, ours)
    assert not path.exists()
    _remove_if_ours(path, ours)  # already gone: nothing to do


def test_a_stop_during_startup_still_removes_the_control_socket(home, monkeypatch):
    """A stop that lands after the control socket is bound, before
    start_unix_server returns, still removes the file."""
    from freefall.config import Config
    from freefall.server import serve, socket_path

    monkeypatch.setenv("HOME", str(home))

    async def bound_then_stopped(handler, path, **kwargs):
        s = socket.socket(socket.AF_UNIX)
        s.bind(str(path))
        s.close()
        raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "start_unix_server", bound_then_stopped)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(serve("127.0.0.1", 0, Config(provider="fake", decider="fake")))
    assert not socket_path(0).exists()


def test_a_brain_whose_app_went_away_arms_the_hard_stop_first(monkeypatch):
    """exit_with_app starts the hard stop itself before its SIGTERM: a loop
    stuck in a blocking call would never run the SIGTERM handler."""
    import threading

    from freefall import cli

    calls = []
    done = threading.Event()
    monkeypatch.setattr(cli, "hard_stop_after", lambda seconds: calls.append(("hard stop", seconds)))

    def kill(pid, sig):
        calls.append(("kill", sig))
        done.set()

    monkeypatch.setattr(os, "kill", kill)
    r, w = os.pipe()
    cli.exit_with_app(os.fdopen(r, "rb"))
    os.close(w)
    assert done.wait(5)
    assert calls == [("hard stop", cli.TERM_GRACE_S), ("kill", signal.SIGTERM)]
