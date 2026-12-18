"""Every exit from a CLI run closes the run log and task store.

Issue #2000: the early returns after voice startup (and the empty-request
return) bypassed the Telemetry.close / TaskStore.close at the end of
`_run_async`, leaving the run-log file and SQLite connection open.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from freefall import cli
from freefall.audio.voice import TranscriptionFailed, VoiceDecisionFailed
from freefall.brain import RunResult
from freefall.config import Config

from test_voice_local import _fake_capture


def _raises(exc):
    async def start(*args, **kwargs):
        raise exc

    return start


async def _no_utterance(*args, **kwargs):
    return None


def run_session(tmp_path, monkeypatch, argv, *, voice_start=None, result=None):
    """Set up `_run_async` with fake capture, provider, decider and spies.

    No display, microphone, audio file or network is opened: only the capture
    backend/display are fake, and voice startup is replaced by `voice_start`.
    Returns a callable that runs the session plus the Telemetry and TaskStore
    mocks and the Brain.run spy.
    """
    _fake_capture(monkeypatch)
    tele = Mock()
    tele.session_id = "test-session"
    tele.path = tmp_path / "runs" / "test-session.jsonl"
    tasks = Mock()
    tasks.add.return_value = SimpleNamespace(id=1)
    tasks.get.return_value = SimpleNamespace(status="done")
    monkeypatch.setattr("freefall.telemetry.Telemetry", Mock(return_value=tele))
    monkeypatch.setattr("freefall.tasks.TaskStore", Mock(return_value=tasks))
    if voice_start is not None:
        monkeypatch.setattr(cli, "_voice_start", voice_start)
    run = AsyncMock(return_value=result or RunResult(status="done"))
    monkeypatch.setattr("freefall.brain.Brain.run", run)
    cfg = Config(
        provider="fake:demo",
        decider="fake",
        stt="fake:fixture",
        data_dir=str(tmp_path),
        runs_dir=str(tmp_path / "runs"),
    )
    args = cli.build_parser().parse_args(argv)
    return (lambda: asyncio.run(cli._run_async(args, cfg))), tele, tasks, run


@pytest.mark.parametrize(
    ("argv", "start", "expected_code", "expected_output"),
    [
        pytest.param(
            ["run", "--no-tap", "--voice"],
            _raises(TranscriptionFailed("speech-to-text HTTP 503")),
            3,
            "speech-to-text failed",
            id="voice-transcription-failed",
        ),
        pytest.param(
            ["run", "--no-tap", "--voice"],
            _raises(VoiceDecisionFailed()),
            3,
            "voice decision failed",
            id="voice-decision-failed",
        ),
        pytest.param(
            ["run", "--no-tap", "--voice"],
            _raises(RuntimeError("audio unavailable")),
            2,
            "voice input unavailable",
            id="voice-input-unavailable",
        ),
        pytest.param(
            ["run", "--no-tap", "--voice"],
            _no_utterance,
            1,
            "no utterance addressed",
            id="no-utterance-addressed",
        ),
        pytest.param(
            ["run", "--no-tap"],
            None,
            2,
            "nothing to do",
            id="nothing-to-do",
        ),
    ],
)
def test_each_early_exit_closes_log_and_store(
    tmp_path, monkeypatch, capsys, argv, start, expected_code, expected_output
):
    session, tele, tasks, run = run_session(tmp_path, monkeypatch, argv, voice_start=start)

    assert session() == expected_code
    assert expected_output in capsys.readouterr().out
    run.assert_not_awaited()
    tele.close.assert_called_once_with()
    tasks.close.assert_called_once_with()


def test_voice_start_system_exit_still_closes_log_and_store(tmp_path, monkeypatch):
    async def refuses(*args, **kwargs):
        raise SystemExit("No key for speech to text")

    session, tele, tasks, run = run_session(
        tmp_path, monkeypatch, ["run", "--no-tap", "--voice"], voice_start=refuses
    )

    with pytest.raises(SystemExit, match="No key for speech to text"):
        session()
    run.assert_not_awaited()
    tele.close.assert_called_once_with()
    tasks.close.assert_called_once_with()


def test_normal_completion_closes_log_and_store_once(tmp_path, monkeypatch):
    session, tele, tasks, run = run_session(
        tmp_path, monkeypatch, ["run", "--no-tap", "--text", "hello"]
    )

    assert session() == 0
    run.assert_awaited_once_with("hello")
    tele.close.assert_called_once_with()
    tasks.close.assert_called_once_with()
