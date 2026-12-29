import asyncio
import ctypes
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from engine_v2 import supervisor as sup
from engine_v2.streaming_audio import StreamingAudioBridge


def bridge(**kw):
    return StreamingAudioBridge("http://audio", Mock(), Mock(), Mock(), Mock(), **kw)


def test_continuous_loud_audio_and_ordered_finals():
    b = bridge(max_utterance_ms=300)
    for _ in range(90):
        b._audio_q.put(np.ones(480, dtype=np.float32))
    t = threading.Thread(target=b._vad_loop, daemon=True)
    t.start()
    with b._jobs:
        assert b._jobs.wait_for(lambda: len(b._finals) == 9, timeout=1)
    b._enqueue_latest("partial", np.zeros(1), 10)
    b._enqueue_latest("partial", np.ones(1), 10)
    assert [job[2] for job in b._finals] == list(range(1, 10))
    assert all(len(job[1]) == 4800 for job in b._finals)
    assert len(b._partials) == 1
    b.stop()
    t.join(1)


def test_tts_generation_serialization_without_mic(monkeypatch):
    b = bridge()
    sd = Mock()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    ready, release, played, finish, last = [threading.Event() for _ in range(5)]

    async def synth(url, json):
        if json["input"] == "old":
            ready.set()
            await asyncio.to_thread(release.wait, 2)
        return httpx.Response(200, content=np.array([len(json["input"])], dtype="<i2").tobytes())

    def play(arr, **kw):
        (played if arr[0]*32768 == 4 else last).set()

    monkeypatch.setattr(httpx.AsyncClient, "post", staticmethod(synth))
    sd.play.side_effect = play
    sd.wait.side_effect = lambda: finish.wait(2)
    b.start(mic=False)
    sd.InputStream.assert_not_called()
    b.speak_async("old")
    assert ready.wait(1)
    b.stop_tts()
    b.speak_async("next")
    b.speak_async("end")
    release.set()
    assert played.wait(1)
    assert sd.play.call_count == 1
    finish.set()
    assert last.wait(1)
    assert sd.play.call_count == 2
    b.stop()


def test_audio_subprocess_timeout_and_disposal(monkeypatch):
    import local_audio_server as audio
    run = Mock(side_effect=subprocess.TimeoutExpired("mock", 1))
    monkeypatch.setattr(subprocess, "run", run)
    from unittest.mock import AsyncMock
    proc = Mock(returncode=None, wait=AsyncMock(return_value=0))
    proc.stdin.drain = AsyncMock()
    proc.stdout.readline = AsyncMock(side_effect=TimeoutError())
    spawn = AsyncMock(return_value=proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(subprocess.TimeoutExpired) as err:
        asyncio.run(audio._synthesize_pcm_24k_sapi("test"))
    assert 0 < err.value.timeout <= 10
    assert "finally { $s.Dispose()" in spawn.call_args.args[-1]
    proc.stdin.close.assert_called()
    assert audio.sapi.process is None
    with pytest.raises(subprocess.TimeoutExpired):
        audio.stt._decode_audio(b"invalid")
    assert 0 < run.call_args.kwargs["timeout"] <= 10


def test_job_assignment_failure(monkeypatch):
    kernel = Mock()
    kernel.AssignProcessToJobObject.return_value = 0
    kernel.GetLastError.return_value = 5
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    proc = Mock(_handle=7)
    with pytest.raises(OSError, match="Win32 5"):
        sup.assign_service(12, proc)
    proc.kill.assert_called_once()
    kernel.AssignProcessToJobObject.assert_called_once_with(12, 7)


def test_job_scope_and_audio_timeout(monkeypatch, tmp_path):
    kernel = Mock()
    kernel.CreateJobObjectW.return_value = 9
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    monkeypatch.setattr(sup, "LOG_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["supervisor", "--no-brain"])
    monkeypatch.setattr(sup.time, "sleep", Mock())
    monkeypatch.setattr(sup, "http_ok", Mock(side_effect=[False, True, False, True]))
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    processes = [Mock(_handle=i) for i in (20, 21, 22)]
    for p in processes:
        p.poll.return_value = None
        p.wait.return_value = 0
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=processes))
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("SKYDIVE_REMOTE_TOKEN", "dummy")
    with pytest.raises(SystemExit) as result:
        sup.main()
    assert result.value.code == 0
    assert [c.args for c in kernel.AssignProcessToJobObject.call_args_list] == [(9, 20), (9, 21)]
    kernel.CloseHandle.assert_called_once_with(9)
    monkeypatch.setattr(sup, "http_ok", lambda url: False)
    with pytest.raises(TimeoutError):
        sup.wait_audio(processes[1], "test.log")


def test_launcher_restores_proxy():
    script = (Path(__file__).resolve().parents[1] / "start_skydive_v2.ps1").read_text()
    before, cleanup = script.split("finally {")
    assert "$previousProxy = $env:NO_PROXY" in before
    assert '$env:NO_PROXY = "127.0.0.1,localhost"' in before.split("try {")[1]
    assert "$env:NO_PROXY = $previousProxy" in cleanup



def test_engine_initializes_speech_only(monkeypatch):
    from engine_v2 import orchestrator
    engine = orchestrator.SkyDiveEngineV2("", "", False, False, True, False, "", "", "")
    audio = Mock()
    monkeypatch.setattr(orchestrator, "StreamingAudioBridge", Mock(return_value=audio))
    engine._lines = lambda: iter(["quit"])
    engine.broker.start = Mock()
    engine.run("http://localhost")
    audio.start.assert_called_once_with(mic=False)
    audio.stop.assert_called_once()
