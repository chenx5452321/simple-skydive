#!/usr/bin/env python3
"""Keep only managed inference and audio services in a kill-on-close job."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
LLAMA_EXE = ROOT_DIR / "bin" / "llama-vulkan" / "llama-server.exe"
MODEL_DIR = ROOT_DIR / "models" / "skyduplex-qwen3.5-4b"
GGUF_PATH = MODEL_DIR / "SkyDuplex-Qwen3.5-4B-Q4_K_M.gguf"
MMPROJ_PATH = MODEL_DIR / "mmproj-F16.gguf"
AUDIO_SERVER_PY = ROOT_DIR / "local_audio_server.py"
ORCH_PY = ROOT_DIR / "engine_v2" / "orchestrator.py"
LOG_DIR = ROOT_DIR / "logs"

# Win32 Job Object constants
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def create_kill_on_close_job() -> int:
    k32 = ctypes.windll.kernel32
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CreateJobObjectW.restype = wt.HANDLE
    k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]

    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError("CreateJobObjectW failed")

    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = k32.SetInformationJobObject(
        job,
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        k32.CloseHandle(job)
        raise OSError("SetInformationJobObject failed")

    return int(job)


def assign_service(job, process):
    kernel = ctypes.windll.kernel32
    if not kernel.AssignProcessToJobObject(job, int(process._handle)):
        error = kernel.GetLastError()
        process.kill()
        process.wait(timeout=3)
        raise OSError(error, f"AssignProcessToJobObject failed (Win32 {error})")


def wait_audio(process, log):
    for _ in range(40):
        time.sleep(.3)
        if process.poll() is not None:
            raise RuntimeError(f"audio-server exited early (code={process.returncode}); see {log}")
        if http_ok("http://127.0.0.1:8781/healthz"):
            return
    raise TimeoutError(f"audio-server health check timed out; see {log}")


def http_ok(url: str) -> bool:
    try:
        with httpx.Client(trust_env=False, timeout=1.5) as c:
            return c.get(url).status_code == 200
    except Exception:
        return False


def ensure_workbuddy_api_if_configured() -> None:
    """If .env.local points to a local WorkBuddy API (127.0.0.1:18765) and WORKBUDDY_API_DIR is set, ensure it is running."""
    env_path = ROOT_DIR / ".env.local"
    from urllib.parse import urlsplit
    keys = ("DEEP_BRAIN_BASE_URL", "BRAIN_BASE_URL", "FAST_BRAIN_BASE_URL")
    env_map: dict[str, str] = {key: os.environ[key] for key in (*keys, "WORKBUDDY_API_DIR") if key in os.environ}
    if env_path.is_file():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            key, _, value = raw.partition("=")
            k = key.strip()
            if k in (*keys, "WORKBUDDY_API_DIR"):
                env_map.setdefault(k, value.strip().strip('"').strip("'"))
    urls = {k: env_map[k] for k in keys if k in env_map}
    if not any(urlsplit(url).netloc == "127.0.0.1:18765" for url in urls.values()):
        return
    if http_ok("http://127.0.0.1:18765/health"):
        return
    wb_dir_raw = env_map.get("WORKBUDDY_API_DIR", "").strip()
    if not wb_dir_raw:
        return
    wb_dir = Path(wb_dir_raw)
    ctl_mjs = wb_dir / "ctl.mjs"
    if not ctl_mjs.is_file():
        return
    print("[SkyDive-v2] Starting WorkBuddy Local API (127.0.0.1:18765)...", flush=True)
    # Break away from Job Object so WorkBuddy daemon persists cleanly after terminal exit
    flags = subprocess.CREATE_NO_WINDOW | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
    try:
        subprocess.run(
            ["node", str(ctl_mjs), "start"],
            cwd=str(wb_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            creationflags=flags,
        )
    except Exception:
        # Fallback without breakaway flag if Job Object forbids breakaway
        subprocess.run(
            ["node", str(ctl_mjs), "start"],
            cwd=str(wb_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    for _ in range(25):
        time.sleep(0.2)
        if http_ok("http://127.0.0.1:18765/health"):
            return


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Job-Object supervised launcher for SkyDive Engine v2")
    parser.add_argument("--remote-url")
    parser.add_argument("--remote-token")
    parser.add_argument("--auto-confirm", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--no-mic", action="store_true")
    parser.add_argument("--tts", action="store_true")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument("--no-brain", action="store_true")
    parser.add_argument("--brain-mode", choices=("auto", "fast", "deep"), default="auto")
    args = parser.parse_args()

    remote_token = os.environ.pop("SKYDIVE_REMOTE_TOKEN", "")
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    llama_log = LOG_DIR / "llama-server-v2.err.log"
    audio_log = LOG_DIR / "audio-server-v2.err.log"

    if not args.no_brain:
        ensure_workbuddy_api_if_configured()

    job_handle = create_kill_on_close_job()
    children: list[subprocess.Popen] = []
    log_files = []

    try:
        # 1. Launch llama-server.exe inside the Job Object (0 RAM prompt-cache, Vulkan1 RTX 5070)
        if not http_ok("http://127.0.0.1:8780/health"):
            print("[SkyDive-v2] Starting Vulkan1 (RTX 5070) llama-server (Job-Object guarded, --cache-ram 0)...", flush=True)
            lf = open(llama_log, "wb")
            log_files.append(lf)
            llama_cmd = [
                str(LLAMA_EXE),
                "-m", str(GGUF_PATH),
                "--mmproj", str(MMPROJ_PATH),
                "--device", "Vulkan1",
                "--ctx-size", "8192",
                "-np", "1",
                "-ngl", "-1",
                "--cache-ram", "0",
                # The bundled server defaults to 8192 tokens between checkpoints.
                # Retain the shared image prefix across short Qwen hybrid-model turns.
                "--ctx-checkpoints", "3",
                "--checkpoint-min-step", "0",
                "--image-min-tokens", "1024",
                "--no-cache-idle-slots",
                "--special",
                "--host", "127.0.0.1",
                "--port", "8780",
            ]
            p_llama = subprocess.Popen(
                llama_cmd,
                stdout=subprocess.DEVNULL,
                stderr=lf,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            children.append(p_llama)
            assign_service(job_handle, p_llama)
            for _ in range(80):
                time.sleep(0.4)
                if p_llama.poll() is not None:
                    raise RuntimeError(f"llama-server exited early (code={p_llama.returncode}); see {llama_log}")
                if http_ok("http://127.0.0.1:8780/health"):
                    break
            else:
                raise RuntimeError("llama-server health check timed out")

        # 2. Launch local CPU audio server inside the Job Object if mic or TTS enabled
        tts_enabled = bool(args.tts and not args.no_tts)
        if (not args.no_mic or tts_enabled) and not http_ok("http://127.0.0.1:8781/healthz"):
            print("[SkyDive-v2] Starting local CPU audio server (SenseVoice-Small 68ms)...", flush=True)
            af = open(audio_log, "wb")
            log_files.append(af)
            p_audio = subprocess.Popen(
                [sys.executable, "-u", str(AUDIO_SERVER_PY)],
                stdout=subprocess.DEVNULL,
                stderr=af,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            children.append(p_audio)
            assign_service(job_handle, p_audio)
            wait_audio(p_audio, audio_log)

        # 3. Run orchestrator in foreground (shares console stdin/stdout)
        orch_cmd = [
            sys.executable, "-u", str(ORCH_PY),
            "--brain-mode", args.brain_mode,
            "--llama-url", "http://127.0.0.1:8780",
            "--audio-url", "http://127.0.0.1:8781",
        ]
        if args.auto_confirm:
            orch_cmd.append("--auto-confirm")
        if args.execute:
            orch_cmd.append("--execute")
        if args.no_mic:
            orch_cmd.append("--no-mic")
        if args.no_overlay:
            orch_cmd.append("--no-overlay")
        if tts_enabled:
            orch_cmd.append("--tts")
        if args.no_tts:
            orch_cmd.append("--no-tts")
        if args.no_prewarm:
            orch_cmd.append("--no-prewarm")
        if args.no_brain:
            orch_cmd.append("--no-brain")

        orch_env = os.environ.copy()
        if args.remote_url:
            orch_cmd.extend(["--remote-url", args.remote_url])
        if args.remote_token or remote_token:
            orch_env["SKYDIVE_REMOTE_TOKEN"] = args.remote_token or remote_token
        p_orch = subprocess.Popen(orch_cmd, env=orch_env)
        children.append(p_orch)
        raise SystemExit(p_orch.wait())
    except KeyboardInterrupt:
        pass
    finally:
        for p in reversed(children):
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
        time.sleep(0.15)
        for p in reversed(children):
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass
        for f in log_files:
            try:
                f.close()
            except Exception:
                pass
        if job_handle:
            ctypes.windll.kernel32.CloseHandle(job_handle)


if __name__ == "__main__":
    main()
