#!/usr/bin/env python3
"""Local OpenAI-compatible STT + TTS micro-server for DeskDive (CPU-only, 0 VRAM).

Endpoints:
  - GET  /healthz                  : Service health and engine metadata
  - POST /v1/audio/transcriptions  : OpenAI Whisper-compatible STT (SenseVoice-Small int8 -> faster-whisper fallback)
  - POST /v1/audio/speech          : OpenAI TTS-compatible raw 24kHz s16le mono PCM (edge-tts + ffmpeg)
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import io
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
SENSEVOICE_DIR = Path(
    os.environ.get(
        "SENSEVOICE_MODEL_DIR",
        str(BASE_DIR / "models" / "sense-voice-small"),
    )
)
HOST = os.environ.get("SKYDIVE_AUDIO_HOST", "127.0.0.1")
PORT = int(os.environ.get("SKYDIVE_AUDIO_PORT", "8781"))
DEFAULT_TTS_VOICE = os.environ.get("SKYDIVE_TTS_VOICE", "zh-CN-XiaoxiaoNeural")
DEFAULT_TTS_RATE = os.environ.get("SKYDIVE_TTS_RATE", "+12%")
STT_THREADS = int(os.environ.get("SKYDIVE_STT_THREADS", "6"))

TAG_RE = re.compile(r"<\|[^|]+\|>")


class SttBackend:
    def __init__(self) -> None:
        self.engine_name = "uninitialized"
        self.load_ms = 0
        self.last_asr_ms: Optional[int] = None
        self.sherpa_recognizer = None
        self.whisper_model = None

    def load(self) -> None:
        t0 = time.perf_counter()
        fp32_path = SENSEVOICE_DIR / "model.onnx"
        int8_path = SENSEVOICE_DIR / "model.int8.onnx"
        model_path = fp32_path if fp32_path.is_file() else int8_path
        tokens_path = SENSEVOICE_DIR / "tokens.txt"
        stt_lang = os.environ.get("SKYDIVE_STT_LANGUAGE", "zh").strip()
        if model_path.is_file() and tokens_path.is_file():
            import sherpa_onnx

            self.sherpa_recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=STT_THREADS,
                language=stt_lang,
                use_itn=True,
                debug=False,
            )
            prec = "fp32" if model_path == fp32_path else "int8"
            self.engine_name = f"sherpa-onnx-sense-voice-small-{prec}({stt_lang or 'auto'})"
        else:
            from faster_whisper import WhisperModel

            try:
                self.whisper_model = WhisperModel(
                    "small",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=STT_THREADS,
                    local_files_only=True,
                )
            except Exception:
                self.whisper_model = WhisperModel(
                    "small",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=STT_THREADS,
                )
            self.engine_name = "faster-whisper-small-int8"
        self.load_ms = int((time.perf_counter() - t0) * 1000)

    def _decode_audio(self, raw_bytes: bytes) -> tuple[np.ndarray, int]:
        try:
            samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if samples.ndim > 1:
                samples = np.mean(samples, axis=1)
            return np.ascontiguousarray(samples, dtype=np.float32), int(sr)
        except Exception:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    "pipe:0",
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "pipe:1",
                ],
                input=raw_bytes,
                capture_output=True,
                check=True, timeout=9,
            )
            samples = np.frombuffer(proc.stdout, dtype=np.float32)
            return np.ascontiguousarray(samples, dtype=np.float32), 16000

    def _resample_16k(self, samples: np.ndarray, sr: int) -> np.ndarray:
        if sr == 16000 or samples.size == 0:
            return samples
        new_len = max(1, int(round(samples.size * 16000 / sr)))
        x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32)

    def _prepare_samples(self, samples: np.ndarray) -> np.ndarray:
        """Remove DC offset, gently normalize low laptop-mic gain, and pad edges for CTC/AED decoding."""
        if samples.size == 0:
            return samples
        samples = samples - float(np.mean(samples))
        peak = float(np.max(np.abs(samples)))
        if 0.008 < peak < 0.45:
            gain = min(6.0, 0.72 / peak)
            samples = np.clip(samples * gain, -1.0, 1.0)
        pad = np.zeros(2560, dtype=np.float32)  # 160ms silence padding at start & end
        return np.ascontiguousarray(np.concatenate([pad, samples, pad]), dtype=np.float32)

    def transcribe(self, raw_bytes: bytes, language: Optional[str] = None) -> tuple[str, int]:
        samples, sr = self._decode_audio(raw_bytes)
        if samples.size == 0:
            return "", 0
        samples = self._resample_16k(samples, sr)
        centered = samples - float(np.mean(samples))
        if float(np.max(np.abs(centered))) < 0.008:
            return "", 0
        samples = self._prepare_samples(centered)

        t0 = time.perf_counter()
        if self.sherpa_recognizer is not None:
            stream = self.sherpa_recognizer.create_stream()
            stream.accept_waveform(16000, samples)
            self.sherpa_recognizer.decode_stream(stream)
            text = TAG_RE.sub("", stream.result.text).strip()
        elif self.whisper_model is not None:
            lang = (language or "zh").split("-")[0]
            segments, _ = self.whisper_model.transcribe(
                samples,
                language=lang,
                beam_size=1,
                best_of=1,
                condition_on_previous_text=False,
                vad_filter=True,
            )
            text = "".join(seg.text for seg in segments).strip()
        else:
            raise RuntimeError("STT backend not initialized")

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        self.last_asr_ms = elapsed_ms
        return text, elapsed_ms


class SpeechRequest(BaseModel):
    input: str
    model: Optional[str] = "edge-tts"
    voice: Optional[str] = DEFAULT_TTS_VOICE
    response_format: Optional[str] = "pcm"
    speed: Optional[float] = 1.0


stt = SttBackend()


@asynccontextmanager
async def lifespan(app):
    stt.load()
    print(
        f"[audio-server] Ready on http://{HOST}:{PORT} | stt={stt.engine_name} ({stt.load_ms}ms)",
        flush=True,
    )
    try:
        yield
    finally:
        await sapi.close()


app = FastAPI(title="SkyDive Local Audio Server", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict:
    return {
        "ok": True,
        "stt_engine": stt.engine_name,
        "load_ms": stt.load_ms,
        "last_asr_ms": stt.last_asr_ms,
    }


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: Optional[str] = Form(default="sense-voice-small"),
    language: Optional[str] = Form(default=None),
    response_format: Optional[str] = Form(default="json"),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        return JSONResponse({"text": ""})
    try:
        text, elapsed_ms = await asyncio.to_thread(stt.transcribe, raw_bytes, language)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT failed: {exc}") from exc

    if response_format == "text":
        return PlainTextResponse(text)
    return JSONResponse({"text": text, "asr_ms": elapsed_ms, "engine": stt.engine_name})


_SAPI_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $s.Rate = 2
    $v = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1
    if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }
    $fmt = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(24000,
        [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    while ($null -ne ($line = [Console]::ReadLine())) {
        $buf = [IO.MemoryStream]::new()
        try {
            $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($line))
            $s.SetOutputToAudioStream($buf, $fmt)
            $s.Speak($text)
            $s.SetOutputToNull()
            [Console]::WriteLine([Convert]::ToBase64String($buf.ToArray()))
        } finally { $buf.Dispose() }
    }
} finally { $s.Dispose() }
"""


class SapiWorker:
    """Single owner of a line-framed synthesizer. Reset on any lost response."""
    def __init__(self):
        self.process = None
        self.lock = asyncio.Lock()

    async def close(self):
        proc, self.process = self.process, None
        if proc and proc.returncode is None:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), .25)
            except TimeoutError:
                proc.kill()
                await asyncio.wait_for(proc.wait(), 1)

    async def _exchange(self, text):
        if not self.process or self.process.returncode is not None:
            self.process = await asyncio.create_subprocess_exec(
                "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _SAPI_SCRIPT,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, limit=16 << 20,
                creationflags=subprocess.CREATE_NO_WINDOW)
        proc = self.process
        proc.stdin.write(base64.b64encode(text.encode()) + b"\n")
        await proc.stdin.drain()
        line = await proc.stdout.readline()
        if not line.strip():
            raise BrokenPipeError("SAPI worker exited")
        return base64.b64decode(line.strip(), validate=True)

    async def synthesize(self, text):
        try:
            async with asyncio.timeout(9):
                async with self.lock:
                    for attempt in range(2):
                        try:
                            return await self._exchange(text)
                        except asyncio.CancelledError:
                            await self.close()
                            raise
                        except (OSError, ValueError):
                            await self.close()
                            if attempt:
                                raise
        except TimeoutError as exc:
            raise subprocess.TimeoutExpired("SAPI", 9) from exc


sapi = SapiWorker()


async def _synthesize_pcm_24k_sapi(text: str) -> bytes:
    return await sapi.synthesize(text)


async def _synthesize_pcm_24k(text: str, voice: str) -> bytes:
    backend = os.environ.get("SKYDIVE_TTS_BACKEND", "sapi").lower()
    if backend == "edge":
        try:
            import edge_tts

            mp3_buf = bytearray()
            communicate = edge_tts.Communicate(text=text, voice=voice, rate=DEFAULT_TTS_RATE)
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    mp3_buf.extend(chunk["data"])
            if mp3_buf:
                def _convert(data: bytes) -> bytes:
                    proc = subprocess.run(
                        [
                            "ffmpeg", "-hide_banner", "-loglevel", "error",
                            "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le",
                            "-ac", "1", "-ar", "24000", "pipe:1",
                        ],
                        input=data, capture_output=True, check=True, timeout=9,
                    )
                    return proc.stdout

                return await asyncio.to_thread(_convert, bytes(mp3_buf))
        except Exception:
            pass
    return await _synthesize_pcm_24k_sapi(text)


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest, request: Request = None):
    text = (req.input or "").strip()
    if not text:
        return Response(content=b"", media_type="application/octet-stream")
    voice = req.voice or DEFAULT_TTS_VOICE
    if voice.lower() == "zh-cn":
        voice = "zh-CN-XiaoxiaoNeural"
    if not voice.startswith("zh-") and not voice.startswith("en-"):
        voice = DEFAULT_TTS_VOICE
    task = asyncio.create_task(_synthesize_pcm_24k(text, voice))
    try:
        # ASGI does not cancel handlers automatically when a barge-in closes HTTP.
        while request is not None and not task.done():
            done, _ = await asyncio.wait([task], timeout=.04)
            if not done and await request.is_disconnected():
                return Response(status_code=204)
        pcm_bytes = await task
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    return Response(content=pcm_bytes, media_type="application/octet-stream")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
