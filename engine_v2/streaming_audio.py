"""260ms micro-slice streaming STT + instant L0 stop-word barge-in + interruptible PCM TTS."""

from __future__ import annotations

import asyncio
import io
from collections import deque
import queue
import re
import threading
import time
import wave
from typing import Callable, Optional

import httpx
import numpy as np


STOP_PARTIAL_RE = re.compile(
    r"(^|[，,。！!\s])(停|停下|停止|别动|别点了|取消|算了|不要动|stop|cancel|halt)[。！!.,，\s]*$",
    re.IGNORECASE,
)


class ClauseCursor:
    """Consume cumulative snapshots once, including repeated final snapshots."""
    def __init__(self):
        self.positions = {}

    def feed(self, generation, event):
        key = generation, event.stream_id
        start = self.positions.get(key, 0)
        if start < 0:
            return []
        clauses = []
        if not event.aborted:
            for i, ch in enumerate(event.text[start:], start+1):
                if ch in "。！？；，,!?;\n" or i-start >= (16 if start else 8):
                    clauses.append(event.text[start:i])
                    start = i
            if not event.streaming and start < len(event.text):
                clauses.append(event.text[start:])
        self.positions[key] = start if event.streaming and not event.aborted else -1
        if len(self.positions) > 128:
            self.positions.pop(next(iter(self.positions)))
        return [c for c in clauses if re.search(r"\w", c)]


class StablePrefix:
    def __init__(self):
        self.previous = self.prepared = ""

    def feed(self, text):
        from os.path import commonprefix
        if STOP_PARTIAL_RE.search(text) or re.search(r"不要|别|取消|算了|不用|停止|不对|never mind|don't", text, re.I):
            self.previous = self.prepared = ""
            return False
        prefix = commonprefix([self.previous, text]).strip()
        self.previous = text
        if self.prepared and prefix.startswith(self.prepared):
            return False
        useful = re.sub(r"^(?:嗯|啊|呃|那个|请|帮我|麻烦)+|[^\w]", "", prefix)
        if len(useful) < 2:
            return False
        self.prepared = prefix
        return True


class EchoReference:
    """20 ms playback RMS buckets plus a short acoustic and output-latency tail."""
    def __init__(self):
        self.reference = None
        self.near = 0
        self.coupling = .28

    def start(self, pcm):
        padded = np.pad(pcm, (0, -len(pcm) % 480))
        rms = np.sqrt(np.mean(padded.reshape(-1, 480)**2, axis=1))
        self.reference = time.monotonic(), rms
        self.near = 0

    def allow(self, rms, floor, samples):
        ref = self.reference
        if ref is not None:
            start, envelope = ref
            index = int((time.monotonic()-start)*50)
            window = envelope[max(0, index-9):index+2]
            if window.size:
                level = float(window.max())
                threshold = max(floor*1.5, level*self.coupling*1.65)
                if rms < threshold:
                    if level > .015:
                        self.coupling = min(.7, max(.2, .93*self.coupling+.07*rms/level))
                    self.near = 0
                    return False
                self.near += samples
                return self.near >= 1440
        return rms >= floor


class StreamingAudioBridge:
    """Continuous 16kHz mic capture with 260ms rolling partial SenseVoice ASR."""

    def __init__(
        self,
        audio_url: str,
        on_speech_start: Callable[[], None],
        on_partial: Callable[[str, int], None],
        on_emergency_stop: Callable[[str, int], None],
        on_final: Callable[[str, int], None],
        enable_tts: bool = True,
        rms_threshold: float = 0.014,
        silence_ms: int = 350,
        partial_interval_ms: int = 180,
        max_utterance_ms: int = 10000,
        on_confirmed=None,
        on_noise=None,
        on_asr_error=None,
    ) -> None:
        self.on_confirmed = on_confirmed
        self.on_noise = on_noise
        self.on_asr_error = on_asr_error
        self._last_asr_err_at = 0.0
        self.echo = EchoReference()
        self.on_play = None
        self._request = None
        self._pcm = queue.Queue()
        self.audio_url = audio_url.rstrip("/")
        self.on_speech_start = on_speech_start
        self.on_partial = on_partial
        self.on_emergency_stop = on_emergency_stop
        self.on_final = on_final
        self.enable_tts = enable_tts
        self.rms_threshold = rms_threshold
        self.silence_ms = silence_ms
        self.partial_interval_ms = partial_interval_ms
        self.max_samples = max(480, max_utterance_ms * 16)

        self._stop = threading.Event()
        self._audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=240)
        self._jobs = threading.Condition()
        self._finals = deque(maxlen=16)
        self._partials = deque(maxlen=1)
        self._speech = queue.Queue()
        self._tts_generation = 0
        self._client = httpx.Client(trust_env=False, timeout=httpx.Timeout(10.0, connect=2.0))
        self._tts_lock = threading.Lock()
        self._sd = None
        self._stream = None
        self._utt_seq = 0
        self._stopped_utt_seq = -1

    def start(self, mic=True) -> None:
        import sounddevice as sd

        self._sd = sd
        if self.enable_tts:
            threading.Thread(target=self._play_loop, name="tts-player", daemon=True).start()
            threading.Thread(target=self._tts_loop, name="tts-worker", daemon=True).start()
        if not mic:
            return
        threading.Thread(target=self._vad_loop, name="vad-slice", daemon=True).start()
        threading.Thread(target=self._stt_loop, name="stt-worker", daemon=True).start()

        def _cb(indata, frames, time_info, status) -> None:
            if self._stop.is_set():
                return
            try:
                self._audio_q.put_nowait(np.copy(indata[:, 0]).astype(np.float32))
            except queue.Full:
                pass

        self._stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            blocksize=480,  # 30ms frames
            callback=_cb,
        )
        self._stream.start()

    def stop(self) -> None:
        self._stop.set()
        self.stop_tts()
        self._speech.put(None)
        self._pcm.put(None)
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        self._client.close()

    def stop_tts(self):
        with self._tts_lock:
            self.echo.reference = None
            self._tts_generation += 1
            if self._request:
                loop, task = self._request
                loop.call_soon_threadsafe(task.cancel)
            if self._sd is not None:
                try:
                    self._sd.stop()
                except Exception:
                    pass

    def speak_async(self, text):
        with self._tts_lock:
            if self.enable_tts and text.strip() and not self._stop.is_set():
                self._speech.put((self._tts_generation, text.strip(), self.on_play))

    def _tts_loop(self):
        with asyncio.Runner() as runner:
            client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(10, connect=2))
            try:
                while not self._stop.is_set():
                    item = self._speech.get()
                    if item is None:
                        break
                    generation, text, callback = item
                    with self._tts_lock:
                        if generation != self._tts_generation or self._stop.is_set():
                            continue
                        loop = runner.get_loop()
                        task = loop.create_task(client.post(
                            f"{self.audio_url}/v1/audio/speech",
                            json={"input": text, "model": "sapi-local", "response_format": "pcm"}))
                        self._request = (loop, task)
                    try:
                        resp = loop.run_until_complete(task)
                        if resp.status_code == 200 and resp.content and generation == self._tts_generation:
                            self._pcm.put((generation, resp.content, callback))
                    except asyncio.CancelledError:
                        pass
                    except Exception as exc:
                        if not self._stop.is_set():
                            print(f"[TTS] {type(exc).__name__}", flush=True)
                    finally:
                        with self._tts_lock:
                            self._request = None
            finally:
                runner.run(client.aclose())

    def _play_loop(self):
        while not self._stop.is_set():
            item = self._pcm.get()
            if item is None:
                return
            generation, pcm, callback = item
            try:
                arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
                with self._tts_lock:
                    if generation != self._tts_generation or self._stop.is_set():
                        continue
                    self.echo.start(arr)
                    self._sd.play(arr, samplerate=24000, blocking=False)
                    if callback:
                        callback()
                self._sd.wait()
            except Exception as exc:
                if not self._stop.is_set():
                    print(f"[Playback] {type(exc).__name__}", flush=True)

    def _enqueue_latest(self, kind, audio, seq):
        with self._jobs:
            if kind == "final":
                self._partials.clear()
                self._finals.append((kind, audio, seq))
            else:
                self._partials.append((kind, audio, seq))
            self._jobs.notify()

    def _vad_loop(self):
        pre = deque(maxlen=min(10, max(1, self.max_samples // 480 - 1)))
        frames = []
        total = speech = silent = interval = 0
        while not self._stop.is_set():
            try:
                chunk = self._audio_q.get(timeout=.1)
            except queue.Empty:
                continue
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            loud = self.echo.allow(rms, self.rms_threshold, len(chunk))
            if not frames:
                if not loud:
                    pre.append(chunk)
                    continue
                # Include confirmed near-end samples already retained in pre-roll.
                confirmed = min(self.echo.near-len(chunk), sum(map(len, pre))) if self.echo.reference else 0
                self._utt_seq += 1
                frames = list(pre)
                pre.clear()
                total = sum(map(len, frames))
                speech = max(0, confirmed)
                silent = interval = 0
                self.on_speech_start()
                self.stop_tts()
            frames.append(chunk)
            total += len(chunk)
            if loud:
                threshold = min(2400, self.max_samples)
                if speech < threshold <= speech + len(chunk) and self.on_confirmed:
                    self.on_confirmed()
                speech += len(chunk)
                interval += len(chunk)
                silent = 0
            else:
                silent += len(chunk)
            if silent >= self.silence_ms*16 or total + 480 > self.max_samples:
                if speech >= min(2400, self.max_samples):
                    self._enqueue_latest("final", np.concatenate(frames), self._utt_seq)
                elif self.on_noise:
                    self.on_noise()
                frames = []
            elif speech >= 2400 and interval >= self.partial_interval_ms*16:
                interval = 0
                self._enqueue_latest("partial", np.concatenate(frames), self._utt_seq)

    def _transcribe_wav(self, audio: np.ndarray) -> tuple[str, int]:
        pcm16 = np.clip(audio * 32767.0, -32768.0, 32767.0).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm16.tobytes())
        resp = self._client.post(
            f"{self.audio_url}/v1/audio/transcriptions",
            files={"file": ("mic.wav", buf.getvalue(), "audio/wav")},
            data={"model": "sense-voice-small"},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"ASR HTTP {resp.status_code}")
        data = resp.json()
        return str(data.get("text") or "").strip(), int(data.get("asr_ms", 0))

    def _stt_loop(self) -> None:
        while not self._stop.is_set():
            with self._jobs:
                if not self._jobs.wait_for(lambda: self._finals or self._partials, timeout=.1):
                    continue
                kind, audio, seq = (self._finals or self._partials).popleft()
            if seq != self._utt_seq or self._stopped_utt_seq == seq:
                continue
            try:
                text, asr_ms = self._transcribe_wav(audio)
            except Exception as exc:
                now = time.monotonic()
                if seq == self._utt_seq and (kind == "final" or (now - self._last_asr_err_at) >= 3.0):
                    self._last_asr_err_at = now
                    msg = f"{type(exc).__name__}: {exc}"
                    print(f"\n[ASR ERROR] {msg}", flush=True)
                    if self.on_asr_error:
                        try:
                            self.on_asr_error(msg)
                        except Exception:
                            pass
                continue
            if not text and kind == "final" and seq == self._utt_seq and self.on_noise:
                self.on_noise()
            if not text or seq != self._utt_seq or self._stopped_utt_seq == seq:
                continue

            if STOP_PARTIAL_RE.search(text):
                self._stopped_utt_seq = seq
                self.on_emergency_stop(text, asr_ms)
            elif kind == "partial":
                # A slow partial may finish after endpointing. Keep emergency
                # stops above, but never start a speculative action over a final.
                with self._jobs:
                    if any(job[2] == seq for job in self._finals):
                        continue
                self.on_partial(text, asr_ms)
            else:
                self.on_final(text, asr_ms)
