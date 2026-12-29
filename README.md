# Simple SkyDive (SkyDive Engine v2)

A local-first, full-duplex voice desktop AI agent inspired by Skydive, designed to run smoothly on consumer laptops (tested on RTX 5070 Laptop 8 GB VRAM / 16 GB RAM, 2560×1600 @ 1.5× DPI) and control both **local Windows desktops** and **remote headless-input Linux Wayland (CachyOS + Niri)** hosts.

## Key Capabilities

- **4-Layer Low-Latency Execution Funnel**
  - **L0 (< 5 ms hard preemption)**: Partial-ASR stop-words, physical `Esc`, or human mouse takeover immediately abort in-flight SSE streams, cancel local GPU inference, cut TTS, and halt input dispatch.
  - **L1 (< 20 ms zero-LLM local shortcuts & mid-speech speculative execution)**: Safe, reversible actions (`open_url`, `focus_app`, `taskmgr`, volume/mute, scroll) begin executing mid-speech during rolling partial ASR (`engine_v2/speculative.py`) and deduplicate cleanly on final transcript.
  - **L2 (Dual-Brain Streaming NDJSON Planner)**: Fast Vision Brain handles responsive 1–4 step GUI workflows; Deep Brain handles failure recovery, complex reasoning, and background SQLite FTS5 long-term memory distillation (`engine_v2/memory_engine.py`).
  - **L3 (Hot Visual KV-Cache Local Grounding)**: Local `SkyDuplex-Qwen3.5-4B` (`llama-server` Vulkan1, `--cache-ram 0`, `--ctx-checkpoints 3`, `--checkpoint-min-step 0`) grounds non-UIA visual targets with ~230 ms warmed same-frame latency.
- **Precision Windows Desktop Penetration**
  - Live Win32 UIA tree + dedicated COM worker `BrowserBridge` (`engine_v2/browser_bridge.py`) to read background/foreground Edge & Chrome URLs and exact clickable DOM pixel coordinates without requiring debug ports.
  - Pixel-centered Win32 input dispatch with fail-closed host-terminal self-preservation shield and Windows UIPI elevated-window detection (`blocked:target_elevated_uipi`).
- **Click-Through Paper-White Industrial HUD (`engine_v2/screen_overlay.py`)**
  - Upward-stacked streaming subtitles (up to 6 lines retained until the next user utterance), status pill, target ring, click pulse, virtual agent mouse cursor, and virtual keycap pill — all `WS_EX_TRANSPARENT | WS_DISABLED`, capture-excluded (`WDA_EXCLUDEFROMCAPTURE`), and zero GDI leaks.
- **Remote Linux Wayland (CachyOS + Niri) Control (`remote_linux/`)**
  - Authenticated SSH-tunneled agent (`niri_agent.py`) with `/dev/uinput` virtual keyboard/mouse, `grim`/Niri capture, portrait/rotated display adaptation, `--pointer-transform` axis calibration, and Wayland layer-shell HUD (`wayland_overlay.py`).

## Project Layout

```text
engine_v2/
  orchestrator.py       # Full-duplex turn engine, L0 preemption, multi-step loop
  supervisor.py         # Win32 Job-Object service supervisor (llama-server + audio)
  brain_router.py       # Dual-brain routing & process-local spending guards
  pdc_planner.py        # Cancellable streaming NDJSON planner & system prompts
  hot_vision.py         # Local SkyDuplex-4B visual grounding & QA client
  screen_broker.py      # 8fps DXGI/MSS capture, frame-diff gate, UIA & KV prewarm
  browser_bridge.py     # Foreground-bound browser UIA/CDP DOM extraction
  executor.py           # DPI-accurate Win32 PDC executor, self-shield & UIPI guard
  speculative.py        # Mid-speech speculative clause executor & deduplicator
  streaming_audio.py    # Real-time VAD, rolling partial ASR & barge-in bridge
  screen_overlay.py     # Native Win32 click-through stacked subtitle & HUD layers
  subtitles.py          # Incremental top-level say() stream parser
  memory_engine.py      # Background episode summarization & SQLite FTS5 memory
  safety_policy.py      # High-risk action confirmation gate
  remote_client.py      # Authenticated client for remote Niri Linux host
local_audio_server.py   # Local CPU SenseVoice-Small ASR + Edge/SAPI TTS FastAPI server
remote_linux/           # CachyOS + Niri remote agent, systemd unit, udev rules, HUD
tests/                  # 211 automated unit & regression tests
start_skydive_v2.ps1    # Windows launcher (-Execute, -Admin, -RemoteUrl, -NoMic, ...)
```

## Setup

### 1. Python Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Local Models & Binaries (Not Included in Repo)

Place the required local runtimes/weights in these gitignored folders:

- `bin/llama-vulkan/llama-server.exe` — Vulkan build of `llama.cpp` `llama-server`
- `models/skyduplex-qwen3.5-4b/SkyDuplex-Qwen3.5-4B-Q4_K_M.gguf` and `mmproj-F16.gguf`
- `models/sense-voice-small/` — `sherpa-onnx` SenseVoice-Small model files (`model.int8.onnx` or `model.onnx` + `tokens.txt`)
- `skyduplex-repo/` — clone of `approximatelabs/OpenSkydive` (used by `engine_v2/hot_vision.py` for `skydive.protocol.ir` & `tokens`)

### 3. Configuration

Copy `.env.example` to `.env.local` and configure your OpenAI-compatible planner endpoint(s) and API key(s):

```powershell
Copy-Item .env.example .env.local
```

## Usage

### Local Windows Control

```powershell
# Dry-run simulation (safe preview, no mouse/keyboard injection)
.\start_skydive_v2.ps1

# Live desktop control
.\start_skydive_v2.ps1 -Execute

# Live desktop control elevated as Administrator (required for UIPI-protected apps like Task Manager)
.\start_skydive_v2.ps1 -Execute -Admin

# Text-only mode (no microphone)
.\start_skydive_v2.ps1 -Execute -NoMic
```

### Remote CachyOS + Niri Control

See [remote_linux/README.md](remote_linux/README.md) for Linux installation (`install_cachyos_niri.sh --with-overlay`) and SSH tunnel setup, then launch from Windows:

```powershell
ssh -N -L 127.0.0.1:8790:127.0.0.1:8790 <user>@<linux-host>
.\start_skydive_v2.ps1 -RemoteUrl "http://127.0.0.1:8790" -RemoteToken "<token>" -Execute
```

## Testing

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:PYTHONPATH = "."
pytest tests -p no:cacheprovider -q
```

## License

MIT — see [LICENSE](LICENSE).
