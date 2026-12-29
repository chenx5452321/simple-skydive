# SkyDive v2 on CachyOS + Niri

Use a recent Niri **logged-in graphical session with one enabled output**.
An active display (or compositor-managed virtual output) is required. A physical
keyboard and mouse are unnecessary. This service cannot start a desktop from a
display manager or unlock a session for you. Keep SSH access for recovery.

## Install over SSH

Copy this directory to the Linux login user's home, then run as that user:

```sh
cd ~/remote_linux
bash install_cachyos_niri.sh
systemctl --user status skydive-niri
journalctl --user -u skydive-niri -n 30
```

The installer uses sudo for packages, uinput module loading and a udev
uaccess rule. Active local seat users get virtual input privileges. The
service runs unprivileged. It preserves an existing token file. If the session
was started manually, run these in the Niri environment on each login:

```sh
systemctl --user import-environment NIRI_SOCKET WAYLAND_DISPLAY
systemctl --user restart skydive-niri
```

For a machine without input devices use a Niri session managed by systemd
or put these commands in Niri startup via a script. Check that
`test -w /dev/uinput` succeeds and `niri msg -j outputs` reports one enabled
output. Log out and back in if the ACL has not been applied. Do not run as root.

## Connect from Windows PowerShell

In one terminal keep the tunnel open. Substitute the SSH destination.

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8790:127.0.0.1:8790 user@host
```

In another terminal at the project root, load the generated secret directly
from the authenticated SSH connection without printing it.

```powershell
$line = ssh user@host 'cat ~/.config/skydive/remote.env' | Where-Object { $_ -match '^SKYDIVE_REMOTE_TOKEN=' } | Select-Object -First 1
if (!$line) { throw 'No remote token' }
$env:SKYDIVE_REMOTE_TOKEN = $line.Substring('SKYDIVE_REMOTE_TOKEN='.Length)
Remove-Variable line
.\start_skydive_v2.ps1 -RemoteUrl http://127.0.0.1:8790 -NoMic -NoTts
# After checking the Niri banner and /stats, type quit, then run with input enabled
.\start_skydive_v2.ps1 -RemoteUrl http://127.0.0.1:8790 -Execute
```

CLI parameters override environment variables, then project `.env.local`
(`SKYDIVE_REMOTE_URL`, `SKYDIVE_REMOTE_TOKEN`). Prefer the environment over
`-RemoteToken` or literal command-line credentials to avoid shell history. Without a URL in
any source the target is local Windows. Missing token or failed remote
preflight stops startup. No automatic fallback. Models, mic, Esc watcher
and speech remain on Windows. Window titles and user requests may reach
the configured external planner. Use `-NoBrain` for local-only inference.

The authenticated GET /health endpoint checks the session, IPC, capture and input descriptors. The agent accepts SKYDIVE_REMOTE_TOKEN or --token-file pointing to a raw secret file (mode 600).

The agent defaults to 127.0.0.1:8790. For manual operation export the token
and run `python niri_agent.py`. The optional `--host 0.0.0.0 --allow-remote-bind` exposes
unencrypted HTTP including credentials, screens and input. Use SSH or a
private encrypted network with firewall restrictions. A token holder can
control the entire session. Stop with `systemctl --user disable --now skydive-niri`.

## Behavior and checks

- Test a short scroll, open the browser, type Chinese in a blank field, then
  try Super+Left. Check local mouse movement leaves the remote turn running.
  Esc, a recognized stop word, or a new terminal command cancels the turn.
  Cancellation is cooperative. Already delivered events cannot be undone.
  The agent limits queued and running actions to seven seconds plus release
  cleanup. If cancellation cannot be confirmed, the client blocks further
  input. Check the session and restart the engine before resuming.
- Capture uses grim, then Niri screenshot-screen with a temporary PNG. The
  latter can overwrite the Linux clipboard. Optional persistent PipeWire
  capture needs python-gobject, gstreamer, gst-plugins-base, gst-plugin-pipewire
  and a previously authorized readable full-output stream. Set
  SKYDIVE_PIPEWIRE_NODE to its numeric node ID in remote.env and restart.
  The bridge does not create a portal session. Prefer grim for normal use.
- Unicode paste replaces the Linux clipboard. Known terminals use Ctrl+Shift+V.
  wtype is tried when wl-copy fails and requires compositor support.
  Launch uses installed executables in APPS. Install a browser, terminal and
  editor matching those aliases and set your preferred HTTP handler.
  Browser focus is heuristic when several browsers are open.
- Bearer-authenticated GET /state returns Niri windows, focus, workspaces
  and output. GET /frame returns JPEG with X-Screen-Width/Height and
  X-Logical-Width/Height. POST /action takes
  `{"id":"unique-id","action":{"op":"click","space":"0-1000","x":500,"y":500}}`.
  POST /cancel takes the same id. Coordinates default to physical pixels,
  also supporting logical, 0-1 and norm1000 (alias 0-1000) spaces, including drag endpoints.
  No arbitrary shell command endpoint is provided.


## Streaming subtitles

Subtitles follow the selected desktop by default. For Niri, install the
optional helper with `bash install_cachyos_niri.sh --with-overlay` from this
directory. It uses GTK3, PyGObject, Pycairo and gtk-layer-shell in a separate
process. Check `overlay.available` and `overlay.detail` in authenticated
`GET /health`. Missing dependencies disable only subtitles. The server
accepts `--no-overlay` to skip launching the helper.

Use `-NoOverlay` with the Windows launcher to suppress subtitles for either
target. Speech and input remain independent. Windows requests capture
exclusion. Niri captures may include the layer depending on the compositor.

Authenticated `POST /overlay` accepts a cumulative text update, for example
`{"action":"update","stream_id":"a","x":780,"y":160,"anchor":"auto","text":"你好","streaming":true}`.
Send the final snapshot with `streaming:false` to begin the reading interval,
or `{"action":"clear","stream_id":"a"}` to hide immediately. Position uses
0–1000 coordinates. The engine sends a session ID and increasing sequence
numbers so late updates cannot undo a clear.