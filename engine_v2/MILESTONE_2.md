# SkyDive v2 milestone 2 operator notes

Start with `start_skydive_v2.ps1`. Input stays in dry run until you supply `-Execute`. Use `-NoOverlay` to disable both Windows and remote HUD events. `-NoPrewarm` also disables idle visual summaries because they share the local vision prewarm worker.

## Memory and inference

- `/memory` prints the rolling brief, lessons, next-step predictions and up to four salient facts. `/memory clear` clears shared planner history and the stored episode, facts and search index. It invalidates outstanding summary results. A running turn can still commit new results.
- The working window holds at most four pairs and 1,800 characters. SQLite stores the episode and durable facts under `memory/long_term.db` in plaintext. Keep the database and its WAL files private. Clearing is a logical deletion.
- The configured Deep endpoint receives recent turns, action results, the previous brief and compact screen context for consolidation. Both planner tiers receive recalled context. The instruction asks the model to omit secrets from facts. It cannot guarantee redaction. Review stored facts before relying on them.
- With Fast configured, Deep defaults to high reasoning. `DEEP_BRAIN_REASONING_EFFORT` overrides the default. Set `DEEP_BRAIN_ESCALATE_MAX=1` only for an endpoint supporting max effort. Escalation applies to STUCK-ESCALATE or failure observations from round three onward. The background worker defers new Deep calls while the foreground turn runs. An already running request may finish later.
- With no Deep endpoint, or if its JSON response fails, the engine derives a brief locally. An immediate exit checkpoints unfinished work locally. Idle visual summaries share the 4B inference lock and are limited to one attempt per eight seconds on a changed, settled scene.

## Confirming actions

High-risk execution prompts expire after 30 seconds. Reply with `y` or `确认` to approve, or `n` or `取消` to reject. Focus must remain on the same target. On a local desktop, use voice if switching to the terminal would change focus. Escape cancels the turn. `-AutoConfirm` or `--auto-confirm` explicitly bypasses the prompt for the entire run. The classifier uses operation fields and goal text. An unlabeled coordinate alone cannot identify a destructive button.

## Remote Niri

Upgrade the agent and the client together, including `wayland_overlay.py`. The client expects `X-Capture-Seq` and `X-Captured-Ns` on JPEG responses. The timestamp uses the agent's monotonic clock. Use `GET /frame?after_seq=N` to request a capture begun after the request arrives with sequence greater than N. After an agent restart, reconnect the client to reset the sequence.

The [Niri IPC actions](https://docs.rs/niri-ipc/latest/niri_ipc/enum.Action.html) are exposed through the existing authenticated action endpoint. Example operation objects follow.

```json
{"op":"focus_workspace","workspace":2}
{"op":"focus_window","window_id":7}
{"op":"move_window_to_workspace","window_id":7,"workspace":"web"}
```

The remote HUD uses independent subtitle, status and target layers. Remote clicks and drags show a temporary ring at the target. Windows also displays a pulse and a drag line. The microphone uses a playback RMS envelope and 90 ms of sustained near-end energy during playback. It is an energy gate and can still miss quiet voices or admit unusually loud speaker echo.
