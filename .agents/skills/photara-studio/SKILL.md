---
name: photara-studio
description: Drive Photara Studio from shell-based coding agents (Codex, dsh, Claude Code, scripts) using photara-ctl for 3D reconstruction, Gaussian Splatting training, meshing, texturing, preview capture, quality inspection, and model/mesh export.
---

# Driving Photara Studio with `photara-ctl`

Use `photara-ctl` with `--json` for every command so both successes and errors return structured JSON on stdout. Never parse discovery files directly or print bearer tokens.

## Locate `photara-ctl`

- Installed package (Windows): `<install-dir>/photara-ctl.exe` (next to `photara_studio.exe`). To find the path registered by Setup, read the default value under `HKCU:\Software\Microsoft\Windows\CurrentVersion\App Paths\photara-ctl.exe`, then check the same key under `HKLM:` if needed.
- Installed package (Linux): `<install-dir>/photara-ctl` (next to `photara_studio`, usually under `/opt/photara-studio` for the `.deb`)
- Installed package (macOS): `/Applications/Photara Studio.app/Contents/MacOS/photara-ctl` (adjust the app path if it was moved)
- Source build (Windows): `build/photara/Release/photara-ctl.exe`
- Source build (Linux/macOS): `build/photara/photara-ctl`

Use the quoted absolute path to the installed command when it is outside `PATH`. If the skill is linked into an agent's skill directory, follow the link to the package. From the bundled `photara-studio` skill directory, the command is at `../../photara-ctl.exe` on Windows, `../../photara-ctl` on Linux, and `../../../MacOS/photara-ctl` on macOS.

The packaged `photara-ctl launch` locates its companion Studio automatically. To select a different installation, pass `--studio <path>` or set `PHOTARA_STUDIO`.

## Discover Capabilities Offline

Before guessing flags or parameters, inspect the CLI contract:

```bash
photara-ctl --json describe
```

## Standard End-to-End Workflow

1. **Launch or reuse an instance** (allow your output root upfront so `save`, `capture`, and `export` are permitted):

```bash
photara-ctl --json launch --reuse --allow-root /abs/path/to/output
```

Record the returned `pid` and pin every subsequent command with `--pid <PID>` (or export `PHOTARA_STUDIO_PID=<PID>`).

2. **Inspect instances, state, and parameter schema**:

```bash
photara-ctl --json instances --prune
photara-ctl --json --pid <PID> state
photara-ctl --json --pid <PID> schema
photara-ctl --json --pid <PID> params get iterations strategy
```

3. **Attach input**:

- Image directory or video (runs SfM align):
  ```bash
  photara-ctl --json --pid <PID> project set-source /abs/path/to/images --discard-unsaved
  ```
- Existing COLMAP / RealityCapture / OpenMVS dataset (skips SfM align):
  ```bash
  photara-ctl --json --pid <PID> project set-dataset /abs/path/to/dataset --discard-unsaved
  ```
- Existing `.ascan` project:
  ```bash
  photara-ctl --json --pid <PID> project open /abs/path/to/scene.ascan --discard-unsaved
  ```

4. **Configure parameters atomically (while idle)**:

```bash
photara-ctl --json --pid <PID> params set iterations=30000 sh_degree=3
```

5. **Run stages and wait**:

Use `--wait` for single-command execution, or omit `--wait` and poll with `job wait --op <OP_ID>`. Exit code `5` means the wait timed out while the Studio job is still running—keep calling `job wait --op <OP_ID>` rather than starting a duplicate job.

```bash
photara-ctl --json --pid <PID> job start align --wait --timeout 600
photara-ctl --json --pid <PID> job start train --wait --timeout 1800
```

Supported stages: `align`, `train`, `resume_training`, `dense`, `texture`, `export_sfm`. Check `state.actions` or pass `--dry-run` before starting.

6. **Inspect quality, view, capture, save, and export**:

```bash
photara-ctl --json --pid <PID> quality
photara-ctl --json --pid <PID> capture --out /abs/path/to/output/preview.png --max-long-edge 1280
photara-ctl --json --pid <PID> project save /abs/path/to/output/scene.ascan --overwrite
photara-ctl --json --pid <PID> export model --out /abs/path/to/output/model.ply --format ply --sh-degree 3 --overwrite --wait
photara-ctl --json --pid <PID> export mesh --out /abs/path/to/output/mesh.glb --format glb --include-texture --overwrite
```

7. **Gracefully close Studio when finished**:

```bash
photara-ctl --json --pid <PID> quit
# Add --force to stop active tasks and discard unsaved changes.
```

## Exit Codes & Retry Discipline

| Code | Meaning |
|---|---|
| `0` | Success |
| `2` | Command rejected or Studio job failed/cancelled — inspect `error.code` / `last_error` and `inspect logs` |
| `3` | No reachable Studio instance or connection failure — run `instances --prune` or `launch` |
| `4` | Invalid CLI usage — check `describe --json` |
| `5` | Bounded wait timed out — the Studio task is still active; continue waiting with the same `op_id` |

For write retries after a `TIMEOUT` (HTTP 504), repeat the exact command with the same `--pid`, `--client`, and `--request-id` to recover the deduplicated result instead of re-running the mutation.
