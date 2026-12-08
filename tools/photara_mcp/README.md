# Photara MCP Bridge

Stdio MCP server exposing Photara Studio's native control plane to MCP-compatible coding agents (**Codex CLI**, **Claude Code**, **Antigravity**, etc.).

Requires Python 3.10+ and the native `photara-ctl` built with Studio.
The bridge pins the official MCP SDK v1 compatibility line (`mcp>=1.28,<2`).
All business operations execute through `photara-ctl` and Studio's loopback control API.

## Setup

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r tools/photara_mcp/requirements.txt
```

Optional environment variables:

- `PHOTARA_CTL`: path to `photara-ctl` (auto-discovered from `build/photara/Release/photara-ctl(.exe)` or `PATH` if omitted)
- `PHOTARA_STUDIO_PID`: pin an already-running Studio PID (or call `studio_launch` to launch/reuse and auto-pin)
- `PHOTARA_MCP_RECIPE_STATE`: optional JSON file path to persist reconstruction recipe runs across bridge restarts

## Register with Codex CLI

```powershell
codex mcp add photara `
  --env PHOTARA_CTL=D:/ProgramCode/C++/photara-studio/build/photara/Release/photara-ctl.exe `
  -- D:/ProgramCode/C++/photara-studio/.venv/Scripts/python.exe `
     D:/ProgramCode/C++/photara-studio/tools/photara_mcp/server.py
```

## Generic MCP Client Configuration (JSON)

```json
{
  "mcpServers": {
    "photara": {
      "command": "D:/ProgramCode/C++/photara-studio/.venv/Scripts/python.exe",
      "args": ["D:/ProgramCode/C++/photara-studio/tools/photara_mcp/server.py"],
      "env": {
        "PHOTARA_CTL": "D:/ProgramCode/C++/photara-studio/build/photara/Release/photara-ctl.exe"
      }
    }
  }
}
```

Stdio is reserved exclusively for MCP protocol messages.

## Available Tools

| Category | Tools |
|---|---|
| Instance lifecycle | `studio_instances`, `studio_launch`, `studio_quit` |
| Inspection | `studio_get_state`, `studio_get_schema`, `studio_get_logs`, `studio_quality` |
| Project & inputs | `studio_project_open`, `studio_project_set_source`, `studio_project_set_dataset`, `studio_project_save` |
| Parameters & view | `studio_patch_params`, `studio_set_view`, `studio_capture` |
| Jobs & editing | `studio_start_job`, `studio_wait`, `studio_control_job`, `studio_edit`, `studio_export` |
| Recipes | `studio_recipe_start`, `studio_recipe_advance`, `studio_recipe_status`, `studio_recipe_cancel` |

Mutation tools accept optional `request_id` (for idempotent retries after a timeout — errors preserve `request_id` in `error.details`) and `if_revision` (for optimistic concurrency control).

## Recipes

- `studio_recipe_start` prepares a deterministic plan for the currently attached input. External datasets and scenes with existing sparse alignment automatically skip `align` when `skip_align_if_ready=True`, and optional `include_dense` / `include_texture` stages can be enabled.
- Call `studio_recipe_advance(run_id)` repeatedly until status is `succeeded`, `needs_review`, `failed`, or `cancelled`.
- Recipes track stable input identity (`path`, `images`, `dataset`), so normal dirty-state changes during alignment/training do not interrupt execution.
- Use `studio_recipe_status` to inspect runs and `studio_recipe_cancel` to stop an active plan.

## Verification

```powershell
python -m unittest discover -s tools/photara_mcp -p 'test_*.py' -v
```
