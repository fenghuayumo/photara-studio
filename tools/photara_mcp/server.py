"""Optional stdio MCP adapter. Business commands stay in Studio/photara-ctl."""
from __future__ import annotations

import asyncio
import json
import os
from mcp.server.fastmcp import FastMCP
from client import StudioClient
from recipes import ReconstructionRecipe

mcp = FastMCP('Photara Studio')
client = StudioClient()
recipe = ReconstructionRecipe(
    client,
    state_path=os.environ.get('PHOTARA_MCP_RECIPE_STATE') or None,
)
recipe_lock = asyncio.Lock()


def _looks_like_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _format_assignment(key: str, value) -> str:
    if isinstance(value, str):
        ambiguous = (
            value == ''
            or value in ('true', 'false', 'null')
            or value.startswith('[')
            or value.startswith('"')
            or value != value.strip()
            or _looks_like_number(value)
        )
        encoded = json.dumps(value, ensure_ascii=False) if ambiguous else value
        return f'{key}={encoded}'
    return f'{key}={json.dumps(value, separators=(",", ":"))}'


@mcp.tool()
async def studio_instances(prune: bool = False) -> dict:
    """List discovered Photara Studio instances and optionally prune stale files."""
    args = ['instances']
    if prune:
        args.append('--prune')
    return await client.call(*args, include_pid=False)


@mcp.tool()
async def studio_launch(
    studio_path: str = '',
    port: int = 0,
    allow_roots: list[str] | None = None,
    reuse: bool = True,
    open_path: str = '',
    source_path: str = '',
    dataset_path: str = '',
    discard_unsaved: bool = False,
    timeout: int = 30,
) -> dict:
    """Launch (or reuse) Photara Studio with agent control enabled, wait until ready, and pin its PID."""
    if not 0 <= port <= 65535:
        raise ValueError('port must be in [0, 65535]')
    if timeout < 1:
        raise ValueError('timeout must be >= 1')
    init_targets = [
        ('--open', open_path),
        ('--source', source_path),
        ('--dataset', dataset_path),
    ]
    provided_targets = [(flag, path) for flag, path in init_targets if path]
    if len(provided_targets) > 1:
        raise ValueError('Specify at most one of open_path, source_path, or dataset_path')

    args = ['launch', '--timeout', str(timeout)]
    if studio_path:
        args += ['--studio', studio_path]
    if port > 0:
        args += ['--port', str(port)]
    for root in allow_roots or []:
        if root:
            args += ['--allow-root', root]
    if reuse:
        args.append('--reuse')
    if provided_targets:
        flag, path = provided_targets[0]
        args += [flag, path]
    if discard_unsaved:
        args.append('--discard-unsaved')
    result = await client.call(*args, include_pid=False, timeout=timeout + 15)
    if isinstance(result, dict) and result.get('pid'):
        client.pin_pid(result['pid'], dynamic=True)
    return result


@mcp.tool()
async def studio_quit(force: bool = False, wait: bool = True, timeout: int = 15) -> dict:
    """Gracefully close the pinned Photara Studio instance."""
    if timeout < 1:
        raise ValueError('timeout must be >= 1')
    args = ['quit', '--timeout', str(timeout)]
    if force:
        args.append('--force')
    args.append('--wait' if wait else '--no-wait')
    result = await client.call(*args, mutation=True, timeout=timeout + 15)
    if isinstance(result, dict) and result.get('exited') is True:
        client.clear_dynamic_pid()
    return result


@mcp.tool()
async def studio_get_state() -> dict:
    """Read Studio state, capabilities, artifacts, actions, settings and task progress."""
    return await client.call('state')


@mcp.tool()
async def studio_get_schema() -> dict:
    """Return reconstruction parameter schema (names, types, bounds, defaults, enums)."""
    return await client.call('schema')


@mcp.tool()
async def studio_get_logs(limit: int = 200) -> dict:
    """Read recent Studio console log lines for diagnostics."""
    if not 1 <= limit <= 2000:
        raise ValueError('limit must be in [1, 2000]')
    return await client.call('inspect', 'logs', '--limit', str(limit))


@mcp.tool()
async def studio_project_open(
    path: str,
    discard_unsaved: bool = False,
    request_id: str = '',
    if_revision: int | None = None,
) -> dict:
    """Open an existing .ascan project or workspace directory."""
    args = ['project', 'open', path]
    if discard_unsaved:
        args.append('--discard-unsaved')
    return await client.call(
        *args, mutation=True, request_id=request_id or None, if_revision=if_revision
    )


@mcp.tool()
async def studio_project_set_source(
    path: str,
    discard_unsaved: bool = False,
    request_id: str = '',
    if_revision: int | None = None,
) -> dict:
    """Attach an image directory or video file as the reconstruction source."""
    args = ['project', 'set-source', path]
    if discard_unsaved:
        args.append('--discard-unsaved')
    return await client.call(
        *args, mutation=True, request_id=request_id or None, if_revision=if_revision
    )


@mcp.tool()
async def studio_project_set_dataset(
    path: str,
    discard_unsaved: bool = False,
    request_id: str = '',
    if_revision: int | None = None,
) -> dict:
    """Attach an external COLMAP, RealityCapture or OpenMVS dataset to train without SfM."""
    args = ['project', 'set-dataset', path]
    if discard_unsaved:
        args.append('--discard-unsaved')
    return await client.call(
        *args, mutation=True, request_id=request_id or None, if_revision=if_revision
    )


@mcp.tool()
async def studio_project_save(
    path: str = '',
    overwrite: bool = False,
    request_id: str = '',
    if_revision: int | None = None,
) -> dict:
    """Save the current project to an allowed .ascan path (omit path to update current project)."""
    args = ['project', 'save']
    if path:
        args.append(path)
    if overwrite:
        args.append('--overwrite')
    return await client.call(
        *args, mutation=True, request_id=request_id or None, if_revision=if_revision
    )


@mcp.tool()
async def studio_start_job(
    stage: str,
    dry_run: bool = False,
    request_id: str = '',
    if_revision: int | None = None,
) -> dict:
    """Start align/train/resume_training/dense/texture/export_sfm; return op_id."""
    if stage not in ('align', 'train', 'resume_training', 'dense', 'texture', 'export_sfm'):
        raise ValueError('Unsupported stage')
    args = ['job', 'start', stage]
    if dry_run:
        args.append('--dry-run')
    return await client.call(
        *args, mutation=not dry_run, request_id=request_id or None, if_revision=if_revision
    )


@mcp.tool()
async def studio_wait(op_id: str, timeout: int = 30) -> dict:
    """Bounded wait for this exact operation. Repeat if timed_out is true."""
    return await client.wait(op_id, timeout)


@mcp.tool()
async def studio_control_job(action: str, request_id: str = '') -> dict:
    """Pause/resume/stop the active task."""
    if action not in ('pause', 'resume', 'stop'):
        raise ValueError('Unsupported action')
    return await client.call('job', action, mutation=True, request_id=request_id or None)


@mcp.tool()
async def studio_patch_params(
    patch: dict,
    request_id: str = '',
    if_revision: int | None = None,
) -> dict:
    """Atomically validate and apply reconstruction parameters while idle."""
    if not patch:
        raise ValueError('patch must not be empty')
    assignments = [_format_assignment(k, v) for k, v in patch.items()]
    return await client.call(
        'params', 'set', *assignments,
        mutation=True, request_id=request_id or None, if_revision=if_revision,
    )


@mcp.tool()
async def studio_set_view(
    patch: dict,
    request_id: str = '',
    if_revision: int | None = None,
) -> dict:
    """Update viewport camera (target, yaw, pitch, distance, fov_degrees, ortho_height, projection, mode, channel, workspace)."""
    if not patch:
        raise ValueError('patch must not be empty')
    assignments = [_format_assignment(k, v) for k, v in patch.items()]
    return await client.call(
        'view', 'set', *assignments,
        mutation=True, request_id=request_id or None, if_revision=if_revision,
    )


@mcp.tool()
async def studio_capture(
    path: str,
    max_long_edge: int = 0,
    overwrite: bool = False,
    request_id: str = '',
) -> dict:
    """Capture the currently rendered preview to an allowed absolute PNG path."""
    if not 0 <= max_long_edge <= 8192:
        raise ValueError('max_long_edge must be in [0, 8192]')
    args = ['capture', '--out', path]
    if max_long_edge > 0:
        args += ['--max-long-edge', str(max_long_edge)]
    if overwrite:
        args.append('--overwrite')
    return await client.call(*args, mutation=True, request_id=request_id or None)


@mcp.tool()
async def studio_quality() -> dict:
    """Inspect loaded-scene alignment and latest training metrics; unknown is not passed."""
    return await client.call('quality')


@mcp.tool()
async def studio_edit(
    action: str,
    request_id: str = '',
    if_revision: int | None = None,
) -> dict:
    """Select all/clear/invert, delete_selected, undo or redo. Deletion is reversible."""
    return await client.call(
        'edit', action, mutation=True, request_id=request_id or None, if_revision=if_revision
    )


@mcp.tool()
async def studio_export(
    kind: str,
    path: str,
    format: str = 'ply',
    sh_degree: int = 3,
    include_texture: bool = False,
    overwrite: bool = False,
    wait: bool = False,
    timeout: int = 600,
    request_id: str = '',
) -> dict:
    """Export model or mesh to an allowed absolute path; overwrite requires explicit intent."""
    if kind not in ('model', 'mesh'):
        raise ValueError('kind must be model or mesh')
    if not 0 <= sh_degree <= 3:
        raise ValueError('sh_degree must be in [0, 3]')
    if timeout < 1:
        raise ValueError('timeout must be >= 1')
    args = ['export', kind, '--out', path, '--format', format]
    if kind == 'model':
        args += ['--sh-degree', str(sh_degree)]
        if wait:
            args += ['--wait', '--timeout', str(timeout)]
    elif include_texture:
        args.append('--include-texture')
    if overwrite:
        args.append('--overwrite')
    call_timeout = (timeout + 30) if (kind == 'model' and wait) else 60
    return await client.call(
        *args, mutation=True, request_id=request_id or None, timeout=call_timeout
    )


@mcp.tool()
async def studio_recipe_start(
    iterations: int = 30000,
    skip_align_if_ready: bool = True,
    include_dense: bool = False,
    include_texture: bool = False,
) -> dict:
    """Prepare a reconstruction plan for the selected input (auto-skipping align for external datasets or existing SfM); return run_id."""
    async with recipe_lock:
        return await recipe.start(
            iterations,
            skip_align_if_ready=skip_align_if_ready,
            include_dense=include_dense,
            include_texture=include_texture,
        )


@mcp.tool()
async def studio_recipe_advance(run_id: str) -> dict:
    """Start/observe one recipe step. Repeat until succeeded, failed, cancelled or needs_review."""
    async with recipe_lock:
        return await recipe.advance(run_id)


@mcp.tool()
async def studio_recipe_status(run_id: str = '') -> dict:
    """Inspect a specific recipe run or list all tracked runs."""
    async with recipe_lock:
        return recipe.status(run_id or None)


@mcp.tool()
async def studio_recipe_cancel(run_id: str, stop_job: bool = True) -> dict:
    """Cancel an active recipe run and optionally stop the running Studio job."""
    async with recipe_lock:
        return await recipe.cancel(run_id, stop_job=stop_job)


if __name__ == '__main__':
    mcp.run(transport='stdio')
