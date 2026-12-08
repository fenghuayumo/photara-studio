"""Deterministic, inspectable reconstruction plan with bounded step execution.

The host calls advance repeatedly. Each call starts or observes at most one job;
there is no background job lifecycle hidden in this Python process.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import uuid

TERMINAL_STATUSES = ('succeeded', 'failed', 'cancelled', 'needs_review')


def _normalize_path(value) -> str | None:
    if not value or not isinstance(value, str):
        return None
    return os.path.normcase(os.path.normpath(value))


def project_identity(project: dict | None) -> dict:
    """Extract stable input identity, ignoring volatile flags such as dirty."""
    project = project or {}
    return {
        'path': _normalize_path(project.get('path')),
        'images': _normalize_path(project.get('images')),
        'dataset': _normalize_path(project.get('dataset') or project.get('dataset_source')),
    }


def _should_skip_align(state: dict, skip_align_if_ready: bool) -> bool:
    if not skip_align_if_ready:
        return False
    project = state.get('project') or {}
    if project.get('dataset') or project.get('dataset_source'):
        return True
    artifacts = state.get('artifacts') or {}
    if artifacts.get('sparse') or artifacts.get('asfm'):
        return True
    actions = state.get('actions') or {}
    align_action = actions.get('align') or {}
    train_action = actions.get('train') or {}
    if train_action.get('available') and not align_action.get('available'):
        return True
    return False


class ReconstructionRecipe:
    def __init__(self, client, state_path: str | Path | None = None, max_history: int = 128):
        self.client = client
        self.state_path = Path(state_path) if state_path else None
        self.max_history = max(1, int(max_history))
        self.runs: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.state_path or not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding='utf-8'))
            if isinstance(data, dict) and isinstance(data.get('runs'), dict):
                self.runs = data['runs']
        except (OSError, ValueError):
            pass

    def _persist(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.state_path.with_suffix(self.state_path.suffix + '.tmp')
        temp_path.write_text(
            json.dumps({'runs': self.runs}, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )
        os.replace(temp_path, self.state_path)

    def _evict_finished_if_needed(self) -> None:
        while len(self.runs) >= self.max_history:
            victim = next(
                (rid for rid, r in self.runs.items() if r.get('status') in TERMINAL_STATUSES),
                None,
            )
            if victim is None:
                raise RuntimeError(
                    'Recipe history is full with active runs; finish or cancel an active recipe first'
                )
            del self.runs[victim]

    def status(self, run_id: str | None = None) -> dict:
        if run_id:
            if run_id not in self.runs:
                raise KeyError(f'Unknown recipe run_id: {run_id}')
            return dict(self.runs[run_id])
        return {
            'runs': [dict(run) for run in self.runs.values()],
            'count': len(self.runs),
        }

    async def start(
        self,
        iterations: int = 30000,
        *,
        skip_align_if_ready: bool = True,
        include_dense: bool = False,
        include_texture: bool = False,
    ) -> dict:
        if not 1 <= iterations <= 1000000:
            raise ValueError('iterations must be in [1, 1000000]')
        state = await self.client.call('state')
        job = state.get('job') or {}
        if job.get('running') or job.get('preparing'):
            raise RuntimeError('Studio is busy')
        if any(r['status'] in ('ready', 'running') for r in self.runs.values()):
            raise RuntimeError('A recipe is already active')
        self._evict_finished_if_needed()

        await self.client.call('params', 'set', f'iterations={iterations}', mutation=True)

        steps: list[str] = []
        if not _should_skip_align(state, skip_align_if_ready):
            steps.append('align')
        steps.append('train')
        if include_dense:
            steps.append('dense')
        if include_texture:
            steps.append('texture')

        run_id = uuid.uuid4().hex
        self.runs[run_id] = {
            'run_id': run_id,
            'session_id': state['session_id'],
            'project_identity': project_identity(state.get('project')),
            'steps': steps,
            'step': 0,
            'op_id': None,
            'status': 'ready',
        }
        self._persist()
        return dict(self.runs[run_id])

    async def cancel(self, run_id: str, *, stop_job: bool = True) -> dict:
        if run_id not in self.runs:
            raise KeyError(f'Unknown recipe run_id: {run_id}')
        run = self.runs[run_id]
        if run['status'] in TERMINAL_STATUSES:
            return dict(run)
        if stop_job and run.get('op_id'):
            try:
                await self.client.call('job', 'stop', mutation=True)
            except RuntimeError:
                pass
        run['status'] = 'cancelled'
        run['reason'] = 'Cancelled by caller'
        self._persist()
        return dict(run)

    async def advance(self, run_id: str) -> dict:
        if run_id not in self.runs:
            raise KeyError(f'Unknown recipe run_id: {run_id}')
        run = self.runs[run_id]
        if run['status'] in TERMINAL_STATUSES:
            return dict(run)

        state = await self.client.call('state')
        expected_identity = run.get('project_identity') or project_identity(run.get('project'))
        actual_identity = project_identity(state.get('project'))
        if state['session_id'] != run['session_id'] or actual_identity != expected_identity:
            run['status'] = 'failed'
            run['reason'] = 'Studio session or input changed'
            self._persist()
            return dict(run)

        if run['op_id']:
            try:
                result = await self.client.wait(run['op_id'], timeout=1)
            except RuntimeError as error:
                run['status'], run['reason'] = 'failed', str(error)
                self._persist()
                return dict(run)
            if result.get('timed_out'):
                return dict(run)
            if result.get('status') != 'succeeded':
                run['status'] = 'failed'
                run['reason'] = result.get('last_error') or f"Stage finished with status {result.get('status')}"
                self._persist()
                return dict(run)
            run['step'] += 1
            run['op_id'] = None

        if run['step'] == len(run['steps']):
            run['quality'] = await self.client.call('quality')
            statuses = [check['status'] for check in run['quality']['checks']]
            run['status'] = 'succeeded' if all(s == 'passed' for s in statuses) else 'needs_review'
        else:
            stage = run['steps'][run['step']]
            result = await self.client.call('job', 'start', stage, mutation=True)
            if result.get('completed') and not result.get('op_id'):
                run['step'] += 1
                run['op_id'] = None
                run['status'] = 'running'
            else:
                run['op_id'], run['status'] = result['op_id'], 'running'
        self._persist()
        return dict(run)
