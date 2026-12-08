"""CLI transport shared by recipes and the optional MCP bridge."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import uuid


def _resolve_default_ctl() -> str:
    env_ctl = os.environ.get('PHOTARA_CTL')
    if env_ctl:
        return env_ctl
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / 'build' / 'photara' / 'Release' / 'photara-ctl.exe',
        repo_root / 'build' / 'photara' / 'Release' / 'photara-ctl',
        repo_root / 'build' / 'photara' / 'photara-ctl',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which('photara-ctl') or shutil.which('photara-ctl.exe')
    return found or 'photara-ctl'


class StudioClient:
    def __init__(self, executable=None, pid=None, client_name='photara-mcp'):
        self.executable = str(executable) if executable else _resolve_default_ctl()
        env_pid = os.environ.get('PHOTARA_STUDIO_PID')
        self.pid = str(pid) if pid is not None else (env_pid or None)
        self._pinned_dynamically = False
        self.client_name = client_name

    def pin_pid(self, pid, *, dynamic: bool = False) -> None:
        self.pid = str(pid) if pid is not None else None
        self._pinned_dynamically = bool(dynamic and self.pid is not None)

    def clear_dynamic_pid(self) -> None:
        if self._pinned_dynamically:
            self.pid = None
            self._pinned_dynamically = False

    async def call(
        self,
        *arguments,
        mutation: bool = False,
        request_id: str | None = None,
        if_revision: int | None = None,
        pid=None,
        include_pid: bool = True,
        timeout: int = 45,
    ) -> dict:
        command = [self.executable, '--json', '--client', self.client_name]
        effective_pid = str(pid) if pid is not None else (self.pid if include_pid else None)
        if effective_pid:
            command += ['--pid', effective_pid]
        effective_request_id = None
        if mutation:
            effective_request_id = request_id or uuid.uuid4().hex
            command += ['--request-id', effective_request_id]
        if if_revision is not None:
            command += ['--if-revision', str(if_revision)]

        process = await asyncio.create_subprocess_exec(
            *command,
            *map(str, arguments),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.CancelledError:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        except TimeoutError:
            if process.returncode is None:
                process.kill()
            await process.wait()
            if effective_request_id:
                raise RuntimeError(json.dumps({
                    'ok': False,
                    'error': {
                        'code': 'TIMEOUT',
                        'message': 'CLI invocation timed out; retry with the same request_id to recover',
                        'details': {
                            'request_id': effective_request_id,
                            'client': self.client_name,
                            'pid': effective_pid,
                        },
                    },
                }, ensure_ascii=False)) from None
            raise

        try:
            result = json.loads(stdout.decode('utf-8'))
        except (ValueError, UnicodeError) as error:
            raise RuntimeError(
                f'CLI returned invalid JSON (exit {process.returncode}): '
                f'{stderr.decode("utf-8", errors="replace")}'
            ) from error

        if process.returncode not in (0, 5):
            if isinstance(result, dict) and effective_request_id:
                err = result.setdefault('error', {})
                if isinstance(err, dict):
                    details = err.setdefault('details', {})
                    if isinstance(details, dict):
                        details.setdefault('request_id', effective_request_id)
                        details.setdefault('client', self.client_name)
                        if effective_pid:
                            details.setdefault('pid', effective_pid)
            raise RuntimeError(json.dumps(result, ensure_ascii=False))
        return result

    async def wait(self, op_id: str, timeout: int = 30) -> dict:
        if not 1 <= timeout <= 30:
            raise ValueError('timeout must be in [1, 30] seconds')
        return await self.call(
            'job', 'wait', '--op', op_id, '--timeout', timeout,
            timeout=timeout + 15,
        )
