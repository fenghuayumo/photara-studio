"""Launch an isolated Studio and verify its real control API.

Use --images (or PHOTARA_SMOKE_IMAGES) to additionally align, train, capture,
save and export a dataset. All outputs go into a temporary directory.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studio', type=Path, required=True)
    parser.add_argument('--ctl', type=Path, required=True)
    parser.add_argument('--images', type=Path, default=os.environ.get('PHOTARA_SMOKE_IMAGES'))
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--job-timeout', type=int, default=600)
    args = parser.parse_args()
    studio, ctl = args.studio.resolve(), args.ctl.resolve()
    with tempfile.TemporaryDirectory(prefix='photara_control_smoke_') as temporary:
        root = Path(temporary)
        discovery = root / 'control'
        env = dict(os.environ, APPDATA=str(root), XDG_CONFIG_HOME=str(root),
                   PHOTARA_CONTROL_DIR=str(discovery))
        env.pop('PHOTARA_STUDIO_PID', None)

        describe_reply = subprocess.run([str(ctl), '--json', 'describe'],
            env=env, capture_output=True, text=True, encoding='utf-8', timeout=15)
        assert describe_reply.returncode == 0, describe_reply.stderr
        assert json.loads(describe_reply.stdout)['ok'] is True

        launched_reply = subprocess.run([
            str(ctl), '--json', 'launch', '--studio', str(studio),
            '--allow-root', str(root), '--timeout', '30'
        ], env=env, capture_output=True, text=True, encoding='utf-8', timeout=45)
        if launched_reply.returncode != 0:
            raise RuntimeError(f'launch failed: exit={launched_reply.returncode} {launched_reply.stdout} {launched_reply.stderr}')
        launched = json.loads(launched_reply.stdout)
        studio_pid = launched['pid']
        assert launched['ok'] is True and launched['reused'] is False
        endpoint_file = discovery / f'{studio_pid}.json'
        assert endpoint_file.exists(), 'Studio discovery file missing after launch'
        endpoint = json.loads(endpoint_file.read_text(encoding='utf-8'))

        try:
            instances_reply = subprocess.run([str(ctl), '--json', 'instances'],
                env=env, capture_output=True, text=True, encoding='utf-8', timeout=15)
            assert instances_reply.returncode == 0
            instances = json.loads(instances_reply.stdout)
            assert instances['reachable_count'] == 1 and instances['instances'][0]['pid'] == studio_pid

            def cli(*arguments, codes=(0,)):
                reply = subprocess.run([str(ctl), '--pid', str(studio_pid), '--json', *arguments],
                    env=env, capture_output=True, text=True, encoding='utf-8', timeout=45)
                if reply.returncode not in codes:
                    raise RuntimeError(f'{arguments}: exit={reply.returncode} {reply.stdout} {reply.stderr}')
                return json.loads(reply.stdout)

            def rpc(payload, token=None):
                request = urllib.request.Request(endpoint['url'] + '/v1/rpc',
                    data=json.dumps(payload).encode(), headers={'Authorization': 'Bearer ' + (token or endpoint['token'])})
                with urllib.request.urlopen(request, timeout=10) as response:
                    return json.load(response)['result']

            cli('doctor')
            cli('schema')
            before = cli('params', 'get')['iterations']
            invalid = cli('params', 'set', 'iterations=17', 'strategy=invalid', codes=(2,))
            assert invalid['error']['code'] == 'INVALID_REQUEST'
            assert cli('params', 'get')['iterations'] == before, 'failed patch changed parameters'
            cli('--request-id', 'view-1', 'view', 'set', 'yaw=1', 'target=[1,2,3]')
            cli('view', 'set', 'yaw=2')
            cli('--request-id', 'view-1', 'view', 'set', 'yaw=1', 'target=[1,2,3]')
            assert cli('state')['view']['camera']['yaw'] == 2, 'retry executed again'
            try:
                rpc({'method': 'studio.ping'}, token='invalid')
                raise AssertionError('invalid token accepted')
            except urllib.error.HTTPError as error:
                assert error.code == 401
            try:
                rpc({'method': 'studio.ping', 'client': 42})
                raise AssertionError('invalid client accepted')
            except urllib.error.HTTPError as error:
                assert error.code == 400
            cli('doctor')  # Malformed requests must not kill the server thread.
            # Concurrent HTTP check: a stalled slow client must not block other requests.
            parsed_url = urllib.parse.urlparse(endpoint['url'])
            slow = socket.create_connection((parsed_url.hostname, parsed_url.port), timeout=5)
            try:
                slow.sendall(b'GET /v1/health HTTP/1.1\r\n')
                t0 = time.monotonic()
                cli('doctor')
                elapsed = time.monotonic() - t0
                assert elapsed < 3.0, f'Slow connection blocked doctor for {elapsed:.2f}s'
            finally:
                slow.close()
            # Optimistic concurrency guard via --if-revision.
            rev = cli('state')['revision']
            mismatch = cli('--if-revision', str(rev + 100), 'view', 'set', 'yaw=3', codes=(2,))
            assert mismatch['error']['code'] == 'REVISION_MISMATCH'
            assert cli('state')['view']['camera']['yaw'] == 2, 'mismatched if_revision modified view'
            # Event cursor fields include gap metadata.
            events = cli('events', '--since', '0')
            assert 'earliest_id' in events and 'truncated' in events and 'resync_required' in events
            unknown = cli('job', 'wait', '--op', 'missing', codes=(2,))
            assert unknown['error']['code'] == 'NOT_FOUND'
            dry_run = cli('job', 'start', 'export_sfm', '--dry-run', codes=(2,))
            assert dry_run['error']['code'] == 'PRECONDITION_FAILED'

            if args.images:
                cli('project', 'set-source', str(args.images.resolve()))
                cli('params', 'set', f'iterations={args.iterations}', 'preview_interval=1',
                    'sam_masks=false', 'ai_priors=false', 'build_mesh=false')
                for stage in ('align', 'train'):
                    operation = cli('job', 'start', stage)['op_id']
                    deadline = time.monotonic() + args.job_timeout
                    while True:
                        result = cli('job', 'wait', '--op', operation, '--timeout', '30', codes=(0, 5))
                        if not result.get('timed_out'):
                            assert result['status'] == 'succeeded', result
                            break
                        if time.monotonic() > deadline:
                            raise TimeoutError(f'{stage} exceeded the job timeout')
                deadline = time.monotonic() + 20
                while True:
                    capture = cli('capture', '--out', str(root / 'view.png'), codes=(0, 2))
                    if capture.get('ok'):
                        break
                    if time.monotonic() > deadline:
                        raise RuntimeError(f'No preview after training: {capture}')
                    time.sleep(.2)
                cli('project', 'save', str(root / 'result.ascan'))
                cli('export', 'model', '--out', str(root / 'result.ply'))
                assert (root / 'result.ply').stat().st_size > 0
                assert (root / 'result.ascan').stat().st_size > 0
            reused = subprocess.run([
                str(ctl), '--json', 'launch', '--reuse', '--studio', str(studio)
            ], env=env, capture_output=True, text=True, encoding='utf-8', timeout=15)
            assert reused.returncode == 0
            reused_body = json.loads(reused.stdout)
            assert reused_body['reused'] is True and reused_body['pid'] == studio_pid

            quit_reply = cli('quit', '--force', '--timeout', '15')
            assert quit_reply['ok'] is True and quit_reply['exited'] is True
            assert not endpoint_file.exists(), 'Discovery file remained after graceful quit'
            print('Studio live control smoke passed' + (' (launch/align/train/capture/save/export/quit)' if args.images else ' (launch/instances/protocol/parameters/retries/view/quit)'))
        finally:
            if endpoint_file.exists():
                subprocess.run([str(ctl), '--pid', str(studio_pid), '--json', 'quit', '--force', '--timeout', '10'],
                    env=env, capture_output=True, text=True, encoding='utf-8', timeout=20)
                if endpoint_file.exists():
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/PID', str(studio_pid), '/F'], capture_output=True)
                    else:
                        import signal
                        try:
                            os.kill(studio_pid, signal.SIGTERM)
                        except OSError:
                            pass


if __name__ == '__main__':
    main()
