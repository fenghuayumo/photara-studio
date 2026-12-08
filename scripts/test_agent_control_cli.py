"""Exercise the native CLI against a deterministic local RPC fixture."""
import json
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CLI = sys.argv.pop(1)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(request)
        result = self.server.respond(request)
        body = json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class CliContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.server.requests = []

    def run_cli(self, args, respond):
        self.server.respond = respond
        process = subprocess.run(
            [CLI, '--url', f'http://127.0.0.1:{self.server.server_port}',
             '--token', 'fixture', '--json', *args],
            capture_output=True, text=True, encoding='utf-8', timeout=10)
        return process.returncode, json.loads(process.stdout)

    def test_terminal_states(self):
        for status, exit_code, expected in [('succeeded', 0, 0), ('failed', 1, 2), ('cancelled', 0, 2)]:
            with self.subTest(status=status):
                code, body = self.run_cli(['job', 'wait', '--op', 'op_7'], lambda _: {
                    'ok': True, 'job': {'op_id': 'op_7', 'running': False,
                    'status': status, 'exit_code': exit_code}})
                self.assertEqual(code, expected)
                self.assertEqual(body['status'], status)
                self.assertEqual(self.server.requests[-1]['params'], {'op_id': 'op_7'})

    def test_timeout_is_nonzero(self):
        code, body = self.run_cli(['job', 'wait', '--op', 'op_8', '--timeout', '1'],
            lambda _: {'ok': True, 'job': {'op_id': 'op_8', 'running': True}})
        self.assertEqual(code, 5)
        self.assertTrue(body['timed_out'])

    def test_wait_binds_first_observed_operation(self):
        def respond(request):
            if len(self.server.requests) == 1:
                return {'ok': True, 'job': {'op_id': 'op_9', 'running': True}}
            self.assertEqual(request['params'], {'op_id': 'op_9'})
            return {'ok': True, 'job': {'op_id': 'op_9', 'running': False, 'status': 'succeeded', 'exit_code': 0}}
        code, body = self.run_cli(['job', 'wait'], respond)
        self.assertEqual(code, 0)
        self.assertEqual(body['op_id'], 'op_9')

    def test_status_filters_operation(self):
        code, _ = self.run_cli(['job', 'status', '--op', 'op_10'],
            lambda _: {'ok': True, 'job': {'op_id': 'op_10'}})
        self.assertEqual(code, 0)
        self.assertEqual(self.server.requests[-1]['params'], {'op_id': 'op_10'})

    def test_previous_export_failure_does_not_fail_training_wait(self):
        code, _ = self.run_cli(['job', 'wait', '--op', 'new_train'], lambda _: {
            'ok': True, 'job': {'op_id': 'new_train', 'running': False,
                'status': 'succeeded', 'exit_code': 0,
                'splat_export': {'running': False, 'error': 'old export failure'}}})
        self.assertEqual(code, 0)

    def test_wait_for_background_export(self):
        for error, expected in [('', 0), ('Cannot write export', 2)]:
            with self.subTest(error=error):
                self.server.requests = []
                def respond(request):
                    self.assertEqual(request['params'], {})
                    running = len(self.server.requests) == 1
                    return {'ok': True, 'job': {'op_id': 'old_training', 'running': False,
                        'status': 'idle', 'exit_code': None,
                        'splat_export': {'running': running, 'error': '' if running else error}}}
                code, body = self.run_cli(['job', 'wait'], respond)
                self.assertEqual(code, expected)
                self.assertGreaterEqual(len(self.server.requests), 2)
                self.assertFalse(body['splat_export']['running'])

    def test_unknown_operation(self):
        code, body = self.run_cli(['job', 'wait', '--op', 'missing'], lambda _: {
            'ok': False, 'error': {'code': 'NOT_FOUND', 'message': 'Unknown operation'}})
        self.assertEqual(code, 2)
        self.assertEqual(body['error']['code'], 'NOT_FOUND')

    def test_mutation_arguments(self):
        cases = [
            (['--request-id', 'save-1', 'project', 'save', 'C:/temp/demo.ascan', '--overwrite'],
             'studio.project.save', {'path': 'C:/temp/demo.ascan', 'overwrite': True}),
            (['view', 'set', 'yaw=1', 'target=[1,2,3]'],
             'studio.view.patch', {'patch': {'yaw': 1, 'target': [1, 2, 3]}}),
            (['export', 'model', '--out', 'C:/temp/model.ply', '--sh-degree', '0'],
             'studio.export.model', {'path': 'C:/temp/model.ply', 'sh_degree': 0}),
            (['project', 'set-source', 'C:/temp/images', '--discard-unsaved'],
             'studio.project.set_source', {'path': 'C:/temp/images', 'discard_unsaved': True}),
            (['project', 'set-dataset', 'C:/temp/dataset', '--discard-unsaved'],
             'studio.project.set_dataset', {'path': 'C:/temp/dataset', 'discard_unsaved': True}),
            (['quit', '--no-wait', '--force'],
             'studio.app.quit', {'force': True}),
            (['capture', '--out', 'C:/temp/preview.png', '--overwrite'],
             'studio.view.capture', {'path': 'C:/temp/preview.png', 'max_long_edge': 0, 'overwrite': True}),
        ]
        for args, method, params in cases:
            with self.subTest(method=method):
                code, _ = self.run_cli(args, lambda _: {'ok': True})
                self.assertEqual(code, 0)
                request = self.server.requests[-1]
                self.assertEqual(request['method'], method)
                self.assertEqual(request['params'], params)
                if '--request-id' in args:
                    self.assertEqual(request['request_id'], 'save-1')

    def test_if_revision_forwarding(self):
        code, _ = self.run_cli(
            ['--if-revision', '7', 'params', 'set', 'iterations=100'],
            lambda _: {'ok': True, 'changed': ['iterations']})
        self.assertEqual(code, 0)
        request = self.server.requests[-1]
        self.assertEqual(request['method'], 'studio.params.patch')
        self.assertEqual(request['if_revision'], 7)

    def test_invalid_global_integer_options_fail_fast(self):
        for bad_args in (
            ['--json', '--if-revision', 'abc', 'params', 'set', 'iterations=10'],
            ['--json', '--if-revision', '-1', 'params', 'set', 'iterations=10'],
            ['--json', '--pid', '0', 'doctor'],
            ['--json', '--pid', 'notanumber', 'doctor'],
        ):
            with self.subTest(args=bad_args):
                proc = subprocess.run(
                    [CLI, *bad_args],
                    capture_output=True, text=True, encoding='utf-8', timeout=10)
                self.assertEqual(proc.returncode, 4)
                body = json.loads(proc.stdout)
                self.assertFalse(body['ok'])
                self.assertEqual(body['error']['code'], 'INVALID_REQUEST')

    def test_quoted_string_values_preserve_string_type(self):
        code, _ = self.run_cli(
            ['params', 'set', 'sam_text="true"', 'sam_negative_text="123"', 'strategy=igs'],
            lambda _: {'ok': True, 'changed': ['sam_text', 'sam_negative_text', 'strategy']})
        self.assertEqual(code, 0)
        patch_obj = self.server.requests[-1]['params']['patch']
        self.assertEqual(patch_obj['sam_text'], 'true')
        self.assertIsInstance(patch_obj['sam_text'], str)
        self.assertEqual(patch_obj['sam_negative_text'], '123')
        self.assertIsInstance(patch_obj['sam_negative_text'], str)
        self.assertEqual(patch_obj['strategy'], 'igs')

    def test_describe_offline(self):
        process = subprocess.run(
            [CLI, '--json', 'describe'],
            capture_output=True, text=True, encoding='utf-8', timeout=10)
        self.assertEqual(process.returncode, 0)
        body = json.loads(process.stdout)
        self.assertTrue(body['ok'])
        names = {item['command'] for item in body['commands']}
        for required in ('describe', 'instances', 'launch', 'quit', 'job start', 'export model'):
            self.assertIn(required, names)

    def test_instances_list_and_prune_without_leaking_token(self):
        import os
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / '999999.json'
            stale.write_text(json.dumps({
                'pid': 999999,
                'session_id': 'stale-session',
                'url': 'http://127.0.0.1:1',
                'token': 'super-secret-token',
                'version': '0.9.1',
                'started_at_ms': 1,
            }), encoding='utf-8')
            env = dict(os.environ, PHOTARA_CONTROL_DIR=tmp)
            listed = subprocess.run(
                [CLI, '--json', 'instances'],
                env=env, capture_output=True, text=True, encoding='utf-8', timeout=10)
            self.assertEqual(listed.returncode, 0)
            self.assertNotIn('super-secret-token', listed.stdout)
            body = json.loads(listed.stdout)
            self.assertEqual(body['count'], 1)
            self.assertEqual(body['reachable_count'], 0)
            self.assertFalse(body['instances'][0]['reachable'])

            pruned = subprocess.run(
                [CLI, '--json', 'instances', '--prune'],
                env=env, capture_output=True, text=True, encoding='utf-8', timeout=10)
            self.assertEqual(pruned.returncode, 0)
            pruned_body = json.loads(pruned.stdout)
            self.assertEqual(len(pruned_body['pruned']), 1)
            self.assertFalse(stale.exists())

    def test_json_errors_for_discovery_and_usage(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PHOTARA_CONTROL_DIR=tmp)
            env.pop('PHOTARA_STUDIO_PID', None)
            missing = subprocess.run(
                [CLI, '--json', 'doctor'],
                env=env, capture_output=True, text=True, encoding='utf-8', timeout=10)
            self.assertEqual(missing.returncode, 3)
            body = json.loads(missing.stdout)
            self.assertFalse(body['ok'])
            self.assertEqual(body['error']['code'], 'CONNECTION')

            bad = subprocess.run(
                [CLI, '--json', 'unknown-subcommand'],
                env=env, capture_output=True, text=True, encoding='utf-8', timeout=10)
            self.assertEqual(bad.returncode, 4)
            bad_body = json.loads(bad.stdout)
            self.assertFalse(bad_body['ok'])
            self.assertEqual(bad_body['error']['code'], 'INVALID_REQUEST')

    def test_params_get_filter(self):
        state_resp = lambda _: {'ok': True, 'settings': {'iterations': 30000, 'sh_degree': 3}}
        code, body = self.run_cli(['params', 'get', 'iterations'], state_resp)
        self.assertEqual(code, 0)
        self.assertEqual(body, {'iterations': 30000})

        code, err = self.run_cli(['params', 'get', 'missing_key'], state_resp)
        self.assertEqual(code, 2)
        self.assertEqual(err['error']['code'], 'INVALID_REQUEST')

    def test_job_start_with_wait(self):
        def respond(request):
            if request['method'] == 'studio.job.start':
                return {'ok': True, 'op_id': 'op_42', 'stage': 'align'}
            self.assertEqual(request['method'], 'studio.job.status')
            self.assertEqual(request['params'], {'op_id': 'op_42'})
            running = len(self.server.requests) == 2
            return {'ok': True, 'job': {
                'op_id': 'op_42', 'running': running,
                'status': 'running' if running else 'succeeded',
                'exit_code': None if running else 0}}
        code, body = self.run_cli(['job', 'start', 'align', '--wait', '--timeout', '10'], respond)
        self.assertEqual(code, 0)
        self.assertEqual(body['op_id'], 'op_42')
        self.assertEqual(body['status'], 'succeeded')

    def test_export_model_with_wait(self):
        def respond(request):
            if request['method'] == 'studio.export.model':
                return {'ok': True, 'path': 'C:/temp/model.ply', 'format': 'ply', 'completed': False}
            self.assertEqual(request['method'], 'studio.job.status')
            running = len(self.server.requests) == 2
            return {'ok': True, 'job': {
                'running': False, 'splat_export': {'running': running, 'error': ''}}}
        code, body = self.run_cli(
            ['export', 'model', '--out', 'C:/temp/model.ply', '--wait', '--timeout', '10'], respond)
        self.assertEqual(code, 0)
        self.assertTrue(body['completed'])


if __name__ == '__main__':
    unittest.main()
