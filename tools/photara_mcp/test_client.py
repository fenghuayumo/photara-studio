import asyncio
import json
import unittest
from unittest.mock import patch
from client import StudioClient


class FakeProcess:
    def __init__(self, returncode, stdout_payload, stderr_text=''):
        self.returncode = returncode
        self._stdout = json.dumps(stdout_payload).encode('utf-8')
        self._stderr = stderr_text.encode('utf-8')
        self.killed = False

    async def communicate(self):
        return self._stdout, self._stderr

    def kill(self):
        self.killed = True

    async def wait(self):
        return self.returncode


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_mutation_error_preserves_request_id_and_if_revision(self):
        captured = []

        async def fake_exec(*cmd, **kwargs):
            captured.append(list(cmd))
            return FakeProcess(2, {
                'ok': False,
                'error': {'code': 'TIMEOUT', 'message': 'unknown outcome'},
            })

        client = StudioClient(executable='photara-ctl', pid='1234')
        with patch('asyncio.create_subprocess_exec', side_effect=fake_exec):
            with self.assertRaises(RuntimeError) as ctx:
                await client.call(
                    'params', 'set', 'iterations=100',
                    mutation=True, request_id='req-abc', if_revision=9,
                )

        cmd = captured[0]
        self.assertIn('--pid', cmd)
        self.assertIn('1234', cmd)
        self.assertIn('--request-id', cmd)
        self.assertIn('req-abc', cmd)
        self.assertIn('--if-revision', cmd)
        self.assertIn('9', cmd)

        err_payload = json.loads(str(ctx.exception))
        self.assertEqual(err_payload['error']['details']['request_id'], 'req-abc')
        self.assertEqual(err_payload['error']['details']['client'], 'photara-mcp')
        self.assertEqual(err_payload['error']['details']['pid'], '1234')

    async def test_offline_call_omits_pid(self):
        captured = []

        async def fake_exec(*cmd, **kwargs):
            captured.append(list(cmd))
            return FakeProcess(0, {'ok': True, 'instances': []})

        client = StudioClient(executable='photara-ctl', pid='5678')
        with patch('asyncio.create_subprocess_exec', side_effect=fake_exec):
            result = await client.call('instances', include_pid=False)
        self.assertTrue(result['ok'])
        self.assertNotIn('--pid', captured[0])

    async def test_cancelled_error_is_not_swallowed(self):
        proc = FakeProcess(None, {})

        async def cancel_comm():
            raise asyncio.CancelledError()

        proc.communicate = cancel_comm

        async def fake_exec(*cmd, **kwargs):
            return proc

        client = StudioClient(executable='photara-ctl', pid='1234')
        with patch('asyncio.create_subprocess_exec', side_effect=fake_exec):
            with self.assertRaises(asyncio.CancelledError):
                await client.call('params', 'set', 'iterations=10', mutation=True, request_id='req-c')
        self.assertTrue(proc.killed)

    async def test_dynamic_pid_clear(self):
        client = StudioClient(executable='photara-ctl')
        client.pin_pid(4321, dynamic=True)
        self.assertEqual(client.pid, '4321')
        client.clear_dynamic_pid()
        self.assertIsNone(client.pid)

        client.pin_pid(9999, dynamic=False)
        client.clear_dynamic_pid()
        self.assertEqual(client.pid, '9999')


if __name__ == '__main__':
    unittest.main()
