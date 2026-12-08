import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from recipes import ReconstructionRecipe


class FakeClient:
    def __init__(self):
        self.state = {
            'session_id': 'one',
            'project': {'images': 'images', 'path': None, 'dirty': False},
            'artifacts': {'sparse': False, 'asfm': False},
            'actions': {'align': {'available': True}, 'train': {'available': False}},
            'job': {},
        }
        self.calls = []
        self.quality = 'passed'

    async def call(self, *args, **kwargs):
        self.calls.append(args)
        if args == ('state',):
            return deepcopy(self.state)
        if args[:2] == ('job', 'start'):
            return {'op_id': f'op_{args[2]}'}
        if args == ('quality',):
            return {'checks': [{'status': self.quality}]}
        return {'ok': True}

    async def wait(self, op_id, timeout):
        return {'status': 'succeeded'}


class RecipeTests(unittest.IsolatedAsyncioTestCase):
    async def test_order_and_quality_gate(self):
        for quality, final in [('passed', 'succeeded'), ('unknown', 'needs_review'), ('failed', 'needs_review')]:
            client = FakeClient()
            client.quality = quality
            recipe = ReconstructionRecipe(client)
            run = await recipe.start(20)
            for _ in range(3):
                run = await recipe.advance(run['run_id'])
            self.assertEqual(run['status'], final)
            self.assertEqual([c[2] for c in client.calls if c[:2] == ('job', 'start')], ['align', 'train'])

    async def test_dirty_state_change_does_not_interrupt_recipe(self):
        client = FakeClient()
        recipe = ReconstructionRecipe(client)
        run = await recipe.start(20)
        run = await recipe.advance(run['run_id'])
        self.assertEqual(run['status'], 'running')
        # Normal execution marks the project dirty; stable identity is unchanged.
        client.state['project']['dirty'] = True
        client.state['project']['cache'] = 'C:/temp/cache'
        run = await recipe.advance(run['run_id'])
        self.assertEqual(run['status'], 'running')
        run = await recipe.advance(run['run_id'])
        self.assertEqual(run['status'], 'succeeded')

    async def test_external_dataset_and_existing_alignment_skip_align(self):
        # External dataset branch
        client = FakeClient()
        client.state['project'] = {'dataset': 'D:/colmap/scene', 'images': None, 'path': None}
        recipe = ReconstructionRecipe(client)
        run = await recipe.start(50)
        self.assertEqual(run['steps'], ['train'])

        # Existing sparse alignment branch
        client2 = FakeClient()
        client2.state['artifacts']['sparse'] = True
        recipe2 = ReconstructionRecipe(client2)
        run2 = await recipe2.start(50, include_dense=True, include_texture=True)
        self.assertEqual(run2['steps'], ['train', 'dense', 'texture'])

    async def test_session_change_stops_plan(self):
        client = FakeClient()
        recipe = ReconstructionRecipe(client)
        run = await recipe.start()
        client.state['session_id'] = 'two'
        run = await recipe.advance(run['run_id'])
        self.assertEqual(run['status'], 'failed')
        self.assertFalse(any(c[:2] == ('job', 'start') for c in client.calls))

    async def test_duplicate_recipe_rejected(self):
        recipe = ReconstructionRecipe(FakeClient())
        await recipe.start()
        with self.assertRaises(RuntimeError):
            await recipe.start()

    async def test_cancel_stops_active_job_and_marks_cancelled(self):
        client = FakeClient()
        recipe = ReconstructionRecipe(client)
        run = await recipe.start(10)
        run = await recipe.advance(run['run_id'])
        self.assertEqual(run['status'], 'running')
        cancelled = await recipe.cancel(run['run_id'], stop_job=True)
        self.assertEqual(cancelled['status'], 'cancelled')
        self.assertIn(('job', 'stop'), client.calls)

    async def test_history_evicts_finished_runs(self):
        client = FakeClient()
        recipe = ReconstructionRecipe(client, max_history=2)
        for _ in range(3):
            run = await recipe.start(10)
            for _ in range(3):
                run = await recipe.advance(run['run_id'])
            self.assertEqual(run['status'], 'succeeded')
        self.assertEqual(recipe.status()['count'], 2)

    async def test_persistence_restores_runs_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / 'recipes.json'
            client = FakeClient()
            recipe1 = ReconstructionRecipe(client, state_path=state_file)
            run = await recipe1.start(15)
            run = await recipe1.advance(run['run_id'])
            self.assertEqual(run['status'], 'running')

            # Simulate MCP bridge restart reading the same state file.
            recipe2 = ReconstructionRecipe(client, state_path=state_file)
            restored = recipe2.status(run['run_id'])
            self.assertEqual(restored['op_id'], 'op_align')
            for _ in range(2):
                restored = await recipe2.advance(run['run_id'])
            self.assertEqual(restored['status'], 'succeeded')

    async def test_failed_wait_stops_plan(self):
        client = FakeClient()
        async def failed(*args, **kwargs):
            raise RuntimeError('training failed')
        client.wait = failed
        recipe = ReconstructionRecipe(client)
        run = await recipe.start()
        await recipe.advance(run['run_id'])
        self.assertEqual((await recipe.advance(run['run_id']))['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
