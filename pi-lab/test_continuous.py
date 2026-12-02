"""Verify world continuity and benchmark-independent instruction execution."""
import base64
import copy
import io
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import sys

import numpy as np
from PIL import Image
import imageio.v2 as imageio
import policy_worker as worker


class ContinuousWorldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        pixels = np.zeros((16, 16, 3), dtype=np.uint8)
        image = io.BytesIO()
        Image.fromarray(pixels).save(image, format='JPEG')
        self.frame = base64.b64encode(image.getvalue()).decode()
        self.world = {'step': 100, 'state_hash': 'state-100', 'world_id': 'world-one',
                      'success': True, 'task': 'original benchmark task', 'frame': self.frame,
                      'front': base64.b64encode(pixels.tobytes()).decode(),
                      'wrist': base64.b64encode(pixels.tobytes()).decode(), 'shape': [16,16,3],
                      'state': [0.0]*8,
                      'scene_config': {'scene': 'bowl', 'suite': 'libero_spatial', 'task_id': 2, 'initial_state': 0}}
        self.events, self.calls, self.writers = [], [], []
        self.command = {'mode': 'run', 'prompt': 'move the bowl'}
        self.stop_at = 115
        self.policy = Mock()
        self.policy.infer.return_value = {'actions': np.zeros((5,7))}
        package = types.ModuleType('openpi_client')
        package.image_tools = types.SimpleNamespace(convert_to_uint8=lambda x:x, resize_with_pad=lambda x,*_:x)
        self.patches = [patch.dict(sys.modules, {'openpi_client':package}),
                        patch.object(worker, 'read_control', lambda _:self.command),
                        patch.object(worker, 'call_sim', self.sim),
                        patch.object(worker, 'emit', self.emit),
                        patch.object(worker, 'Path', lambda value: Path(self.tmp.name) if value=='/cache/runs' else Path(value)),
                        patch.object(imageio, 'get_writer', self.writer)]
        for p in self.patches:
            p.start(); self.addCleanup(p.stop)

    def sim(self, path, data=None):
        self.calls.append(path)
        if path == '/snapshot': return copy.deepcopy(self.world)
        self.assertEqual(path, '/step', 'Instructions must never reset the world')
        self.world['step'] += len(data['actions'])
        self.world['state_hash'] = 'state-'+str(self.world['step'])
        return {**copy.deepcopy(self.world), 'frames':[self.frame]*len(data['actions'])}

    def emit(self, event):
        self.events.append(event)
        if event['type']=='world_state' and event['world_step']>=self.stop_at:
            self.command['mode']='end_attempt'

    def writer(self, path, **kwargs):
        writer = Mock()
        writer.close.side_effect=lambda: Path(path).write_bytes(b'v' * (600*1024))
        self.writers.append(writer)
        return writer

    def run_instruction(self, run_id):
        request = {'run_id':run_id, 'world_id':'world-one', 'prompt':self.command['prompt']}
        worker.run_attempt(request, 'unused', self.policy, worker.time.time()+60, 'session-one')
        return next(e for e in reversed(self.events) if e['type']=='complete')

    def test_goal_already_met_does_not_stop_motion(self):
        report = self.run_instruction('first')
        self.assertEqual(report['steps'],15)
        self.assertEqual(report['reason'],'stopped')
        self.assertTrue(report['benchmark_success'])
        self.assertEqual(self.policy.infer.call_count,3)
        self.assertEqual(self.writers[0].append_data.call_count,16)
        self.assertEqual(report['video_chunks'],2)
        self.assertTrue(all(len(e['data'])<=700000 for e in self.events if e['type']=='video_chunk'))

    def test_next_instruction_starts_at_exact_previous_world_state(self):
        first = self.run_instruction('first')
        self.command = {'mode':'run', 'prompt':'move the bowl back'}
        self.stop_at = 125
        second = self.run_instruction('second')
        self.assertEqual(first['end_state_hash'],second['start_state_hash'])
        self.assertEqual(first['world_end_step'],second['world_start_step'])
        self.assertEqual(second['steps'],10)
        self.assertEqual(first['world_id'],second['world_id'])
        self.assertNotIn('/reset',self.calls)

    def test_pause_and_instruction_update_preserve_world(self):
        self.command['mode']='pause'
        def resume(_):
            self.assertEqual(self.world['step'],100)
            self.command.update(mode='run',prompt='move the bowl back')
        with patch.object(worker.time,'sleep',resume):
            report=self.run_instruction('paused')
        self.assertTrue(any(e.get('phase')=='paused' for e in self.events))
        self.assertEqual(report['prompt_history'][-1]['prompt'],'move the bowl back')
        self.assertNotIn('/reset',self.calls)

    def test_stale_world_instruction_rejected(self):
        with self.assertRaisesRegex(ValueError,'scene changed'):
            worker.current_world({'world_id':'another-world'})
        self.assertEqual(self.calls,['/snapshot'])

if __name__=='__main__': unittest.main()
