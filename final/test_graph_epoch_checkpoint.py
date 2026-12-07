"""Tiny real CPU resume regressions: no nationwide training or cloud access."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from final import test_graph_disk_safety as fixtures

TORCH_AVAILABLE = fixtures.TORCH_AVAILABLE


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required")
class GraphEpochCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.GraphDiskSafetyTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        fixtures.GraphDiskSafetyTests.tearDownClass.__func__(cls)

    def setUp(self):
        fixtures.GraphDiskSafetyTests.setUp(self)
        self.stack.enter_context(patch('final.runtime.code_fingerprint', return_value='test-runtime'))

    def fit(self, kind, folder, callback=None, validation=True, patience=5, **extra):
        return self.M.Runner(kind, device='cpu').fit(
            self.samples, self.samples if validation else None, 11, epochs=4, bs=3,
            patience=patience, checkpoint_dir=self.root / folder,
            checkpoint_context={'stage': 'tune'}, on_checkpoint=callback, **extra)

    def test_interrupted_epoch_resume_matches_continuous_model_optimizer_rng(self):
        from final.graph_checkpoint import load_checkpoint_file
        for kind in ('C', 'D'):
            with self.subTest(kind=kind):
                expected = self.fit(kind, kind + '_continuous')
                expected_prediction = expected.predict(self.samples)
                expected_rng = self.torch.get_rng_state().clone()
                expected_state = load_checkpoint_file(expected.checkpoint_path)
                calls = []
                def power_cut(path, meta):
                    calls.append(meta)
                    if meta['epoch'] == 2:
                        raise RuntimeError('simulated power cut after commit')
                with self.assertRaisesRegex(RuntimeError, 'power cut'):
                    self.fit(kind, kind + '_resume', power_cut)
                observed = []
                actual = self.fit(kind, kind + '_resume', lambda path, meta: observed.append(meta))
                np.testing.assert_array_equal(expected_prediction, actual.predict(self.samples))
                self.assertEqual(expected.epochs, actual.epochs)
                self.assertEqual(actual.completed_epochs, 4)
                self.assertTrue(observed[0]['restored'])
                self.assertEqual(observed[0]['epoch'], 2)
                self.assertEqual([m['epoch'] for m in observed], [2, 3, 4])
                self.assertTrue(self.torch.equal(expected_rng, self.torch.get_rng_state()))
                state = load_checkpoint_file(actual.checkpoint_path)
                self.assertEqual(state['rng']['generator'], expected_state['rng']['generator'])
                for key, value in expected.net.state_dict().items():
                    self.assertTrue(self.torch.equal(value, actual.net.state_dict()[key]), key)
                for key, item in expected_state['optimizer']['state'].items():
                    for name, value in item.items():
                        other = state['optimizer']['state'][key][name]
                        self.assertTrue(self.torch.equal(value, other) if self.torch.is_tensor(value) else value == other)

    def test_completed_snapshot_does_not_train_and_still_retries_backup(self):
        runner = self.fit('D', 'done')
        prediction = runner.predict(self.samples)
        def failed_backup(path, meta):
            self.assertTrue(meta['finished'])
            self.assertTrue(meta['restored'])
            raise RuntimeError('backup offline')
        with patch.object(self.M.Runner, 'batch', side_effect=AssertionError('must not train')):
            with self.assertRaisesRegex(RuntimeError, 'backup offline'):
                self.fit('D', 'done', failed_backup)
            restored = self.fit('D', 'done')
        np.testing.assert_array_equal(prediction, restored.predict(self.samples))

    def test_without_checkpoint_matches_checkpointed_uninterrupted_math(self):
        for kind in ('C','D'):
            with self.subTest(kind=kind):
                baseline = self.M.Runner(kind, device='cpu').fit(self.samples,self.samples,11,epochs=4,bs=3)
                pred = baseline.predict(self.samples)
                rng = self.torch.get_rng_state().clone()
                checkpointed = self.fit(kind, kind + '_math')
                np.testing.assert_array_equal(pred, checkpointed.predict(self.samples))
                self.assertTrue(self.torch.equal(rng,self.torch.get_rng_state()))

    def test_changed_labels_context_or_training_settings_use_new_namespace(self):
        original = self.fit('D','identity')
        values = self.samples['y'].copy()
        self.samples['y'][0,0] += 0.1
        modified = self.fit('D','identity')
        self.samples['y'] = values
        self.assertNotEqual(original.checkpoint_identity, modified.checkpoint_identity)
        different = self.M.Runner('D',device='cpu').fit(self.samples,self.samples,11,epochs=4,bs=2,
                                                      checkpoint_dir=self.root/'identity',checkpoint_context={'stage':'other'})
        self.assertNotEqual(original.checkpoint_identity,different.checkpoint_identity)

    def test_corrupted_latest_falls_back_to_previous_committed_epoch(self):
        from final.graph_checkpoint import EpochStore
        runner = self.fit('D','corruption')
        runner.checkpoint_path.write_bytes(b'incomplete')
        original_batch = self.M.Runner.batch
        calls=[]
        def record_batch(this,samples,idx,train):
            if train: calls.append(len(idx))
            return original_batch(this,samples,idx,train)
        with patch.object(self.M.Runner,'batch',record_batch):
            repaired = self.fit('D','corruption')
        self.assertEqual(sum(calls), len(self.samples['hour']))
        self.assertEqual(repaired.completed_epochs,4)
        records=list(repaired.checkpoint_path.parent.glob('epoch_*.json'))
        self.assertEqual(len(records),2)

    def test_missing_or_corrupt_commits_never_torch_load_unknown_bytes(self):
        from final.graph_checkpoint import EpochStore, load_checkpoint_file
        runner=self.fit('D','bad')
        for record in runner.checkpoint_path.parent.glob('epoch_*.json'):
            record.with_suffix('.pt').write_bytes(b'unknown')
        with patch.object(self.torch,'load',side_effect=AssertionError('unsafe load')):
            with self.assertRaisesRegex(ValueError,'No valid committed'):
                self.fit('D','bad')

    def test_early_stopping_state_and_inference_load_are_preserved(self):
        with patch.object(self.M.Runner,'score',return_value=1.0):
            def interrupt(path,meta):
                if meta['epoch']==2: raise RuntimeError('stop')
            with self.assertRaisesRegex(RuntimeError,'stop'):
                self.fit('D','early',interrupt,patience=2)
            result=self.fit('D','early',patience=2)
        self.assertEqual(result.completed_epochs,3)
        self.assertEqual(result.epochs,1)
        loaded=self.M.Runner.load_checkpoint(result.checkpoint_path,device='cpu')
        np.testing.assert_array_equal(result.predict(self.samples),loaded.predict(self.samples))

    def test_no_resume_starts_new_attempt_and_cannot_restore_old_finished_run(self):
        from final.graph_checkpoint import load_checkpoint_file
        previous = self.fit('D', 'fresh')
        old_path = previous.checkpoint_path
        def interrupt(path, meta):
            if meta['epoch'] == 1:
                raise RuntimeError('new attempt interrupted')
        with self.assertRaisesRegex(RuntimeError, 'new attempt'):
            self.fit('D', 'fresh', interrupt, resume=False)
        observed=[]
        result=self.fit('D','fresh',lambda path,meta:observed.append(meta))
        self.assertEqual(observed[0]['epoch'],1)
        self.assertFalse(observed[0]['finished'])
        self.assertTrue(old_path.exists())
        self.assertNotEqual(load_checkpoint_file(old_path)['attempt'],
                            load_checkpoint_file(result.checkpoint_path)['attempt'])

    def test_hardware_change_warns_but_restores_same_identity(self):
        from final import graph_checkpoint as G
        previous=self.fit('D','hardware')
        original=G.environment
        def changed(device):
            return dict(original(device), threads=999)
        with patch.object(G,'environment',side_effect=changed), self.assertWarnsRegex(RuntimeWarning,'different hardware'):
            resumed=self.fit('D','hardware')
        self.assertEqual(previous.checkpoint_identity,resumed.checkpoint_identity)
        self.assertEqual(previous.completed_epochs,resumed.completed_epochs)

    def test_inference_rejects_global_feature_order_changes(self):
        self.samples['gcols']=['weather_1','weather_2']
        result=self.fit('D','columns')
        loaded=self.M.Runner.load_checkpoint(result.checkpoint_path,device='cpu')
        other=dict(self.samples,gcols=['weather_2','weather_1'])
        with self.assertRaisesRegex(ValueError,'feature order'):
            loaded.predict(other)

    def test_atomic_failure_preserves_previous_epoch(self):
        from final import graph_checkpoint as G
        real_save=G.atomic_json
        calls=[]
        def cut(path,obj):
            if obj.get('epoch')==2 and Path(path).name.startswith('epoch_'):
                raise OSError('disk interruption')
            return real_save(path,obj)
        with patch.object(G,'atomic_json',side_effect=cut):
            with self.assertRaisesRegex(OSError,'disk interruption'):
                self.fit('D','atomic')
        restored=[]
        result=self.fit('D','atomic',lambda path,meta:restored.append(meta))
        self.assertEqual(restored[0]['epoch'],1)
        self.assertTrue(restored[0]['restored'])
        self.assertEqual(result.completed_epochs,4)


if __name__=='__main__':unittest.main()
