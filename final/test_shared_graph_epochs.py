"""Shared stopping and reviewed old-code resume, without cloud or national fits."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from final import config as C, data as D, experiments as E, features as F, runtime as R
from final import shared_graph_epochs as S, resume_compat as RC


class SharedChoiceTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        for name, value in (("WORK", self.root / "work"), ("RESULTS", self.root / "results"), ("HORIZONS", (0, 3))):
            self.stack.enter_context(patch.object(C, name, value))
        self.stack.enter_context(patch.object(R, "code_fingerprint", return_value="b" * 64))
        self.manifest = dict(train_keys=["KR:A"], validation_keys=["KR:B"], excluded=["KR:B", "KR:T1", "KR:T2"],
                             train_years=[2021, 2022], validation_year=2023)
        self.context = dict(model="D", setting="nearest_k64", method="nearest", scheme="loso", scenario="loso",
                            horizons=(0, 3), quick=False, a_extended=False)
        self.cache = R.RunCache(self.context)
        self.model = dict(kind="D", graph="distance", hid=32, sigma_km=10., neighbor_dropout=.2,
                          window=48, horizons=[0, 3])
        self.choice = dict(epochs=7, internal_validation=self.manifest)

    def selector(self, **kwargs):
        return S.SharedGraphEpochSelection(kwargs.pop("cache", self.cache), kwargs.pop("manifest", self.manifest),
                                           kwargs.pop("model", self.model), kwargs.pop("seed", 11), (0, 3), **kwargs)

    def test_record_roundtrip_checksum_and_no_resume(self):
        a = self.selector()
        self.assertTrue(a.save(self.choice, {"kind": "test"}))
        self.assertEqual(self.selector().load(), self.choice)
        self.assertIsNone(self.selector(resume=False).load())
        data = json.loads(a.path.read_text()); data["selection"]["epochs"] = 9
        a.path.write_text(json.dumps(data))
        self.assertIsNone(self.selector().load())

    def test_seed_model_k_wind_parameters_and_manifest_are_separate(self):
        a = self.selector(); a.save(self.choice, {})
        different = [self.selector(seed=12), self.selector(model=dict(self.model, kind="C")),
                     self.selector(model=dict(self.model, window=24)),
                     self.selector(manifest=dict(self.manifest, train_keys=["KR:OTHER"]))]
        for setting in ("nearest_k32", "wind_k64"):
            cache = R.RunCache(dict(self.context, setting=setting, method=setting.split('_')[0]))
            different.append(self.selector(cache=cache))
        with patch.object(C, "WIND_LAMBDA", C.WIND_LAMBDA + 1):
            different.append(self.selector(cache=R.RunCache(self.context)))
        for changed in different:
            self.assertNotEqual(changed.path, a.path)
            self.assertIsNone(changed.load())

    def test_prepared_bytes_and_software_are_identity_inputs(self):
        C.WORK.mkdir(parents=True, exist_ok=True)
        data = C.WORK / "panel.npz"; data.write_bytes(b"one")
        a = self.selector(); a.save(self.choice, {})
        data.write_bytes(b"different panel")
        self.assertNotEqual(a.path, self.selector().path)
        with patch.object(S.np, "__version__", "other-version"):
            self.assertNotEqual(a.path, self.selector().path)

    def test_invalid_epoch_and_future_or_overlapping_split_rejected(self):
        for value in (0, 31, True, 2.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.selector().save(dict(self.choice, epochs=value), {})
        for manifest in (dict(self.manifest, validation_year=2024),
                         dict(self.manifest, train_keys=["KR:B"]),
                         dict(self.manifest, excluded=[])):
            with self.assertRaises(ValueError): self.selector(manifest=manifest)
        self.assertEqual(S.fit_parameters()["patience"], 5)
        self.assertEqual(S.fit_parameters()["epochs"], 30)

    def test_existing_target_choice_imported_without_touching_original(self):
        unit = dict(held=["KR:T1"], h=None, seed=11)
        old_path = self.cache.validation_path(unit)
        R.atomic_json(old_path, self.choice)
        original = old_path.read_bytes()
        with patch.object(D, "rounds", return_value=[["KR:T1"], ["KR:T2"]]), \
                patch.object(S.SharedGraphEpochSelection, "legacy_fit_matches", return_value=True):
            self.assertEqual(self.selector().import_existing((0, 3)), self.choice)
        self.assertEqual(original, old_path.read_bytes())

    def test_no_import_from_unmatched_manifest_or_run_context(self):
        R.atomic_json(self.cache.validation_path(dict(held=["KR:T1"], h=None, seed=11)),
                      dict(self.choice, internal_validation=dict(self.manifest, train_keys=["KR:OTHER"])))
        with patch.object(D, "rounds", return_value=[["KR:T1"]]):
            self.assertIsNone(self.selector().import_existing((0, 3)))
        changed = R.RunCache(dict(self.context, setting="nearest_k32"))
        with patch.object(D, "rounds", return_value=[["KR:T1"]]):
            self.assertIsNone(self.selector(cache=changed).import_existing((0, 3)))

    def test_reviewed_base_choice_imports_but_unapproved_graph_code_does_not(self):
        feature=Path(F.__file__)
        record=dict(code='a'*64,models=['C','D'],graph_fit_compatible=True,
                    feature_source=dict(size=feature.stat().st_size,sha256=R.file_hash(feature)))
        registry=self.root/'registry.json'
        registry.write_text(json.dumps(dict(schema_version=1,target_code='b'*64,source_codes=[record])))
        self.stack.enter_context(patch.object(RC,'REGISTRY_PATH',registry))
        old_context=dict(self.cache.context,code='a'*64,
                         features=F.inputs_fingerprint(source_signature=RC.legacy_feature_signature(record)))
        old_root=C.RESULTS/'checkpoints'/R.digest(old_context)[:20]
        R.atomic_json(old_root/'manifest.json',old_context)
        unit=dict(held=['KR:T1'],h=None,seed=11)
        old=old_root/('validation_'+R.digest(unit)+'.json')
        R.atomic_json(old,self.choice)
        before=old.read_bytes()
        with patch.object(D,'rounds',return_value=[['KR:T1']]), \
                patch.object(S.SharedGraphEpochSelection,'legacy_fit_matches',return_value=True):
            self.assertEqual(self.selector().import_existing((0,3)),self.choice)
        self.assertEqual(before,old.read_bytes())
        self.selector().path.unlink()
        record['models']=['A','B']
        registry.write_text(json.dumps(dict(schema_version=1,target_code='b'*64,source_codes=[record])))
        with patch.object(D,'rounds',return_value=[['KR:T1']]):
            self.assertIsNone(self.selector().import_existing((0,3)))

    def test_legacy_metadata_needs_verified_finished_fit_with_same_software(self):
        from final.graph_checkpoint import EpochStore
        selection = self.selector()
        unit=dict(held=['KR:T1'],h=None,seed=11)
        context={k:v for k,v in self.cache.context.items() if k not in ('code','pipeline','features')}
        context.update(unit,phase='val',stage='internal_validation')
        self.assertFalse(selection.legacy_fit_matches(self.choice,unit,self.cache.context))
        identity=dict(code='b'*64,context=context,software=selection.identity['software'],model=self.model,
                      params=dict(selection.identity['params'],seed=11))
        store=EpochStore(C.RESULTS/'graph_training',identity)
        store.save(dict(epoch=10,finished=True,best_ep=6))
        self.assertTrue(selection.legacy_fit_matches(self.choice,unit,self.cache.context))
        altered=dict(selection.identity['software'],torch='different')
        selection.identity=dict(selection.identity,software=altered)
        self.assertFalse(selection.legacy_fit_matches(self.choice,unit,self.cache.context))


class SharedOrchestrationTests(unittest.TestCase):
    def test_two_loso_targets_share_one_tune_but_keep_separate_outer_fits_and_final(self):
        from final import model_cd as M
        from final.drive_backup import DriveBackup
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            for name, value in (("WORK", root / "work"), ("RESULTS", root / "results"), ("HORIZONS", (0,))):
                stack.enter_context(patch.object(C, name, value))
            stack.enter_context(patch.object(D, "rounds", return_value=[["KR:T1"], ["KR:T2"]]))
            stack.enter_context(patch.object(F, "train_targets", return_value=["KR:A", "KR:B"]))
            stack.enter_context(patch.object(E, "store_for", return_value=SimpleNamespace()))
            manifest = dict(train_keys=["KR:A"], validation_keys=["KR:B"], excluded=["KR:B", "KR:T1", "KR:T2"],
                            train_years=[2021, 2022], validation_year=2023)
            stack.enter_context(patch.object(D, "internal_validation_manifest", return_value=manifest))
            def ev(store, held, phase, scenario):
                return pd.DataFrame(dict(station_key=held, time_kst=[pd.Timestamp('2023-06-01' if phase=='val' else '2024-06-01', tz=C.TZ)], y_h0=[10.]))
            stack.enter_context(patch.object(D, "eval_table", side_effect=ev))
            def samples(store, targets, exclude, splits, *args, **kwargs):
                return dict(meta=pd.DataFrame(dict(station_key=targets, time_kst=[pd.Timestamp('2023-06-01', tz=C.TZ)]*len(targets))))
            stack.enter_context(patch.object(M, "build_samples", side_effect=samples))
            calls=[]
            class Runner:
                def __init__(self,*args): self.epochs=2
                def fit(self,tr,va,seed,**kwargs):
                    calls.append((va is not None,kwargs))
                    return self
                def predict(self,s): return np.full((len(s['meta']),1),9.)
            stack.enter_context(patch.object(M,'Runner',Runner))
            drive=Mock(); stack.enter_context(patch.object(DriveBackup,'from_env',return_value=drive))
            with redirect_stdout(io.StringIO()):
                val=E.run('D','nearest_k64',targets=['KR:T1','KR:T2'],seeds=(11,))
                E.run('D','nearest_k64',targets=['KR:T1','KR:T2'],seeds=(11,))
                final=E.run('D','nearest_k64',phase='final',targets=['KR:T1','KR:T2'],seeds=(11,))
            self.assertEqual([tune for tune,_ in calls],[True,False,False,False,False])
            self.assertEqual(set(val.station_key),{'KR:T1','KR:T2'})
            self.assertEqual(set(final.station_key),{'KR:T1','KR:T2'})
            self.assertTrue(all(kw['patience']==5 for _,kw in calls))
            self.assertEqual([kw['checkpoint_context']['held'] for tune,kw in calls if not tune],
                             [['KR:T1'],['KR:T2'],['KR:T1'],['KR:T2']])
            self.assertIn('shared-graph-epoch-selection',[x.args[0] for x in drive.backup.call_args_list])
            self.assertEqual(len(list((C.RESULTS/'checkpoints/shared_graph_epochs').glob('*.json'))),1)


from final import test_graph_disk_safety as fixtures


@unittest.skipUnless(fixtures.TORCH_AVAILABLE, 'PyTorch required')
class ReviewedGraphMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): fixtures.GraphDiskSafetyTests.setUpClass.__func__(cls)
    @classmethod
    def tearDownClass(cls): fixtures.GraphDiskSafetyTests.tearDownClass.__func__(cls)
    def setUp(self):
        fixtures.GraphDiskSafetyTests.setUp(self)
        self.registry_path=self.root/'registry.json'
        self.stack.enter_context(patch.object(RC,'REGISTRY_PATH',self.registry_path))
        self.registry=dict(schema_version=1,target_code='b'*64,source_codes=[
            dict(code='a'*64,models=['C','D'],graph_fit_compatible=True,feature_source=dict(size=0,sha256='c'*64))])
        self.registry_path.write_text(json.dumps(self.registry))
    def fit(self, code, folder='resume', callback=None, **extra):
        with patch.object(R,'code_fingerprint',return_value=code):
            return self.M.Runner('D',device='cpu').fit(self.samples,self.samples,11,epochs=4,bs=3,patience=5,
                checkpoint_dir=self.root/folder,checkpoint_context={'stage':'internal_validation','held':['KR:T']},
                on_checkpoint=callback,**extra)
    def test_old_interrupted_fit_migrates_optimizer_rng_and_original_bytes_survive(self):
        def cut(path,meta):
            if meta['epoch']==2: raise RuntimeError('power cut')
        with self.assertRaisesRegex(RuntimeError,'power cut'): self.fit('a'*64,callback=cut)
        original={str(p):p.read_bytes() for p in (self.root/'resume').rglob('*') if p.is_file()}
        expected=self.fit('b'*64,folder='continuous')
        actual=self.fit('b'*64)
        np.testing.assert_array_equal(expected.predict(self.samples),actual.predict(self.samples))
        for name,value in expected.net.state_dict().items(): self.assertTrue(self.torch.equal(value,actual.net.state_dict()[name]))
        for name,data in original.items(): self.assertEqual(Path(name).read_bytes(),data)
        self.assertTrue(list((C.RESULTS/'reports/checkpoint_migrations').glob('*.json')))
    def test_unapproved_code_and_changed_fit_identity_never_reuse(self):
        self.fit('a'*64)
        self.registry['source_codes'][0]['graph_fit_compatible']=False
        self.registry_path.write_text(json.dumps(self.registry))
        with patch.object(self.M.Runner,'batch',side_effect=RuntimeError('new fit required')):
            with self.assertRaisesRegex(RuntimeError,'new fit required'): self.fit('b'*64)
        self.registry['source_codes'][0]['graph_fit_compatible']=True
        self.registry_path.write_text(json.dumps(self.registry))
        changed=dict(self.samples,g=self.samples['g']+1.)
        self.samples=changed
        with patch.object(self.M.Runner,'batch',side_effect=RuntimeError('new fit required')):
            with self.assertRaisesRegex(RuntimeError,'new fit required'): self.fit('b'*64)
    def test_inference_accepts_reviewed_original_without_editing_it(self):
        old=self.fit('a'*64)
        before=Path(old.checkpoint_path).read_bytes()
        with patch.object(R,'code_fingerprint',return_value='b'*64):
            new=self.M.Runner.load_checkpoint(old.checkpoint_path,device='cpu')
        np.testing.assert_array_equal(old.predict(self.samples),new.predict(self.samples))
        self.assertEqual(Path(old.checkpoint_path).read_bytes(),before)


if __name__=='__main__': unittest.main()
