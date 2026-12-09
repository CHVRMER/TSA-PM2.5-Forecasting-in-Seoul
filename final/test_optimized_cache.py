"""Synthetic derived-cache lifecycle checks; no production cache or Drive is touched."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from final import config as C, features as F
from final.optimized_cache import release_internal_features


class InternalCacheTests(unittest.TestCase):
    def fixture(self, stack, temporary):
        root=Path(temporary)
        work=root/'new_work';work.mkdir()
        results=root/'results';validation=results/'checkpoints'/'signature'/'validation_unit.json'
        validation.parent.mkdir(parents=True)
        stack.enter_context(patch.object(C,'WORK',work))
        stack.enter_context(patch.object(C,'RESULTS',results))
        (work/'.optimized_work_owner.json').write_text(json.dumps(dict(
            schema='dcrnn-optimized-work-v1',purpose='optimized-common12',source_work=str(root/'old_work'))))
        directory=work/'features'/'optimized_k64_h3_fingerprint';directory.mkdir(parents=True)
        manifest=dict(train_keys=['A'],validation_keys=['B'],excluded=['B','T'],
                      train_years=[2021,2022],validation_year=2023)
        validation.write_text(json.dumps(dict(epochs=5,internal_validation=manifest)))
        def path_for(key, excluded):
            # A's inner and outer features coincide: protect both members of that pair.
            name='shared' if key=='A' else 'evaluation' if key=='T' else 'inner' if set(excluded)=={'B','T'} else 'outer'
            return directory/(name+'.parquet')
        store=SimpleNamespace(method='optimized',k=64,horizon=3,fingerprint='fingerprint',dir=directory,path_for=path_for)
        for name in ('shared','evaluation','inner','outer'):
            for suffix in ('.parquet','.sel.npy'):(directory/(name+suffix)).write_bytes(b'preserve or regenerate')
        stack.enter_context(patch.object(F,'train_targets',return_value=['A','B']))
        drive=Mock();drive.backup.return_value={'status':'verified'}
        return store,manifest,validation,drive

    def test_difference_only_preserves_shared_outer_evaluation_inputs_and_results(self):
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            store,manifest,validation,drive=self.fixture(stack,td)
            marker=(C.WORK/'.optimized_work_owner.json').read_bytes();choice=validation.read_bytes()
            with redirect_stdout(io.StringIO()):r=release_internal_features(store,manifest,['T'],validation,drive)
            self.assertEqual(r['files'],2)
            self.assertEqual({p.name for p in store.dir.iterdir()},
                             {name+suffix for name in ('shared','outer','evaluation') for suffix in ('.parquet','.sel.npy')})
            self.assertEqual(marker,(C.WORK/'.optimized_work_owner.json').read_bytes())
            self.assertEqual(choice,validation.read_bytes())
            drive.backup.assert_called_once_with('internal selection before cache release')
            with redirect_stdout(io.StringIO()):r=release_internal_features(store,manifest,['T'],validation,drive)
            self.assertEqual(r['files'],0)

    def test_failed_backup_or_missing_drive_never_deletes(self):
        for status in ('failed',None):
            with self.subTest(status=status),tempfile.TemporaryDirectory() as td,ExitStack() as stack:
                store,manifest,validation,drive=self.fixture(stack,td)
                before={p.name:p.read_bytes() for p in store.dir.iterdir()}
                drive.backup.return_value={'status':status}
                with self.assertRaises((ValueError,RuntimeError)):
                    release_internal_features(store,manifest,['T'],validation,drive if status else None)
                self.assertEqual(before,{p.name:p.read_bytes() for p in store.dir.iterdir()})

    def test_invalid_choice_owner_path_or_symlink_never_deletes(self):
        for bad in ('choice','owner','path','symlink'):
            with self.subTest(bad=bad),tempfile.TemporaryDirectory() as td,ExitStack() as stack:
                store,manifest,validation,drive=self.fixture(stack,td)
                directory=store.dir;before={p.name:p.read_bytes() for p in directory.iterdir()}
                if bad=='choice':validation.write_text(json.dumps(dict(epochs=0,internal_validation=manifest)))
                elif bad=='owner':(C.WORK/'.optimized_work_owner.json').write_text('{}')
                elif bad=='path':store.dir=C.WORK.parent
                else:
                    original=Path.is_symlink
                    stack.enter_context(patch.object(Path,'is_symlink',lambda p:p==directory/'inner.parquet' or original(p)))
                with self.assertRaises(ValueError):release_internal_features(store,manifest,['T'],validation,drive)
                drive.backup.assert_not_called()
                self.assertEqual(before,{p.name:p.read_bytes() for p in directory.iterdir()})

    def test_release_api_rejects_nonfocused_nonoptimized_or_final(self):
        from final import experiments as E
        with tempfile.TemporaryDirectory() as td,patch.object(C,'WORK',Path(td)/'work'),patch.object(C,'RESULTS',Path(td)/'results'):
            for model,setting,phase,h in [('D','nearest_k64','val',3),('B','optimized_k64','val',3),
                                          ('D','optimized_k64','final',3),('D','optimized_k64','val',None)]:
                with self.subTest(setting=setting,phase=phase,h=h),redirect_stdout(io.StringIO()),self.assertRaises(ValueError):
                    E.run(model,setting,phase=phase,focus_horizon=h,release_internal_cache=True)


if __name__=='__main__':unittest.main()
