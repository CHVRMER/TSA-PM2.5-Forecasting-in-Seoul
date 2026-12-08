"""Common-model scope/leakage/resume tests; synthetic inputs, no cloud or national fit."""
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from final import config as C, data as D, experiments as E, features as F
from final.common_protocol import DEFAULT_TARGETS, DESIGN, validate_targets
from scripts import run_dcrnn_common_sequence as Q


class CommonOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack(); self.addCleanup(self.stack.close)
        self.root=Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.targets=list(DEFAULT_TARGETS); self.dev=['KR:A','KR:B','KR:C','KR:D','KR:E']
        self.master=pd.DataFrame(dict(station_key=self.targets+self.dev,country='KR',is_input=True,
                                     is_target=[True]*12+[False]*5,target_fold=0))
        for name,value in (('WORK',self.root/'work'),('RESULTS',self.root/'results'),('HORIZONS',(0,))):
            self.stack.enter_context(patch.object(C,name,value))
        self.stack.enter_context(patch.object(F,'master',return_value=self.master))
        self.stack.enter_context(patch.object(E,'store_for',return_value=object()))
        self.stack.enter_context(patch.object(D,'eval_table',side_effect=self.eval_table))
        from final import model_cd as M
        self.calls=[]; self.samples=[]; owner=self
        def build(store,targets,exclude,splits,*args,**kwargs):
            owner.samples.append(dict(targets=list(targets),excluded={k:set(exclude(k)) for k in targets},splits=splits))
            return dict(meta=pd.DataFrame(dict(station_key=list(targets),
                       time_kst=[pd.Timestamp('2023-01-01',tz=C.TZ)]*len(targets))))
        class Runner:
            def __init__(self,*args):self.epochs=2
            def fit(self,tr,va,seed,**kwargs):
                owner.calls.append((va is not None,kwargs));return self
            def predict(self,samples):return np.full((len(samples['meta']),1),9.)
        self.stack.enter_context(patch.object(M,'build_samples',side_effect=build))
        self.stack.enter_context(patch.object(M,'Runner',Runner))
        self.drive=Mock()
        self.stack.enter_context(patch('final.drive_backup.DriveBackup.from_env',return_value=self.drive))
    def eval_table(self,store,targets,phase,scenario):
        self.assertEqual(scenario,'loso')
        return pd.DataFrame(dict(station_key=targets,
                            time_kst=[pd.Timestamp('2023-01-01' if phase=='val' else '2024-01-01',tz=C.TZ)]*len(targets),y_h0=10.))
    def run_model(self,**kwargs):
        with redirect_stdout(io.StringIO()):
            return E.run('D','nearest_k64',scheme='common',targets=self.targets,seeds=(11,),**kwargs)
    def test_one_model_per_phase_excludes_all_training_targets_but_only_current_at_eval(self):
        result=self.run_model()
        self.assertEqual(len(result),12)
        self.assertEqual(result.scheme.unique().tolist(),['common'])
        self.assertEqual([tune for tune,_ in self.calls],[True,False])
        self.assertEqual(len(self.samples),4)
        for block in self.samples[:3]:
            self.assertFalse(set(block['targets']) & set(self.targets))
            self.assertTrue(all(set(self.targets)<=ex for ex in block['excluded'].values()))
        evaluation=self.samples[-1]
        self.assertEqual(set(evaluation['targets']),set(self.targets))
        self.assertTrue(all(ex=={key} for key,ex in evaluation['excluded'].items()))
        self.assertTrue(all(kwargs['patience']==5 for _,kwargs in self.calls))
        self.run_model(); self.assertEqual(len(self.calls),2)
        final=self.run_model(phase='final')
        self.assertEqual([tune for tune,_ in self.calls],[True,False,False])
        self.assertEqual(set(final.station_key),set(self.targets))
        for _,kwargs in self.calls:
            self.assertEqual(set(kwargs['checkpoint_context']['held']),set(self.targets))
            self.assertEqual(kwargs['checkpoint_context']['scheme'],'common')
    def test_final_requires_validation_and_cannot_import_loso_prediction(self):
        old=E.out_path('D','nearest_k64','loso','val','loso',targets=self.targets)
        old.write_bytes(b'old LOSO output sentinel')
        with self.assertRaisesRegex(ValueError,'matching validated'):
            self.run_model(phase='final')
        self.assertEqual(self.calls,[])
        self.run_model()
        self.assertEqual(old.read_bytes(),b'old LOSO output sentinel')
        common=E.out_path('D','nearest_k64','common','val','loso',targets=self.targets)
        self.assertNotEqual(old,common)
        self.assertTrue(common.is_file())
    def test_invalid_scope_model_and_scenario_rejected(self):
        with self.assertRaises(ValueError):validate_targets(self.targets[:-1])
        with self.assertRaises(ValueError):validate_targets(self.targets[:-1]+[self.targets[0]])
        for kwargs in (dict(model='B',scenario='loso'),dict(model='D',scenario='sparse')):
            with self.assertRaises(ValueError):
                E.run(kwargs['model'],'nearest_k64',scheme='common',scenario=kwargs['scenario'],targets=self.targets)


class CommonSequenceTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.root=Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        previous=Path.cwd();self.addCleanup(os.chdir,previous)
        self.stack.enter_context(patch.object(C,'RESULTS',self.root/'common'))
        self.stack.enter_context(patch.dict(os.environ,{'TSA_RESULTS':str(self.root/'common')},clear=True))
        self.pipeline=self.stack.enter_context(patch('scripts.run_dcrnn_pipeline.main',return_value=0))
        self.export=self.stack.enter_context(patch('scripts.export_dcrnn_results.export_results',return_value={'status':'verified'}))
        self.stack.enter_context(patch('final.failure_report.report_failure'))
    def test_k64_then_k32_all_common_targets_export_order_and_full_once(self):
        with redirect_stdout(io.StringIO()):self.assertEqual(Q.main([]),0)
        commands=[x.args[0] for x in self.pipeline.call_args_list]
        self.assertEqual([c[c.index('--phase')+1] for c in commands],['val','final','val','final'])
        self.assertTrue(all(c[-2:]==['--scheme','common'] for c in commands))
        self.assertTrue(all(set(c[c.index('--targets')+1:-2])==set(DEFAULT_TARGETS) for c in commands))
        self.assertIn('nearest_k64',commands[0]);self.assertIn('nearest_k32',commands[2])
        self.assertEqual(sum('full' in c for c in commands),2)
        self.assertEqual([x.args[0] for x in self.export.call_args_list],[64,32])
        self.assertTrue(all(x.kwargs['scheme']=='common' for x in self.export.call_args_list))
        marker=json.loads((C.RESULTS/'reports/common_model_protocol.json').read_text())
        self.assertEqual(marker['evaluation_exclusion'],'current_target_only')
    def test_existing_loso_namespace_rejected_without_changes(self):
        old=C.RESULTS/'predictions/old_loso.parquet';old.parent.mkdir(parents=True);old.write_bytes(b'keep')
        with self.assertRaisesRegex(ValueError,'NEW common-model'):
            Q.main([])
        self.assertEqual(old.read_bytes(),b'keep');self.pipeline.assert_not_called()
    def test_stage_or_upload_failure_does_not_start_k32(self):
        self.pipeline.side_effect=[0,3]
        with redirect_stdout(io.StringIO()):self.assertEqual(Q.main([]),3)
        self.assertEqual(self.pipeline.call_count,2);self.export.assert_not_called()
        self.pipeline.reset_mock(side_effect=True);self.pipeline.return_value=0
        self.export.return_value={'status':'failed'}
        with redirect_stdout(io.StringIO()),self.assertRaisesRegex(RuntimeError,'not verified'):
            Q.main([])
        self.assertEqual(self.pipeline.call_count,2)


from final import test_graph_disk_safety as fixtures


@unittest.skipUnless(fixtures.TORCH_AVAILABLE,'PyTorch required')
class RealCommonGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):fixtures.GraphDiskSafetyTests.setUpClass.__func__(cls)
    @classmethod
    def tearDownClass(cls):fixtures.GraphDiskSafetyTests.tearDownClass.__func__(cls)
    def setUp(self):
        fixtures.GraphDiskSafetyTests.setUp(self)
        self.targets=list(DEFAULT_TARGETS);self.dev=['KR:DEV'+str(i) for i in range(5)]
        self.keys=self.targets+self.dev
        hours=pd.date_range('2021-01-01',periods=16,freq='h',tz=C.TZ).append([
            pd.date_range('2023-01-01',periods=16,freq='h',tz=C.TZ),
            pd.date_range('2024-01-01',periods=16,freq='h',tz=C.TZ)])
        self.origin_indices=np.array([3,6,19,22,35,38])
        self.origins=hours[self.origin_indices]
        self.pm=10.+np.arange(len(hours))[:,None]/4+np.arange(len(self.keys))[None,:]
        self.master=pd.DataFrame(dict(station_key=self.keys,country='KR',is_input=True,is_target=[True]*12+[False]*5,
                                     target_fold=0,lon=127.+np.arange(17)*.01,lat=37.+np.arange(17)*.005))
        for name,value in (('HOURS',hours),('origins',lambda:self.origins),('HORIZONS',(0,3))):
            self.stack.enter_context(patch.object(C,name,value))
        self.stack.enter_context(patch.object(F,'panel',side_effect=lambda:(self.keys,self.pm)))
        self.stack.enter_context(patch.object(F,'master',side_effect=lambda:self.master))
        owner=self
        class Store:
            def get(self,key,exclude=()):
                i=owner.keys.index(key)
                return pd.DataFrame(dict(station_key=key,time_kst=owner.origins,
                    split=['train','train','validation','validation','test','test'],
                    y_h0=owner.pm[owner.origin_indices,i],y_h3=owner.pm[owner.origin_indices+3,i],
                    t2m=20.,wd=np.nan))
            def selection(self,key,exclude=()):
                donors=[i for i,k in enumerate(owner.keys) if k!=key and k not in exclude]
                slots=np.full(32,-1,dtype=np.int64);slots[:len(donors)]=donors
                return np.tile(slots,(len(owner.origins),1))
        self.store=Store()
        self.stack.enter_context(patch.object(E,'store_for',return_value=self.store))
        self.stack.enter_context(patch('final.drive_backup.DriveBackup.from_env',return_value=None))
        self.runners=[]; actual=self.M.Runner
        class RecordingRunner(actual):
            def fit(self,tr,va,*args,**kwargs):
                trained=set(owner.keys[i] for i in np.unique(tr['nodes'][:,0]))
                owner.assertFalse(trained & set(owner.targets))
                for i in tr['nodes'][:,1:].ravel():
                    if i>=0:owner.assertNotIn(owner.keys[i],owner.targets)
                result=super().fit(tr,va,*args,**kwargs)
                owner.runners.append(self)
                return result
        self.stack.enter_context(patch.object(self.M,'Runner',RecordingRunner))
    def run_model(self,phase='val'):
        with redirect_stdout(io.StringIO()):
            return E.run('D','nearest_k32',scheme='common',targets=self.targets,seeds=(11,),quick=True,phase=phase)
    def test_real_training_final_resume_and_heldout_concentrations_do_not_change_weights(self):
        first=self.run_model();self.assertEqual(set(first.station_key),set(self.targets))
        self.assertEqual(len(self.runners),2)
        baseline=self.runners[-1]
        expected={k:v.detach().clone() for k,v in baseline.net.state_dict().items()}
        self.run_model();self.assertEqual(len(self.runners),2)
        final=self.run_model('final');self.assertEqual(set(final.h),{0,3});self.assertEqual(len(self.runners),3)
        # At evaluation every other target remains an allowed donor.
        sample=self.M.build_samples(self.store,[self.targets[0]],lambda k:(k,),('test',),gcols=baseline.gcols)
        self.assertTrue(set(range(1,12))<=set(sample['nodes'][:,1:].ravel()))
        # Change ALL held-out PM values. They must not change the learned weights/scaler.
        self.pm[:,:12]+=1000.
        with patch.object(C,'RESULTS',self.root/'different-results'):
            self.run_model()
        for k,v in self.runners[-1].net.state_dict().items():self.assertTrue(self.torch.equal(v,expected[k]),k)
        self.assertEqual(self.runners[-1].sc.mu,baseline.sc.mu)
        self.assertEqual(self.runners[-1].sc.sd,baseline.sc.sd)

    def test_common_outer_epoch_interruption_resumes_without_repeating_internal_fit(self):
        original_fit=self.M.Runner.fit
        def interrupted(runner,tr,va,*args,**kwargs):
            if va is None:
                callback=kwargs['on_checkpoint']
                def cut(path,metadata):
                    callback(path,metadata)
                    if metadata['epoch']==1:
                        raise RuntimeError('simulated common model power loss')
                kwargs['on_checkpoint']=cut
            return original_fit(runner,tr,va,*args,**kwargs)
        with patch.object(self.M.Runner,'fit',interrupted),self.assertRaisesRegex(RuntimeError,'power loss'):
            self.run_model()
        self.assertEqual(len(self.runners),1)
        output=io.StringIO()
        with redirect_stdout(output):
            # Avoid the helper's redirected stdout so the restoration message can be checked.
            restored=E.run('D','nearest_k32',scheme='common',targets=self.targets,seeds=(11,),quick=True)
        self.assertIn('restored graph training after epoch 1',output.getvalue())
        self.assertEqual(len(self.runners),2)
        with patch.object(C,'RESULTS',self.root/'continuous'):
            continuous=self.run_model()
        pd.testing.assert_frame_equal(restored,continuous)


if __name__=='__main__':unittest.main()
