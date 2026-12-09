"""Focused graph outputs and unit resume; small CPU fixtures, never cloud training."""
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch required')
class OptimizedGraphHorizonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from final import model_cd as M
        cls.M = M
        M.torch.set_num_threads(1)

    def fixture(self):
        M = self.M
        hours = pd.date_range('2021-01-01', periods=20, freq='h', tz='Asia/Seoul')
        keys = ['KR:0', 'KR:1', 'KR:2']
        pm = np.arange(60, dtype=float).reshape(20, 3) / 10 + 10
        master = pd.DataFrame(dict(station_key=keys, lon=[127.,127.1,127.2],lat=[37.,37.1,37.2]))
        meta = pd.DataFrame(dict(station_key=['KR:0']*3,time_kst=hours[5:8]))
        samples = dict(nodes=np.array([[0,1,2]]*3),hour=np.arange(5,8),
                       y=np.array([[11.],[12.],[13.]]),g=np.ones((3,1)),gcols=['t2m'],
                       wind=np.zeros(3),meta=meta,horizons=(3,))
        return hours, keys, pm, master, samples

    def test_build_filters_only_requested_label_and_preserves_default(self):
        M=self.M
        hours,keys,pm,master,samples=self.fixture()
        frames={}
        for key in keys:
            f=pd.DataFrame(dict(station_key=key,time_kst=hours[5:7],split='train',t2m=10.))
            for h in M.C.HORIZONS:f[f'y_h{h}']=10.
            f.loc[1,'y_h3']=np.nan
            frames[key]=f
        class Store:
            def get(self,key,exclude=()):return frames[key]
            def selection(self,key,exclude=()):return np.array([[1,2],[1,2]])
        with patch.object(M.C,'HOURS',hours),patch.object(M.F,'panel',return_value=(keys,pm)):
            single=M.build_samples(Store(),keys,lambda k:(),('train',),horizons=(3,))
            default=M.build_samples(Store(),keys,lambda k:(),('train',))
        self.assertEqual(single['y'].shape,(3,1))
        self.assertEqual(single['horizons'],(3,))
        self.assertEqual(default['y'].shape,(6,len(M.C.HORIZONS)))
        self.assertNotIn('horizons',default)
        self.assertEqual(M.C.HORIZONS,(0,3,6,12))

    def test_heads_are_single_or_default_multi_output(self):
        M=self.M
        for kind in (M.GCNGRU,M.DCRNN):
            self.assertEqual(kind(2,horizons=(3,)).head[-1].out_features,1)
            self.assertEqual(kind(2).head[-1].out_features,len(M.C.HORIZONS))
        for hs in [(),(3,3),(99,),(True,)]:
            with self.assertRaises(ValueError):M._horizons(hs)

    def test_single_horizon_epoch_resume_and_inference_roundtrip(self):
        M=self.M
        hours,keys,pm,master,samples=self.fixture()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(M.C,'HOURS',hours))
            stack.enter_context(patch.object(M.C,'WINDOW',3))
            stack.enter_context(patch.object(M.F,'panel',return_value=(keys,pm)))
            stack.enter_context(patch.object(M.F,'master',return_value=master))
            for kind in ('C','D'):
                with self.subTest(kind=kind):
                    continuous=M.Runner(kind,device='cpu',horizons=(3,)).fit(samples,None,11,epochs=2,bs=3)
                    expected=continuous.predict(samples)
                    def stop(path,metadata):
                        if metadata['epoch']==1:raise InterruptedError('after committed epoch')
                    with self.assertRaises(InterruptedError):
                        M.Runner(kind,device='cpu',horizons=(3,)).fit(samples,None,11,epochs=2,bs=3,
                            checkpoint_dir=Path(tmp)/kind,on_checkpoint=stop)
                    resumed=M.Runner(kind,device='cpu',horizons=(3,)).fit(samples,None,11,epochs=2,bs=3,
                            checkpoint_dir=Path(tmp)/kind)
                    np.testing.assert_array_equal(expected,resumed.predict(samples))
                    loaded=M.Runner.load_checkpoint(resumed.checkpoint_path,device='cpu')
                    self.assertEqual(loaded.horizons,(3,))
                    np.testing.assert_array_equal(expected,loaded.predict(samples))
                    self.assertEqual(loaded._checkpoint_model_config()['horizons'],[3])
                    frame=M.to_frame(samples,expected,'D_test')
                    self.assertEqual(set(frame.h),{3})
                    with self.assertRaises(ValueError):loaded.predict(dict(samples,horizons=(6,)))

    def test_focus_units_resume_then_publish_only_complete_aggregate(self):
        from final import config as C,data as D,experiments as E,features as F
        M=self.M
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            stack.enter_context(patch.object(C,'WORK',root/'work'))
            stack.enter_context(patch.object(C,'RESULTS',root/'results'))
            stack.enter_context(patch.dict(M.os.environ,{'TSA_DRIVE_REMOTE':''}))
            stack.enter_context(patch.object(D,'rounds',return_value=[['KR:T']]))
            stack.enter_context(patch.object(F,'train_targets',return_value=['KR:A','KR:B']))
            stack.enter_context(patch.object(E,'store_for',return_value=object()))
            manifest=dict(train_keys=['KR:A'],validation_keys=['KR:B'],excluded=['KR:T','KR:B'],
                          train_years=[2021,2022],validation_year=2023)
            stack.enter_context(patch.object(D,'internal_validation_manifest',return_value=manifest))
            ev=pd.DataFrame(dict(station_key=['KR:T'],time_kst=[pd.Timestamp('2023-06-01',tz=C.TZ)]))
            stack.enter_context(patch.object(D,'eval_table',return_value=ev))
            def build(*args,**kwargs):
                hs=tuple(kwargs['horizons'])
                self.assertEqual(len(hs),1)
                return dict(meta=ev.copy(),y=np.ones((1,1)),horizons=hs,gcols=[])
            stack.enter_context(patch.object(M,'build_samples',side_effect=build))
            calls=[]
            class FakeRunner:
                def __init__(self,*args,horizons=None):self.horizons=horizons;self.epochs=2
                def fit(self,tr,va,*args,**kwargs):calls.append((self.horizons,va is not None));return self
                def predict(self,s):return np.array([[9.]])
            stack.enter_context(patch.object(M,'Runner',FakeRunner))
            with redirect_stdout(io.StringIO()):
                for h in C.HORIZONS:
                    for phase in ('val','final'):
                        f=E.run('D','optimized_k64',phase=phase,targets=['KR:T'],focus_horizon=h)
                        self.assertEqual(set(f.h),{h})
                        self.assertFalse(E.out_path('D','optimized_k64','loso',phase,'loso',targets=['KR:T']).exists())
                self.assertEqual(len(calls),12)
                for phase in ('val','final'):
                    f=E.run('D','optimized_k64',phase=phase,targets=['KR:T'])
                    self.assertEqual(set(f.h),set(C.HORIZONS))
                    self.assertFalse(f.duplicated(['station_key','time_kst','h']).any())
                    self.assertTrue(E.out_path('D','optimized_k64','loso',phase,'loso',targets=['KR:T']).exists())
                self.assertEqual(len(calls),12)
            with self.assertRaises(ValueError):E.run('D','nearest_k64',focus_horizon=3)
            with self.assertRaises(ValueError):E.run('D','optimized_k64',focus_horizon=99)


if __name__=='__main__':unittest.main()
