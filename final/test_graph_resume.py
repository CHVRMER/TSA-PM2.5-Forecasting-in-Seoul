"""A stopped C/D outer refit reuses its validated epochs; no whole-country fitting."""
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from final import config as C, data as D, experiments as E, features as F
from final.runtime import LowDiskSpace


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch required for C/D orchestration test')
class GraphResumeTests(unittest.TestCase):
    def test_validated_epochs_survive_outer_refit_interruption_for_both_models(self):
        from final import model_cd as M
        for kind in ('C','D'):
            with self.subTest(model=kind), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root=Path(tmp)
                stack.enter_context(patch.object(C,'WORK',root/'work'))
                stack.enter_context(patch.object(C,'RESULTS',root/'results'))
                stack.enter_context(patch.object(C,'HORIZONS',(0,)))
                stack.enter_context(patch.object(D,'rounds',return_value=[['KR:T']]))
                stack.enter_context(patch.object(F,'train_targets',return_value=['KR:A','KR:B']))
                stack.enter_context(patch.object(E,'store_for',return_value=SimpleNamespace()))
                manifest={'train_keys':['KR:A'],'validation_keys':['KR:B'],
                          'excluded':['KR:T','KR:B'],'train_years':[2021,2022],'validation_year':2023}
                stack.enter_context(patch.object(D,'internal_validation_manifest',return_value=manifest))
                no_table=stack.enter_context(patch.object(D,'internal_validation_tables',side_effect=AssertionError('graph split must not allocate tabular training')))
                ev=pd.DataFrame({'station_key':['KR:T'],'time_kst':[pd.Timestamp('2023-06-01',tz=C.TZ)],'y_h0':[10.]})
                stack.enter_context(patch.object(D,'eval_table',return_value=ev))
                stack.enter_context(patch.object(M,'build_samples',return_value={'meta':ev[['station_key','time_kst']]}))
                calls={'tune':0,'outer':0}
                class FakeRunner:
                    def __init__(self,*args): self.epochs=2
                    def fit(self,tr,va,*args,**kwargs):
                        key='tune' if va is not None else 'outer'; calls[key]+=1
                        if key=='outer' and calls[key]==1: raise LowDiskSpace('stop during outer fit')
                        return self
                    def predict(self,s): return np.array([[9.]])
                stack.enter_context(patch.object(M,'Runner',FakeRunner))
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(LowDiskSpace): E.run(kind,'nearest_k8',targets=['KR:T'],seeds=(11,))
                    frame=E.run(kind,'nearest_k8',targets=['KR:T'],seeds=(11,))
                    again=E.run(kind,'nearest_k8',targets=['KR:T'],seeds=(11,))
                self.assertEqual(calls,{'tune':1,'outer':2})
                no_table.assert_not_called()
                pd.testing.assert_frame_equal(frame,again)
                self.assertEqual(frame.y_hat.tolist(),[9.])


class ValidationRecordTests(unittest.TestCase):
    def test_corrupt_graph_record_retunes_val_but_final_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'validation.json';path.write_text('{invalid')
            with redirect_stdout(io.StringIO()):self.assertIsNone(E._read_validation(path,'D',(0,),'val'))
            with self.assertRaisesRegex(ValueError,'run matching val'):E._read_validation(path,'D',(0,),'final')


if __name__=='__main__':unittest.main()
