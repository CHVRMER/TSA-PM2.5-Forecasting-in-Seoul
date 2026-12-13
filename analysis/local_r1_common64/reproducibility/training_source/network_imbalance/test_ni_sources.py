"""Small synthetic input-policy regressions, never national model training."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, r'C:/Users/kimjy/.codex/worktrees/targets64-ablation/TSA')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from final import features as F
from final import config as C
import ni_sources as N


class SourcePolicyTests(unittest.TestCase):
    def fixture(self, count=40, network_unknown=False):
        stack = ExitStack()
        self.addCleanup(stack.close)
        target = 'KR:T'
        source_keys = [f'KR:S{i:03d}' for i in range(count)]
        keys = [target]+source_keys+['CN:one']
        hours = pd.date_range('2022-12-31 12:00', periods=80, freq='h', tz='Asia/Seoul')
        origins = hours[[15,18,21,24]]
        pm = 10.+np.arange(len(hours))[:,None]*1.25 + np.arange(len(keys))[None,:]*2.
        pm[:,0] = 90000.  # Never a donor, even if caller does not exclude it.
        if count > 2:
            pm[14,2] = np.nan  # A genuine one-hour lag missing at first origin.
        lon = np.r_[127.,127.+np.arange(1,count+1)*.001,121.]
        lat = np.r_[37.,np.full(count,37.001),40.]
        master = pd.DataFrame({'station_key':keys,'country':['KR']*(count+1)+['CN'],
            'is_input':True,'lon':lon,'lat':lat,'network':['urban']*(count+1)+['CN'],
            'density_tier':'dense','region_group':['Capital']*(count+1)+['CN_LIAONING'],
            'coastal':False})
        if network_unknown and count:
            master.loc[1,'network']=None
        d=C.haversine(127.,37.,lon[1:count+1],lat[1:count+1])
        b=C.bearing(127.,37.,lon[1:count+1],lat[1:count+1])
        pairs=pd.DataFrame({'target':target,'neighbor':source_keys,'dist_km':d,'bearing_deg':b,
                            'cell':np.zeros(count,dtype=int),'dz_m':np.arange(count,dtype=float),'barrier_m':np.nan})
        met=pd.DataFrame({'station_key':target,'time_kst':origins,'u10':2.,'v10':0.,'t2m':12.,'psfc':1011.,'mslp':1015.,'rh2m':50.,'prcp':0.})
        for name,value in [('HOURS',hours),('origins',lambda:origins),('LAGS',(0,1,3,6)),
                           ('HORIZONS',(0,3,6,12)),('POOL_FACTOR',3),('WIND_LAMBDA',1.),
                           ('CALM_MS',1.5),('IDW_POWER',2.),('RADIUS_KM',50.),('N_CELLS',32)]:
            stack.enter_context(patch.object(C,name,value))
        stack.enter_context(patch.object(F,'panel',return_value=(keys,pm)))
        stack.enter_context(patch.object(F,'master',return_value=master))
        stack.enter_context(patch.object(F,'pairs',return_value=pairs))
        stack.enter_context(patch.object(F,'optional',side_effect=lambda name: met if name=='met_at_station.parquet' else None))
        return target, keys, pm, origins, master, pairs

    def test_s_is_original_wind64_prefix_and_recomputes_cells_and_terrain(self):
        target,keys,pm,origins,_,pairs=self.fixture(40)
        r=N.PolicyStore('R');rf=r.get(target)
        s=N.PolicyStore('S');sf=s.get(target)
        np.testing.assert_array_equal(s.last_selection['S'][:,:32],r.last_selection['R'][:,:32])
        self.assertTrue((s.last_selection['S'][:,32:]==-1).all())
        self.assertTrue((s.last_diagnostics.n_R==40).all())
        self.assertTrue((s.last_diagnostics.n_policy==32).all())
        chosen=s.last_selection['S'][0];chosen=chosen[chosen>=0]
        weights=1./np.maximum(pairs.dist_km.to_numpy()[chosen],.1)**2
        pos=C.HOURS.get_indexer(origins)[0]
        values=pm[pos,np.asarray(chosen)+1]
        self.assertAlmostEqual(sf.cell00_l0.iloc[0],float(np.sum(values*weights)/weights.sum()))
        self.assertAlmostEqual(sf.cell00_dz.iloc[0],float(pairs.dz_m.iloc[chosen].mean()))
        self.assertNotAlmostEqual(sf.cell00_dz.iloc[0],rf.cell00_dz.iloc[0])
        self.assertEqual(sf.y_h0.iloc[0],90000.)
        self.assertLess(sf.cell00_l0.max(),90000.)

    def test_s_under32_reproduces_all_original_columns(self):
        target,*_=self.fixture(12)
        r=N.PolicyStore('R').get(target)
        s=N.PolicyStore('S').get(target)
        pd.testing.assert_frame_equal(r,s)

    def test_p_only_changes_pm_and_keeps_source_union_and_lag_alignment(self):
        target,keys,pm,origins,_,_=self.fixture(12)
        r=N.PolicyStore('R');rf=r.get(target)
        p=N.PolicyStore('P');pf=p.get(target)
        changed=N.mutable_columns('P',rf.columns)
        pd.testing.assert_frame_equal(rf.drop(columns=changed),pf.drop(columns=changed))
        pd.testing.assert_series_equal(rf.y_h0,pf.y_h0)
        for lag in N.LAGS:
            np.testing.assert_array_equal(p.last_diagnostics[f'valid_R_l{lag}'],p.last_diagnostics[f'valid_policy_l{lag}'])
        self.assertTrue((p.last_diagnostics.n_policy==12).all())
        self.assertTrue((p.last_diagnostics.n_removed==0).all())
        self.assertTrue((p.last_diagnostics.n_active_groups<12).all())
        self.assertTrue((p.last_groups.n_static_members<=8).all())
        self.assertTrue((p.last_groups.diameter_km<=20.).all())
        # The one-hour panel offset is not the previous three-hour origin.
        self.assertAlmostEqual(pf.cell00_l0.iloc[0]-pf.cell00_l3.iloc[0],3.75)
        self.assertNotEqual(p.last_diagnostics.valid_R_l1.iloc[0],p.last_diagnostics.valid_R_l3.iloc[0])

    def test_unknown_network_stays_singleton_without_losing_any_source(self):
        target,*_=self.fixture(12,network_unknown=True)
        p=N.PolicyStore('P');p.get(target)
        row=p.last_groups.loc[p.last_groups.neighbor.eq('KR:S000')].iloc[0]
        self.assertEqual(row.n_static_members,1)
        self.assertEqual(set(p.last_groups.neighbor),set(p.last_selection['candidate_keys']))

    def test_zero_donors_and_missing_values_do_not_crash(self):
        target,*_=self.fixture(0)
        for policy in ('R','S','P'):
            store=N.PolicyStore(policy);frame=store.get(target)
            self.assertTrue(frame.cell00_l0.isna().all())
            self.assertTrue((store.last_diagnostics.n_R==0).all())
            self.assertTrue((store.last_diagnostics.n_policy==0).all())
            self.assertTrue((store.last_selection['R']==-1).all())

    def test_hooks_restored_after_success_and_failure(self):
        target,*_=self.fixture(4)
        original_select,original_origins=F.select,C.origins
        N.PolicyStore('P',years=[2023]).get(target)
        self.assertIs(F.select,original_select);self.assertIs(C.origins,original_origins)
        with patch.object(F,'target_table',side_effect=RuntimeError('injected')):
            with self.assertRaisesRegex(RuntimeError,'injected'):
                N.PolicyStore('S',years=[2023]).get(target)
        self.assertIs(F.select,original_select);self.assertIs(C.origins,original_origins)

    def test_exclusion_applied_before_cluster_and_current_selection(self):
        target,*_=self.fixture(12)
        p=N.PolicyStore('P');p.get(target,exclude=['KR:S000','KR:S001'])
        self.assertNotIn('KR:S000',p.last_selection['candidate_keys'])
        self.assertNotIn('KR:S001',set(p.last_groups.neighbor))
        self.assertTrue((p.last_diagnostics.n_R==10).all())

    def test_future_pm_and_target_pm_do_not_change_first_origin_features(self):
        target,keys,pm,origins,*_=self.fixture(12)
        feature_columns=None
        before={}
        from final.data import model_columns
        for policy in ('R','S','P'):
            frame=N.PolicyStore(policy).get(target)
            cols=model_columns(frame,representation='cells')
            before[policy]=frame.loc[[0],cols].reset_index(drop=True)
            feature_columns=cols
        first=C.HOURS.get_indexer(origins)[0]
        pm[first+1:,:]+=1000000.
        pm[:,0]=-90000.
        for policy in ('R','S','P'):
            after=N.PolicyStore(policy).get(target)
            pd.testing.assert_frame_equal(before[policy],after.loc[[0],feature_columns].reset_index(drop=True))

    def test_selector_diagnostics_use_selector_wind_not_model_wind(self):
        target,keys,pm,origins,master,pairs=self.fixture(12)
        met=pd.DataFrame({'station_key':target,'time_kst':origins,'u10':-2.,'v10':0.,
                          'sel_u':4.,'sel_v':0.,'t2m':12.,'psfc':1011.})
        with patch.object(F,'optional',side_effect=lambda name:met if name=='met_at_station.parquet' else None):
            store=N.PolicyStore('S');frame=store.get(target)
        np.testing.assert_allclose(store.last_diagnostics.sel_wd,270.)
        np.testing.assert_allclose(store.last_diagnostics.sel_ws,4.)
        np.testing.assert_allclose(frame.wd,90.)

    def test_cluster_caps_ties_cell_type_and_unknown(self):
        keys=[f'k{i:02}' for i in range(20)]
        cells=np.array([0]*16+[1]*4)
        network=['urban']*15+['traffic']+['urban']*3+[None]
        xy=np.arange(20)*.01
        distance=np.abs(xy[:,None]-xy[None,:])
        groups=N.constrained_clusters(keys,cells,network,distance)
        self.assertEqual(sorted(i for g in groups for i in g),list(range(20)))
        self.assertTrue(all(len(g)<=8 for g in groups))
        self.assertTrue(all(len(set(cells[list(g)]))==1 for g in groups))
        self.assertTrue(all(len({network[i] for i in g})==1 for g in groups))
        self.assertIn((19,),groups)
        self.assertEqual(groups,N.constrained_clusters(keys,cells,network,distance))
        far=np.abs(np.arange(3)[:,None]-np.arange(3)[None,:])*15.
        g=N.constrained_clusters(['a','b','c'],[0]*3,['urban']*3,far)
        self.assertTrue(all(far[np.ix_(q,q)].max()<=20 for q in g))

    def test_p_singletons_match_idw_and_keep_medoid_for_each_lag(self):
        keys=['a','b','c']
        cells=np.array([0,0,1]);dist=np.array([1.,2.,3.]);pair=np.abs(np.arange(3)[:,None]-np.arange(3)[None,:])
        slots=np.array([[0,1,2,-1],[0,1,-1,-1]],dtype=int)
        raw={0:np.array([[10.,20.,30.],[15.,25.,35.]]),1:np.array([[np.nan,50.,60.],[5.,np.nan,45.]])}
        values,reps,ng,ns=N.pooled_cells(raw,slots,[(0,),(1,),(2,)],keys,cells,dist,pair)
        self.assertAlmostEqual(values[0][0,0],12.)
        self.assertAlmostEqual(values[1][0,0],50.)
        self.assertTrue(np.isnan(values[0][1,1]))
        pooled,medoid,ng,ns=N.pooled_cells(raw,slots,[(0,1),(2,)],keys,cells,dist,pair)
        self.assertEqual(medoid[0,0],0)  # equal distance sums -> station key a
        self.assertAlmostEqual(pooled[1][0,0],50.)  # only b valid; location remains a
        self.assertAlmostEqual(pooled[0][0,0],15.)

    def test_invalid_cluster_or_source_indices_are_rejected(self):
        with self.assertRaises(ValueError):
            N.constrained_clusters(['a','a'],[0,0],['u','u'],np.zeros((2,2)))
        with self.assertRaises(ValueError):
            N._selected_mask(np.array([[0,0]]),1)
        with self.assertRaises(ValueError):
            N.pooled_cells({0:np.zeros((1,2))},np.array([[0,1]]),[(0,1)],['a','b'],[0,1],[1.,2.],np.zeros((2,2)))

    def test_literal_unknown_network_values_also_remain_singleton(self):
        groups=N.constrained_clusters(['a','b','c','d'],[0]*4,['unknown','미상','<NA>',None],np.zeros((4,4)))
        self.assertEqual(groups,[(0,),(1,),(2,),(3,)])

    def test_combined_source_diagnostics_are_compatible_with_network_evaluation(self):
        import ni_evaluate as E
        target,*_=self.fixture(12)
        stores={}
        for policy in ('R','S','P'):
            store=N.PolicyStore(policy);store.get(target);stores[policy]=store.last_diagnostics
        self.assertNotIn('n_P_groups',stores['S'])
        combined=E._diagnostics(stores)
        self.assertEqual(len(combined),4)
        self.assertTrue(np.isfinite(combined.n_P_groups).all())

    def test_training_group_diagnostics_and_fixed_sample_do_not_use_test_period(self):
        hours=pd.date_range('2021-01-01', '2024-12-31 23:00',freq='h',tz='Asia/Seoul')
        chosen=N.training_hour_sample(hours,len(hours))
        self.assertEqual(len(chosen),512)
        self.assertEqual(set(hours[chosen].year),{2021,2022})
        np.testing.assert_array_equal(chosen,N.training_hour_sample(hours,len(hours)))
        values=np.array([[10.,20.,36.],[40.,50.,36.],[20.,30.,36.],[np.nan,40.,36.]])
        diagnostic=N.group_training_diagnostics(values)
        self.assertEqual(diagnostic['diag_sample_hours'],4)
        self.assertEqual(diagnostic['diag_valid_pair_hours'],10)
        self.assertEqual(diagnostic['diag_valid_member_pairs'],3)
        self.assertEqual(diagnostic['diag_corr_pairs'],1)  # third member is constant.
        self.assertAlmostEqual(diagnostic['diag_mean_corr'],1.)
        self.assertTrue(np.isfinite(diagnostic['diag_mean_abs_diff']))
        self.assertGreater(diagnostic['diag_high_mismatch_rate'],0.)
        self.assertLessEqual(diagnostic['diag_high_mismatch_rate'],1.)
        singleton=N.group_training_diagnostics(values[:,[0]])
        self.assertEqual(singleton['diag_total_member_pairs'],0)
        self.assertTrue(np.isnan(singleton['diag_mean_corr']))

    def test_training_only_group_diagnostics_are_absent_in_eval_and_not_model_columns(self):
        target,*_=self.fixture(12)
        train=N.PolicyStore('P',years=(2022,2023));tf=train.get(target)
        evaluation=N.PolicyStore('P',years=(2023,));ef=evaluation.get(target)
        self.assertTrue(train.last_groups.diag_computed.all())
        self.assertFalse(evaluation.last_groups.diag_computed.any())
        self.assertTrue(evaluation.last_groups.diag_mean_corr.isna().all())
        self.assertTrue((train.last_groups.diag_sample_hours<=512).all())
        self.assertFalse(any(c.startswith('diag_') for c in tf.columns))
        self.assertFalse(any(c.startswith('diag_') for c in ef.columns))


if __name__=='__main__':
    unittest.main()
