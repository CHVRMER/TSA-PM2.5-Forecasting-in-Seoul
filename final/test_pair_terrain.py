"""A clone with bundled point terrain must not require unbundled DEM tiles."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from final import features as F


class PairTerrainTests(unittest.TestCase):
    def build(self, tiles=False):
        master=pd.DataFrame({'station_key':['KR:A','KR:B'],'country':['KR','KR'],
                             'is_input':[True,True],'lon':[127.,127.01],'lat':[37.,37.01]})
        terrain=pd.DataFrame({'station_key':['KR:A','KR:B'],'elev':[10.,30.]})
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            if tiles:(root/'test.tif').write_bytes(b'fixture')
            stack.enter_context(patch.object(F.C,'WORK',root))
            stack.enter_context(patch.dict(F.C.RAW,{'dem':root}))
            stack.enter_context(patch.object(F,'master',return_value=master))
            stack.enter_context(patch.object(F,'optional',return_value=terrain))
            raster=stack.enter_context(patch('final.s04_terrain.Raster'))
            barrier=stack.enter_context(patch('final.s04_terrain.barrier',return_value=7.))
            if tiles:
                result=F.build_pairs()
                self.assertEqual(raster.call_count,1)
                self.assertEqual(barrier.call_count,2)
            else:
                with self.assertWarnsRegex(UserWarning,'DEM tiles unavailable'):
                    result=F.build_pairs()
                raster.assert_not_called()
                barrier.assert_not_called()
            self.assertTrue((root/'pairs_kr.parquet').exists())
            return result

    def test_bundled_point_terrain_without_rasters(self):
        result=self.build()
        np.testing.assert_array_equal(result.dz_m,[20.,-20.])
        self.assertTrue(result.barrier_m.isna().all())

    def test_available_rasters_keep_barrier_computation(self):
        result=self.build(tiles=True)
        np.testing.assert_array_equal(result.barrier_m,[7.,7.])


if __name__=='__main__':unittest.main()
