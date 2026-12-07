"""Verify tuning data are released before outer fitting and failed units can resume."""
import gc
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import pandas as pd

from final import config as C
from final import data as D
from final import experiments as E
from final import model_b as B


class MemoryLifecycleTests(unittest.TestCase):
    def test_tuning_is_released_before_outer_table_and_rounds_survive_outer_failure(self):
        ev = pd.DataFrame({"station_key": ["KR:T"], "year": [2023], "y_h3": [10.],
                           "time_kst": pd.date_range("2023-01-01", periods=1, tz=C.TZ)})
        references, events = [], []

        def tuning(*args, **kwargs):
            events.append("tuning_table")
            a = ev.assign(station_key="KR:A", year=2021)
            b = ev.assign(station_key="KR:V")
            references.extend((weakref.ref(a), weakref.ref(b)))
            return a, b, {"validation_keys": ["KR:V"]}

        def select(a, b, cols, seed, **kwargs):
            events.append("tuning_fit")
            return {3: 17}

        def outer(*args, **kwargs):
            gc.collect()
            self.assertTrue(all(ref() is None for ref in references))
            self.assertEqual(kwargs["label_horizon"], 3)
            events.append("outer_table")
            raise MemoryError("simulated interruption after validated rounds were saved")

        cfg = E.parse("nearest_k8")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "validation.json"
            with patch.object(D, "model_columns", return_value=[]), \
                 patch.object(D, "training_categories", return_value={}), \
                 patch.object(D, "internal_validation_tables", new=tuning), \
                 patch.object(B, "select_rounds", new=select), \
                 patch.object(D, "train_table", new=outer):
                with self.assertRaisesRegex(MemoryError, "simulated interruption"):
                    E._run_lightgbm(None, ["KR:T"], "val", None, ev, cfg, 11, (3,), None, path, False)
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(saved["rounds"], {"3": 17})
                with self.assertRaisesRegex(MemoryError, "simulated interruption"):
                    E._run_lightgbm(None, ["KR:T"], "val", None, ev, cfg, 11, (3,), saved, path, False)
        self.assertEqual(events, ["tuning_table", "tuning_fit", "outer_table", "outer_table"])


if __name__ == "__main__":
    unittest.main()
