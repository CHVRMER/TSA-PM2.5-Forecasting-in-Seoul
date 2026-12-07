"""No fitting: shared CLI defaults and refusal of old/incomplete terrain inputs."""
from contextlib import redirect_stdout, redirect_stderr
import inspect
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import config as C, s08_optimize as S
from final.runtime import LowDiskSpace


class S08SharedCLI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = patch.object(C, "WORK", self.root)
        self.work.start()
        self.addCleanup(self.work.stop)
        self.rules = pd.DataFrame({"h": [0], "rule_level": ["global"], "kept": [True]})
        self.master = pd.DataFrame({"station_key": ["KR:A", "KR:B", "CN:C"],
                                    "country": ["KR", "KR", "CN"],
                                    "is_input": [True, False, True], "is_target": [False, True, False],
                                    "coastal": pd.array([False, True, pd.NA], dtype="boolean")})
        self.terrain = pd.DataFrame({"station_key": ["KR:A", "KR:B"],
                                     **{name: [1., 2.] for name in S.TERRAIN_COLUMNS}})

    def write(self):
        self.master.to_parquet(self.root / "stations_master.parquet", index=False)
        self.terrain.to_parquet(self.root / "terrain_station.parquet", index=False)

    def invoke(self, args):
        with redirect_stdout(io.StringIO()):
            return S.main(args)

    def test_function_and_cli_defaults_use_one_model_seed_and_zero_stability_repeats(self):
        signature = inspect.signature(S.run)
        self.assertEqual(signature.parameters["seed"].default, 11)
        self.assertEqual(signature.parameters["n_boot"].default, 0)
        before = C.SEED
        with patch.object(S, "run", return_value=(self.rules, pd.DataFrame())) as run:
            self.assertEqual(self.invoke([]), 0)
        run.assert_called_once_with(None, seed=11, horizons=None, n_boot=0, num_rounds=800)
        self.assertEqual(C.SEED, before)  # Do not alter the fixed station-split seed.

    def test_explicit_seed_bootstrap_horizons_and_development_cap_are_forwarded(self):
        with patch.object(S, "run", return_value=(self.rules, pd.DataFrame())) as run:
            result = self.invoke(["--seed", "22", "--n-boot", "10", "--horizons", "0", "3",
                                  "--rounds", "5", "--targets", "8"])
        self.assertEqual(result, 0)
        run.assert_called_once_with(8, seed=22, horizons=[0, 3], n_boot=10, num_rounds=5)

    def test_invalid_numeric_arguments_stop_before_run(self):
        for args in (["--n-boot", "-1"], ["--rounds", "0"], ["--targets", "0"]):
            with self.subTest(args=args), patch.object(S, "run") as run, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    self.invoke(args)
                self.assertEqual(caught.exception.code, 2)
                run.assert_not_called()

    def test_require_terrain_refuses_absent_files_before_training_without_creating_them(self):
        with patch.object(S, "run") as run:
            with self.assertRaisesRegex(ValueError, "NEW work/results"):
                self.invoke(["--require-terrain"])
            run.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_complete_inputs_pass_read_only_and_foreign_coastal_can_be_missing(self):
        self.write()
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with patch.object(S, "run", return_value=(self.rules, pd.DataFrame())) as run:
            self.assertEqual(self.invoke(["--require-terrain"]), 0)
            run.assert_called_once()
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_missing_terrain_columns_are_rejected(self):
        self.terrain = self.terrain.drop(columns="coast_km")
        self.write()
        with self.assertRaisesRegex(ValueError, "Incomplete terrain columns: coast_km"):
            S.require_terrain_inputs()

    def test_duplicate_terrain_keys_are_rejected(self):
        self.terrain.loc[1, "station_key"] = "KR:A"
        self.write()
        with self.assertRaisesRegex(ValueError, "unique"):
            S.require_terrain_inputs()

    def test_missing_target_or_input_terrain_rows_are_rejected(self):
        self.terrain = self.terrain.iloc[:1]
        self.write()
        with self.assertRaisesRegex(ValueError, "KR:B"):
            S.require_terrain_inputs()

    def test_nonfinite_or_nonnumeric_required_values_are_rejected(self):
        for value in (np.nan, np.inf, "not a height"):
            with self.subTest(value=value):
                self.terrain["elev"] = pd.Series([1., value], dtype=object)
                # Parquet requires homogeneous primitive columns.
                if isinstance(value, str):
                    self.terrain["elev"] = self.terrain.elev.astype(str)
                self.write()
                with self.assertRaisesRegex(ValueError, "must all be finite"):
                    S.require_terrain_inputs()

    def test_domestic_coastal_missing_is_rejected(self):
        self.master.loc[1, "coastal"] = pd.NA
        self.write()
        with self.assertRaisesRegex(ValueError, "coastal flags are missing"):
            S.require_terrain_inputs()

    def test_excluded_domestic_site_does_not_require_terrain(self):
        self.master.loc[len(self.master)] = ["KR:EXCLUDED", "KR", False, False, pd.NA]
        self.write()
        S.require_terrain_inputs()

    def test_low_disk_keeps_exit_three(self):
        output = io.StringIO()
        with patch.object(S, "run", side_effect=LowDiskSpace("low space")), redirect_stdout(output):
            self.assertEqual(S.main([]), 3)
        self.assertIn("STOPPED: low space", output.getvalue())


if __name__ == "__main__":
    unittest.main()
