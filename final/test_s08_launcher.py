"""Portable shared launcher: configuration only, never start real selection training."""
from contextlib import redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from final import s08_optimize as S


class SharedLauncherTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "scripts/run_s08_seed11.py"
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        repo = Path(self.temp.name) / "portable-clone"
        (repo / "scripts").mkdir(parents=True)
        (repo / "scripts/run_s08_seed11.py").write_bytes(source.read_bytes())
        spec = importlib.util.spec_from_file_location("test_shared_s08_launcher", repo / "scripts/run_s08_seed11.py")
        self.launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launch)
        self.repo = repo
        old_cwd, old_path = Path.cwd(), list(sys.path)
        self.addCleanup(os.chdir, old_cwd)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), old_path))

    def invoke(self):
        with redirect_stdout(io.StringIO()) as text:
            result = self.launch.main()
        return result, text.getvalue()

    def test_defaults_use_new_terrain_namespace_and_exact_shared_parameters(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(S, "main", return_value=0) as run:
            result, text = self.invoke()
            self.assertEqual(Path(os.environ["TSA_WORK"]), self.repo / "work/asos_final_terrain_v1")
            self.assertEqual(Path(os.environ["TSA_RESULTS"]), self.repo / "results/asos_final_terrain_v1")
            self.assertEqual(Path.cwd(), self.repo)
        self.assertEqual(result, 0)
        self.assertIn("S08 COMPLETE", text)
        run.assert_called_once_with(["--seed", "11", "--n-boot", "0", "--rounds", "800", "--horizons", "0", "3", "6", "12", "--require-terrain"])

    def test_explicit_directories_are_preserved_for_preflight_and_failures_are_propagated(self):
        values = {"TSA_WORK": "custom/old-work", "TSA_RESULTS": "custom/results", "TSA_HORIZONS": "0,3,6,12"}
        with patch.dict(os.environ, values, clear=True), patch.object(S, "main", return_value=3):
            result, text = self.invoke()
            self.assertEqual(os.environ["TSA_WORK"], values["TSA_WORK"])
            self.assertEqual(os.environ["TSA_RESULTS"], values["TSA_RESULTS"])
        self.assertEqual(result, 3)
        self.assertNotIn("S08 COMPLETE", text)

    def test_missing_terrain_preflight_error_is_not_ignored(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(S, "main", side_effect=ValueError("missing terrain")):
            with self.assertRaisesRegex(ValueError, "missing terrain"):
                self.invoke()

    def test_wrong_or_invalid_horizons_stop_before_training(self):
        for value in ("0,3", "3,0,6,12", "0,nope,6,12"):
            with self.subTest(value=value), patch.dict(os.environ, {"TSA_HORIZONS": value}, clear=True), patch.object(S, "main") as run:
                with self.assertRaisesRegex(SystemExit, "exactly 0,3,6,12"):
                    self.invoke()
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
