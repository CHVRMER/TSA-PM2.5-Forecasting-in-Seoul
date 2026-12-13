"""No dataset reads or analysis execution: output isolation and saved split guards."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("common64_output_contract", Path(__file__).with_name("output_contract.py"))
O = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(O)


class OutputContractTests(unittest.TestCase):
    def test_r1_default_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            self.assertEqual(O.output_directory(here, {"model_source":"local_R1"}), here.resolve()/"outputs_local_r1")
            self.assertEqual(list(here.iterdir()), [])

    def test_legacy_default_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(O.output_directory(tmp, {}), Path(tmp).resolve()/"outputs")

    def test_r1_rejects_historical_directory_and_ancestors(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            for path in [here/"outputs", here/"outputs/new", here]:
                with self.subTest(path=path), self.assertRaisesRegex(ValueError,"separate output"):
                    O.output_directory(here,{"model_source":"local_R1"},path)

    def test_explicit_fresh_directory_is_allowed_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/"new_review"
            self.assertEqual(O.output_directory(tmp,{"model_source":"local_R1"},target),target.resolve())
            self.assertFalse(target.exists())

    def fixture(self, root):
        root = Path(root)
        (root/"final").mkdir()
        (root/"evidence").mkdir()
        split = {"train_keys":["T"], "validation_keys":["V"], "outer_train_keys":["T","V"],
                 "excluded":["E","V"], "train_years":[2021,2022], "validation_year":2023}
        metadata = {"model_source":"local_R1", "targets":["E"], "split_file":"../evidence/internal_validation_split.json",
                    "split_counts":{"train_keys":1,"validation_keys":1,"outer_train_keys":2}}
        path = root/"evidence/internal_validation_split.json"
        path.write_text(json.dumps(split),encoding="utf8")
        return root/"final/meta.json", metadata, path, split

    def test_actual_split_is_hashed_and_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,meta,_,_ = self.fixture(tmp)
            result = O.saved_split_evidence(path,meta)
            self.assertEqual(result["status"],"actual_saved_split_verified")
            self.assertEqual(len(result["actual_split_sha256"]),64)

    def test_target_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,meta,saved,split = self.fixture(tmp)
            split["train_keys"] = ["E"]
            saved.write_text(json.dumps(split),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"overlap"):
                O.saved_split_evidence(path,meta)

    def test_saved_split_count_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,meta,_,_ = self.fixture(tmp)
            meta["split_counts"]["train_keys"] = 2
            with self.assertRaisesRegex(ValueError,"counts differ"):
                O.saved_split_evidence(path,meta)


if __name__ == "__main__":
    unittest.main()
