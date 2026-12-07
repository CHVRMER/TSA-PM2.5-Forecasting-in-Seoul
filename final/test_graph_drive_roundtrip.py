"""Real small DCRNN -> offline Drive -> different directory -> exact resume."""
from contextlib import redirect_stdout
import io
import unittest

import numpy as np
from final import test_graph_disk_safety as graph_fixture
TORCH_AVAILABLE = graph_fixture.TORCH_AVAILABLE
from final.test_drive_backup import FakeDrive


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required")
class GraphDriveRoundtripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        graph_fixture.GraphDiskSafetyTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        graph_fixture.GraphDiskSafetyTests.tearDownClass.__func__(cls)

    def setUp(self):
        graph_fixture.GraphDiskSafetyTests.setUp(self)

    def test_published_epoch_restores_in_different_results_path_and_matches_continuous(self):
        options = dict(seed=11, epochs=4, bs=3, checkpoint_context={"stage": "outer_refit", "model": "D"})
        # The model without persistence is the numerical reference.
        baseline = self.M.Runner("D", device="cpu").fit(self.samples, None, 11, epochs=4, bs=3)
        prediction = baseline.predict(self.samples)
        expected_rng = self.torch.get_rng_state().clone()
        source = self.root / "server-one" / "results"
        drive = FakeDrive(source, self.root / "offline-drive", every_epochs=1)
        def power_loss(path, metadata):
            drive.on_checkpoint(path, metadata)
            if metadata["epoch"] == 2:
                raise RuntimeError("simulated server destruction after verified upload")
        with redirect_stdout(io.StringIO()):
            drive.preflight()
            with self.assertRaisesRegex(RuntimeError, "server destruction"):
                self.M.Runner("D", device="cpu").fit(self.samples, None,
                    checkpoint_dir=source / "graph_training", on_checkpoint=power_loss, **options)
            destination = self.root / "server-two" / "different-results-path"
            drive.restore(destination)
            observed = []
            restored = self.M.Runner("D", device="cpu").fit(self.samples, None,
                checkpoint_dir=destination / "graph_training",
                on_checkpoint=lambda path, info: observed.append(info), **options)
        self.assertTrue(observed[0]["restored"])
        self.assertEqual(observed[0]["epoch"], 2)
        self.assertEqual([info["epoch"] for info in observed], [2, 3, 4])
        self.assertEqual(restored.completed_epochs, 4)
        np.testing.assert_array_equal(prediction, restored.predict(self.samples))
        self.assertTrue(self.torch.equal(expected_rng, self.torch.get_rng_state()))
        for key, value in baseline.net.state_dict().items():
            self.assertTrue(self.torch.equal(value, restored.net.state_dict()[key]), key)
        loaded = self.M.Runner.load_checkpoint(restored.checkpoint_path, device="cpu")
        np.testing.assert_array_equal(prediction, loaded.predict(self.samples))


if __name__ == "__main__":
    unittest.main()
