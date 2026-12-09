"""Hardware-independent device policy tests; real MPS training is a separate probe."""
from contextlib import ExitStack
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class TorchDeviceTests(unittest.TestCase):
    def choose(self, cuda, mps, env="", explicit=None):
        from final import model_cd as M
        with ExitStack() as stack:
            stack.enter_context(patch.dict(M.os.environ, {"TSA_TORCH_DEVICE": env}))
            stack.enter_context(patch.object(M.torch.cuda, "is_available", return_value=cuda))
            stack.enter_context(patch.object(M.torch.backends.mps, "is_available", return_value=mps))
            return M.select_device(explicit)

    def test_automatic_cuda_mps_cpu_priority(self):
        self.assertEqual(self.choose(True, True), "cuda")
        self.assertEqual(self.choose(False, True), "mps")
        self.assertEqual(self.choose(False, False), "cpu")

    def test_explicit_argument_precedes_environment(self):
        self.assertEqual(self.choose(True, True, env="mps", explicit="cpu"), "cpu")
        self.assertEqual(self.choose(True, True, env="cpu", explicit="cuda:0"), "cuda:0")

    def test_environment_can_force_cpu_or_mps(self):
        self.assertEqual(self.choose(True, True, env="cpu"), "cpu")
        self.assertEqual(self.choose(False, True, env="mps"), "mps")

    def test_unavailable_explicit_accelerator_is_not_silently_replaced(self):
        with self.assertRaisesRegex(RuntimeError, "MPS.*unavailable"):
            self.choose(False, False, env="mps")
        with self.assertRaisesRegex(RuntimeError, "CUDA.*unavailable"):
            self.choose(False, False, env="cuda")


if __name__ == "__main__":
    unittest.main()
