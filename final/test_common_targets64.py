import unittest

from final.common_protocol import DEFAULT_TARGETS, DESIGN, DESIGN64, TARGETS64, design_for, validate_targets


class Targets64Tests(unittest.TestCase):
    def test_roster(self):
        self.assertEqual(len(set(TARGETS64)), 64)
        self.assertTrue(set(DEFAULT_TARGETS) <= set(TARGETS64))
        self.assertIn("KR:632132", TARGETS64)      # 강릉 옥천동 replaces 속초 금호동
        self.assertNotIn("KR:632461", TARGETS64)
        self.assertEqual(design_for(TARGETS64), DESIGN64)
        self.assertEqual(design_for(DEFAULT_TARGETS), DESIGN)

    def test_validate(self):
        self.assertEqual(validate_targets(list(TARGETS64)), sorted(TARGETS64))
        bad = list(TARGETS64[:-1]) + ["KR:632461"]
        with self.assertRaises(ValueError):
            validate_targets(bad)


if __name__ == "__main__":
    unittest.main()
