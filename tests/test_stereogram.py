import unittest

import numpy as np

try:
    from cv_labs.stereogram import (
        generate_autostereogram,
        shape_depth_map,
        text_depth_map,
    )
except ModuleNotFoundError:
    generate_autostereogram = None
    shape_depth_map = None
    text_depth_map = None


class AutostereogramTest(unittest.TestCase):
    def setUp(self):
        functions = (generate_autostereogram, shape_depth_map, text_depth_map)
        self.assertTrue(all(item is not None for item in functions), "cv_labs.stereogram API отсутствует")

    def test_shape_depth_map_has_requested_geometry_and_range(self):
        """Catches swapped image dimensions or drawing outside normalized depth."""
        depth = shape_depth_map((80, 120), shape="circle", depth=0.8)

        self.assertEqual(depth.shape, (80, 120))
        self.assertEqual(depth.dtype, np.float32)
        self.assertAlmostEqual(float(depth[40, 60]), 0.8, places=5)
        self.assertEqual(float(depth[0, 0]), 0.0)
        self.assertGreaterEqual(float(depth.min()), 0.0)
        self.assertLessEqual(float(depth.max()), 1.0)

    def test_text_depth_map_contains_visible_foreground(self):
        """Catches text placed outside the canvas or returned as an empty map."""
        depth = text_depth_map("CV", (100, 220), depth=1.0)

        self.assertEqual(depth.shape, (100, 220))
        self.assertGreater(np.count_nonzero(depth), 100)
        self.assertEqual(float(depth.max()), 1.0)

    def test_flat_depth_repeats_seed_pattern_exactly(self):
        """Catches a generator that produces random noise without stereogram repetition."""
        depth = np.zeros((36, 130), dtype=np.float32)

        stereo = generate_autostereogram(depth, pattern_width=30, max_disparity=8, seed=11)

        self.assertEqual(stereo.shape, (36, 130, 3))
        self.assertEqual(stereo.dtype, np.uint8)
        np.testing.assert_array_equal(stereo[:, 30:], stereo[:, :-30])

    def test_depth_changes_local_repetition_and_seed_is_deterministic(self):
        """Catches ignoring the depth map or the reproducibility seed."""
        depth = shape_depth_map((50, 150), shape="rectangle", depth=1.0)

        first = generate_autostereogram(depth, pattern_width=36, max_disparity=10, seed=5)
        second = generate_autostereogram(depth, pattern_width=36, max_disparity=10, seed=5)
        other = generate_autostereogram(depth, pattern_width=36, max_disparity=10, seed=6)

        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))
        mask = depth[:, 36:] > 0
        periodic_equal = np.all(first[:, 36:] == first[:, :-36], axis=2)
        self.assertTrue(np.any(~periodic_equal[mask]))

    def test_invalid_depth_and_geometry_settings_are_rejected(self):
        """Catches source indices that could point forward or outside the pattern."""
        with self.assertRaises(ValueError):
            generate_autostereogram(np.array([[1.2]], dtype=np.float32))
        with self.assertRaises(ValueError):
            generate_autostereogram(np.zeros((5, 5), dtype=np.float32), pattern_width=8, max_disparity=8)
        with self.assertRaises(ValueError):
            shape_depth_map((20, 20), shape="hexagon")
        with self.assertRaises(ValueError):
            text_depth_map("", (20, 20))


if __name__ == "__main__":
    unittest.main()
