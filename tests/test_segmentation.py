import unittest

import cv2
import numpy as np

try:
    from cv_labs.segmentation import draw_watershed_boundaries, watershed_segment
except ModuleNotFoundError:
    draw_watershed_boundaries = None
    watershed_segment = None


class WatershedSegmentationTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((150, 220, 3), dtype=np.uint8)
        cv2.circle(self.image, (80, 80), 40, (230, 230, 230), -1)
        cv2.circle(self.image, (140, 80), 40, (180, 180, 180), -1)
        cv2.rectangle(self.image, (25, 120), (55, 142), (255, 255, 255), -1)

    def test_touching_objects_are_split_into_multiple_segments(self):
        """Catches using binary connected components without watershed separation."""
        self.assertIsNotNone(watershed_segment, "cv_labs.segmentation API отсутствует")

        result = watershed_segment(self.image, distance_ratio=0.72)

        self.assertEqual(result.labels.shape, self.image.shape[:2])
        self.assertEqual(result.labels.dtype, np.int32)
        self.assertEqual(result.boundary_mask.dtype, bool)
        self.assertGreaterEqual(result.segment_count, 2)
        self.assertTrue(result.boundary_mask.any())

    def test_blank_scene_returns_no_segments(self):
        """Catches inventing watershed regions when no foreground exists."""
        self.assertIsNotNone(watershed_segment, "cv_labs.segmentation API отсутствует")
        blank = np.zeros((60, 80), dtype=np.uint8)

        result = watershed_segment(blank)

        self.assertEqual(result.segment_count, 0)
        self.assertFalse(result.boundary_mask.any())
        np.testing.assert_array_equal(result.labels, np.zeros((60, 80), dtype=np.int32))

    def test_invert_handles_dark_objects_on_light_background(self):
        """Catches applying only bright-on-dark threshold polarity."""
        self.assertIsNotNone(watershed_segment, "cv_labs.segmentation API отсутствует")
        inverted = 255 - self.image

        result = watershed_segment(inverted, distance_ratio=0.72, invert=True)

        self.assertGreaterEqual(result.segment_count, 2)

    def test_boundary_drawing_preserves_source(self):
        """Catches annotating the caller's image in place."""
        self.assertIsNotNone(draw_watershed_boundaries, "cv_labs.segmentation API отсутствует")
        original = self.image.copy()
        result = watershed_segment(self.image, distance_ratio=0.72)

        drawn = draw_watershed_boundaries(self.image, result)

        self.assertEqual(drawn.shape, self.image.shape)
        self.assertTrue(np.any(drawn[result.boundary_mask] != original[result.boundary_mask]))
        np.testing.assert_array_equal(self.image, original)

    def test_invalid_parameters_are_rejected(self):
        """Catches nonsensical morphology and distance-transform settings."""
        self.assertIsNotNone(watershed_segment, "cv_labs.segmentation API отсутствует")
        for ratio in (0, 1.1):
            with self.assertRaises(ValueError):
                watershed_segment(self.image, distance_ratio=ratio)
        with self.assertRaises(ValueError):
            watershed_segment(self.image, opening_iterations=-1)
        with self.assertRaises(ValueError):
            watershed_segment(self.image, background_dilations=0)


if __name__ == "__main__":
    unittest.main()
