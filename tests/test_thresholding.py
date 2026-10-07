import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from cv_labs import (
        adaptive_threshold as public_adaptive_threshold,
        add_gaussian_noise as public_add_gaussian_noise,
        detect_edges as public_detect_edges,
        detect_line_segments as public_detect_line_segments,
        harris_corners as public_harris_corners,
    )
except ImportError:
    public_adaptive_threshold = None
    public_add_gaussian_noise = None
    public_detect_edges = None
    public_detect_line_segments = None
    public_harris_corners = None

try:
    from cv_labs.thresholding import adaptive_threshold, otsu_threshold
    from cv_labs.visualization import load_image, to_gray, to_rgb
except ModuleNotFoundError:
    adaptive_threshold = None
    otsu_threshold = None
    load_image = None
    to_gray = None
    to_rgb = None


class VisualizationHelpersTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(load_image, "cv_labs.visualization.load_image отсутствует")
        self.assertIsNotNone(to_gray, "cv_labs.visualization.to_gray отсутствует")
        self.assertIsNotNone(to_rgb, "cv_labs.visualization.to_rgb отсутствует")

    def test_public_helpers_are_available(self):
        """Catches a missing or renamed public image helper."""
        self.assertIsNotNone(load_image)
        self.assertIsNotNone(to_gray)
        self.assertIsNotNone(to_rgb)

    def test_load_image_reports_missing_path(self):
        """Catches silently returning None for an unreadable path."""
        missing = Path(tempfile.gettempdir()) / "definitely-missing-image.png"

        with self.assertRaisesRegex(FileNotFoundError, "definitely-missing-image"):
            load_image(missing)

    def test_color_conversions_reject_missing_and_empty_images(self):
        """Catches forwarding invalid arrays into OpenCV."""
        for invalid in (None, np.array([], dtype=np.uint8)):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "изображ"):
                    to_gray(invalid)

    def test_color_conversions_have_expected_channel_order_and_shape(self):
        """Catches mixing OpenCV BGR with Matplotlib RGB."""
        bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)

        gray = to_gray(bgr)
        rgb = to_rgb(bgr)

        self.assertEqual(gray.shape, (1, 1))
        np.testing.assert_array_equal(rgb, np.array([[[30, 20, 10]]], dtype=np.uint8))


class ThresholdingTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(otsu_threshold, "cv_labs.thresholding.otsu_threshold отсутствует")
        self.assertIsNotNone(
            adaptive_threshold,
            "cv_labs.thresholding.adaptive_threshold отсутствует",
        )
        ramp = np.tile(np.arange(0, 256, 16, dtype=np.uint8), (32, 2))
        self.color = np.dstack([ramp, ramp, ramp])

    def test_public_threshold_functions_are_available(self):
        """Catches a missing or renamed thresholding API."""
        self.assertIsNotNone(otsu_threshold)
        self.assertIsNotNone(adaptive_threshold)

    def test_threshold_methods_return_binary_grayscale_without_mutation(self):
        """Catches wrong shape/dtype/range or in-place thresholding."""
        original = self.color.copy()
        results = [
            otsu_threshold(self.color),
            adaptive_threshold(self.color, "mean", block_size=3, c=2),
            adaptive_threshold(self.color, "gaussian", block_size=3, c=2),
        ]

        for result in results:
            with self.subTest(result=result):
                self.assertEqual(result.shape, self.color.shape[:2])
                self.assertEqual(result.dtype, np.uint8)
                self.assertTrue(set(np.unique(result)).issubset({0, 255}))
        np.testing.assert_array_equal(self.color, original)

    def test_adaptive_threshold_rejects_even_or_too_small_block_size(self):
        """Catches passing invalid local window sizes to OpenCV."""
        for block_size in (1, 2, 4):
            with self.subTest(block_size=block_size):
                with self.assertRaisesRegex(ValueError, "block_size"):
                    adaptive_threshold(self.color, "mean", block_size, c=2)

    def test_adaptive_threshold_rejects_unknown_method(self):
        """Catches silently choosing a different adaptive algorithm."""
        with self.assertRaisesRegex(ValueError, "method"):
            adaptive_threshold(self.color, "median", block_size=3, c=2)


class PublicApiTest(unittest.TestCase):
    def test_package_exports_main_reusable_operations(self):
        """Catches removing the stable package-level entry points."""
        exports = (
            public_adaptive_threshold,
            public_add_gaussian_noise,
            public_detect_edges,
            public_detect_line_segments,
            public_harris_corners,
        )
        self.assertTrue(all(item is not None for item in exports))


if __name__ == "__main__":
    unittest.main()
