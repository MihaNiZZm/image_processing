import unittest

import cv2
import numpy as np

try:
    from cv_labs.features import (
        adjust_brightness_contrast,
        draw_keypoints,
        harris_corners,
        shi_tomasi_corners,
        warp_affine,
        warp_perspective,
    )
except ModuleNotFoundError:
    adjust_brightness_contrast = None
    draw_keypoints = None
    harris_corners = None
    shi_tomasi_corners = None
    warp_affine = None
    warp_perspective = None


class FeatureDetectionTest(unittest.TestCase):
    def setUp(self):
        functions = (
            adjust_brightness_contrast,
            draw_keypoints,
            harris_corners,
            shi_tomasi_corners,
            warp_affine,
            warp_perspective,
        )
        self.assertTrue(all(item is not None for item in functions), "cv_labs.features API отсутствует")
        self.square = np.zeros((80, 80), dtype=np.uint8)
        cv2.rectangle(self.square, (20, 20), (60, 60), 255, thickness=-1)

    def test_both_detectors_find_square_corners(self):
        """Catches swapped coordinates or detectors returning dense/non-point data."""
        harris = harris_corners(self.square, 2, 3, 0.04, 0.01)
        shi_tomasi = shi_tomasi_corners(self.square, 20, 0.01, 5)

        for points in (harris, shi_tomasi):
            self.assertEqual(points.ndim, 2)
            self.assertEqual(points.shape[1], 2)
            self.assertGreaterEqual(len(points), 4)
            self.assertTrue(np.issubdtype(points.dtype, np.integer))

    def test_uniform_image_returns_consistent_empty_points(self):
        """Catches false corners and leaking OpenCV's None result."""
        blank = np.full((40, 40), 127, dtype=np.uint8)

        harris = harris_corners(blank, 2, 3, 0.04, 0.01)
        shi_tomasi = shi_tomasi_corners(blank, 20, 0.01, 5)

        self.assertEqual(harris.shape, (0, 2))
        self.assertEqual(shi_tomasi.shape, (0, 2))

    def test_empty_array_is_rejected(self):
        """Catches passing size-zero arrays into OpenCV."""
        empty = np.array([], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "изображ"):
            harris_corners(empty, 2, 3, 0.04, 0.01)
        with self.assertRaisesRegex(ValueError, "изображ"):
            shi_tomasi_corners(empty, 20, 0.01, 5)

    def test_invalid_detector_parameters_are_rejected(self):
        """Catches invalid Harris and Shi–Tomasi parameter ranges."""
        with self.assertRaises(ValueError):
            harris_corners(self.square, 1, 3, 0.04, 0.01)
        with self.assertRaises(ValueError):
            harris_corners(self.square, 2, 4, 0.04, 0.01)
        with self.assertRaises(ValueError):
            harris_corners(self.square, 2, 3, 0.0, 0.01)
        with self.assertRaises(ValueError):
            harris_corners(self.square, 2, 3, 0.04, 0.0)
        with self.assertRaises(ValueError):
            shi_tomasi_corners(self.square, 0, 0.01, 5)
        with self.assertRaises(ValueError):
            shi_tomasi_corners(self.square, 20, 0.0, 5)
        with self.assertRaises(ValueError):
            shi_tomasi_corners(self.square, 20, 0.01, -1)

    def test_brightness_contrast_is_saturating_and_preserves_input(self):
        """Catches absolute-value wrapping for negative brightness and in-place edits."""
        image = np.array([[10, 100, 250]], dtype=np.uint8)
        original = image.copy()

        neutral = adjust_brightness_contrast(image)
        darker = adjust_brightness_contrast(image, brightness=-20, contrast=1.0)
        brighter = adjust_brightness_contrast(image, brightness=20, contrast=1.0)

        np.testing.assert_array_equal(neutral, image)
        np.testing.assert_array_equal(darker, np.array([[0, 80, 230]], dtype=np.uint8))
        np.testing.assert_array_equal(brighter, np.array([[30, 120, 255]], dtype=np.uint8))
        np.testing.assert_array_equal(image, original)

    def test_warps_keep_canvas_size_and_preserve_source(self):
        """Catches width/height reversal and in-place geometric transforms."""
        image = np.dstack([self.square, self.square, self.square])
        original = image.copy()
        affine_matrix = np.array([[1, 0, 5], [0, 1, 3]], dtype=np.float32)
        perspective_matrix = np.eye(3, dtype=np.float32)

        affine = warp_affine(image, affine_matrix)
        perspective = warp_perspective(image, perspective_matrix)

        self.assertEqual(affine.shape, image.shape)
        self.assertEqual(perspective.shape, image.shape)
        np.testing.assert_array_equal(perspective, image)
        np.testing.assert_array_equal(image, original)

    def test_warps_reject_wrong_matrix_shapes(self):
        """Catches cryptic OpenCV assertions for malformed transform matrices."""
        with self.assertRaisesRegex(ValueError, "matrix"):
            warp_affine(self.square, np.eye(3, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "matrix"):
            warp_perspective(self.square, np.zeros((2, 3), dtype=np.float32))

    def test_keypoint_drawing_returns_a_copy(self):
        """Catches annotations modifying the source or misreading x/y order."""
        image = np.dstack([self.square, self.square, self.square])
        original = image.copy()
        points = np.array([[20, 20], [60, 60]], dtype=np.int32)

        drawn = draw_keypoints(image, points)

        self.assertFalse(np.array_equal(drawn, image))
        np.testing.assert_array_equal(image, original)


if __name__ == "__main__":
    unittest.main()
