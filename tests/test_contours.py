import unittest

import cv2
import numpy as np

try:
    from cv_labs.contours import (
        ObjectMeasurement,
        classify_object_size,
        detect_edges,
        draw_all_contours,
        draw_object_measurement,
        find_external_contours,
        select_largest_object,
    )
except ModuleNotFoundError:
    ObjectMeasurement = None
    classify_object_size = None
    detect_edges = None
    draw_all_contours = None
    draw_object_measurement = None
    find_external_contours = None
    select_largest_object = None


def rectangle_contour(x1, y1, x2, y2):
    return np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)


class ContoursTest(unittest.TestCase):
    def setUp(self):
        functions = (
            ObjectMeasurement,
            classify_object_size,
            detect_edges,
            draw_all_contours,
            draw_object_measurement,
            find_external_contours,
            select_largest_object,
        )
        self.assertTrue(all(item is not None for item in functions), "cv_labs.contours API отсутствует")

    def test_size_boundaries_match_assignment_categories(self):
        """Catches off-by-one errors at the 5% and 20% boundaries."""
        cases = (
            (0.049, "маленький"),
            (0.05, "средний"),
            (0.20, "средний"),
            (0.201, "большой"),
        )

        for ratio, expected in cases:
            with self.subTest(ratio=ratio):
                self.assertEqual(classify_object_size(ratio), expected)

    def test_canny_returns_grayscale_edges_without_mutating_input(self):
        """Catches channel leakage and in-place preprocessing."""
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.rectangle(image, (16, 16), (48, 48), (255, 255, 255), thickness=-1)
        original = image.copy()

        edges = detect_edges(image, low_threshold=50, high_threshold=150, blur_size=3)

        self.assertEqual(edges.shape, image.shape[:2])
        self.assertEqual(edges.dtype, np.uint8)
        self.assertGreater(cv2.countNonZero(edges), 0)
        np.testing.assert_array_equal(image, original)

    def test_canny_rejects_invalid_thresholds_and_blur(self):
        """Catches invalid Canny configuration before OpenCV assertions."""
        image = np.zeros((10, 10), dtype=np.uint8)
        with self.assertRaises(ValueError):
            detect_edges(image, 100, 50)
        with self.assertRaisesRegex(ValueError, "blur_size"):
            detect_edges(image, 50, 100, blur_size=2)

    def test_empty_scene_has_no_contours_or_selected_object(self):
        """Catches treating absence of an object as an exception."""
        edges = np.zeros((40, 40), dtype=np.uint8)

        contours = find_external_contours(edges)

        self.assertEqual(contours, [])
        self.assertIsNone(select_largest_object(contours, edges.shape))

    def test_full_image_frame_is_excluded_from_object_selection(self):
        """Catches classifying the image border as the main object."""
        frame = rectangle_contour(0, 0, 99, 99)
        object_contour = rectangle_contour(20, 20, 50, 50)

        selected = select_largest_object([frame, object_contour], (100, 100), border_tolerance=2)

        self.assertIsNotNone(selected)
        np.testing.assert_array_equal(selected.contour, object_contour)

    def test_largest_valid_contour_is_measured(self):
        """Catches selecting by bounding box or computing ratio from wrong dimensions."""
        small = rectangle_contour(5, 5, 15, 15)
        large = rectangle_contour(20, 20, 50, 50)

        selected = select_largest_object([small, large], (100, 100))

        self.assertEqual(selected.bounding_box, (20, 20, 31, 31))
        self.assertEqual(selected.area, 900.0)
        self.assertAlmostEqual(selected.area_ratio, 0.09)
        self.assertEqual(selected.size_label, "средний")

    def test_drawing_returns_changed_copy_and_preserves_source(self):
        """Catches annotation functions editing the caller's image."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        contour = rectangle_contour(20, 20, 50, 50)
        measurement = ObjectMeasurement(contour, (20, 20, 31, 31), 900.0, 0.09, "средний")
        original = image.copy()

        all_drawn = draw_all_contours(image, [contour])
        selected_drawn = draw_object_measurement(image, measurement)

        self.assertFalse(np.array_equal(all_drawn, image))
        self.assertFalse(np.array_equal(selected_drawn, image))
        np.testing.assert_array_equal(image, original)


if __name__ == "__main__":
    unittest.main()
