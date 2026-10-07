import unittest

import cv2
import numpy as np

try:
    from cv_labs.hough import detect_line_segments, draw_line_segments
except ModuleNotFoundError:
    detect_line_segments = None
    draw_line_segments = None


class HoughLinesTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(detect_line_segments, "cv_labs.hough.detect_line_segments отсутствует")
        self.assertIsNotNone(draw_line_segments, "cv_labs.hough.draw_line_segments отсутствует")

    def test_detects_segments_on_synthetic_lines(self):
        """Catches an incorrectly shaped or discarded HoughLinesP result."""
        scene = np.zeros((128, 128), dtype=np.uint8)
        cv2.line(scene, (10, 30), (118, 30), 255, thickness=2)
        cv2.line(scene, (60, 10), (60, 118), 255, thickness=2)

        edges, lines = detect_line_segments(
            scene,
            threshold=20,
            min_line_length=30,
            max_line_gap=5,
        )

        self.assertEqual(edges.shape, scene.shape)
        self.assertEqual(lines.ndim, 2)
        self.assertEqual(lines.shape[1], 4)
        self.assertEqual(lines.dtype, np.int32)
        self.assertGreater(len(lines), 0)

    def test_blank_image_returns_consistent_empty_shape(self):
        """Catches leaking OpenCV's None result to callers."""
        blank = np.zeros((64, 64), dtype=np.uint8)

        _, lines = detect_line_segments(blank, 20, 20, 5)

        self.assertEqual(lines.shape, (0, 4))
        self.assertEqual(lines.dtype, np.int32)

    def test_invalid_hough_parameters_are_rejected(self):
        """Catches nonsensical accumulator and segment constraints."""
        image = np.zeros((16, 16), dtype=np.uint8)
        invalid_cases = (
            {"threshold": 0, "min_line_length": 1, "max_line_gap": 0},
            {"threshold": 1, "min_line_length": 0, "max_line_gap": 0},
            {"threshold": 1, "min_line_length": 1, "max_line_gap": -1},
        )

        for parameters in invalid_cases:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    detect_line_segments(image, **parameters)

    def test_detection_and_drawing_preserve_source_image(self):
        """Catches in-place edge preprocessing or line annotation."""
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.line(image, (5, 32), (59, 32), (255, 255, 255), thickness=2)
        original = image.copy()

        _, lines = detect_line_segments(image, 10, 20, 3)
        drawn = draw_line_segments(image, lines)

        np.testing.assert_array_equal(image, original)
        self.assertFalse(np.shares_memory(drawn, image))
        self.assertFalse(np.array_equal(drawn, image))

    def test_drawing_rejects_malformed_line_array(self):
        """Catches accepting coordinates without x1,y1,x2,y2 groups."""
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "lines"):
            draw_line_segments(image, np.array([1, 2, 3], dtype=np.int32))


if __name__ == "__main__":
    unittest.main()
