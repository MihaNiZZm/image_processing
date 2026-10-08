import unittest

import cv2
import numpy as np

try:
    from cv_labs.optical_flow import (
        detect_track_points,
        draw_flow_tracks,
        track_lucas_kanade,
    )
except ModuleNotFoundError:
    detect_track_points = None
    draw_flow_tracks = None
    track_lucas_kanade = None


class LucasKanadeTest(unittest.TestCase):
    def setUp(self):
        functions = (detect_track_points, draw_flow_tracks, track_lucas_kanade)
        self.assertTrue(all(item is not None for item in functions), "cv_labs.optical_flow API отсутствует")
        self.frame = np.zeros((140, 180, 3), dtype=np.uint8)
        for y in range(25, 125, 30):
            for x in range(25, 165, 35):
                cv2.rectangle(self.frame, (x - 7, y - 7), (x + 7, y + 7), (255, 255, 255), -1)
                cv2.circle(self.frame, (x, y), 3, (0, 0, 0), -1)

    def test_detected_points_track_known_translation(self):
        """Catches swapped axes or optical flow unrelated to the frame displacement."""
        points = detect_track_points(self.frame, max_corners=120, quality_level=0.01, min_distance=5)
        matrix = np.array([[1, 0, 6], [0, 1, 4]], dtype=np.float32)
        shifted = cv2.warpAffine(self.frame, matrix, (180, 140))

        result = track_lucas_kanade(self.frame, shifted, points, fb_threshold=1.0)

        self.assertGreaterEqual(len(points), 20)
        self.assertGreater(result.survival_rate, 0.8)
        median_displacement = np.median(result.current_points - result.previous_points, axis=0)
        np.testing.assert_allclose(median_displacement, np.array([6.0, 4.0]), atol=0.35)
        self.assertTrue(np.all(result.forward_backward_errors <= 1.0))

    def test_blank_frame_and_empty_points_return_consistent_shapes(self):
        """Catches leaking OpenCV's None outputs when no features exist."""
        blank = np.zeros((60, 80), dtype=np.uint8)
        points = detect_track_points(blank)
        result = track_lucas_kanade(blank, blank, points)

        self.assertEqual(points.shape, (0, 2))
        self.assertEqual(result.previous_points.shape, (0, 2))
        self.assertEqual(result.current_points.shape, (0, 2))
        self.assertEqual(result.forward_backward_errors.shape, (0,))
        self.assertEqual(result.initial_count, 0)
        self.assertEqual(result.survival_rate, 0.0)

    def test_drawing_returns_color_copy_and_preserves_frame(self):
        """Catches trajectory drawing in place on the input frame."""
        points = detect_track_points(self.frame, max_corners=80)
        shifted = cv2.warpAffine(self.frame, np.float32([[1, 0, 3], [0, 1, 2]]), (180, 140))
        result = track_lucas_kanade(self.frame, shifted, points)
        original = shifted.copy()

        drawn = draw_flow_tracks(shifted, result)

        self.assertEqual(drawn.shape, shifted.shape)
        self.assertFalse(np.array_equal(drawn, shifted))
        np.testing.assert_array_equal(shifted, original)

    def test_invalid_parameters_and_shapes_are_rejected(self):
        """Catches cryptic calcOpticalFlowPyrLK assertions for malformed input."""
        with self.assertRaises(ValueError):
            detect_track_points(self.frame, max_corners=0)
        with self.assertRaises(ValueError):
            detect_track_points(self.frame, quality_level=0)
        with self.assertRaises(ValueError):
            track_lucas_kanade(self.frame, self.frame[:100], np.array([[1, 2]], np.float32))
        with self.assertRaises(ValueError):
            track_lucas_kanade(self.frame, self.frame, np.array([1, 2], np.float32))
        with self.assertRaises(ValueError):
            track_lucas_kanade(self.frame, self.frame, np.array([[1, 2]], np.float32), win_size=(10, 0))
        with self.assertRaises(ValueError):
            track_lucas_kanade(self.frame, self.frame, np.array([[1, 2]], np.float32), fb_threshold=0)


if __name__ == "__main__":
    unittest.main()
