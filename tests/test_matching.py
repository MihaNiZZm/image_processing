import unittest

import cv2
import numpy as np

try:
    from cv_labs.matching import draw_feature_matches, match_orb_images
except ModuleNotFoundError:
    draw_feature_matches = None
    match_orb_images = None


class FeatureMatchingTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((180, 240, 3), dtype=np.uint8)
        for y in range(25, 165, 35):
            for x in range(25, 225, 40):
                cv2.circle(self.image, (x, y), 7, (255, 255, 255), -1)
                cv2.line(self.image, (x - 8, y), (x + 8, y), (0, 180, 255), 2)
        cv2.putText(
            self.image,
            "ORB",
            (65, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 80, 80),
            3,
            cv2.LINE_AA,
        )

    def test_translated_scene_produces_sorted_matches_and_ransac_inliers(self):
        """Catches losing descriptor matches or returning an unrelated homography."""
        self.assertIsNotNone(match_orb_images, "cv_labs.matching API отсутствует")
        matrix = np.array([[1, 0, 9], [0, 1, 6]], dtype=np.float32)
        shifted = cv2.warpAffine(self.image, matrix, (240, 180))

        result = match_orb_images(
            self.image,
            shifted,
            max_features=800,
            ratio_threshold=0.8,
            ransac_reproj_threshold=3.0,
        )

        self.assertGreaterEqual(len(result.matches), 8)
        self.assertEqual(result.inlier_mask.shape, (len(result.matches),))
        self.assertGreaterEqual(int(result.inlier_mask.sum()), 6)
        self.assertEqual(result.homography.shape, (3, 3))
        distances = [match.distance for match in result.matches]
        self.assertEqual(distances, sorted(distances))

    def test_blank_images_return_a_consistent_empty_result(self):
        """Catches leaking OpenCV's None descriptors to the caller."""
        self.assertIsNotNone(match_orb_images, "cv_labs.matching API отсутствует")
        blank = np.zeros((80, 100), dtype=np.uint8)

        result = match_orb_images(blank, blank)

        self.assertEqual(result.matches, ())
        self.assertEqual(result.inlier_mask.shape, (0,))
        self.assertIsNone(result.homography)

    def test_baseline_cross_check_mode_does_not_require_ransac(self):
        """Catches accidentally forcing the improved pipeline in the baseline comparison."""
        self.assertIsNotNone(match_orb_images, "cv_labs.matching API отсутствует")

        result = match_orb_images(self.image, self.image, ratio_threshold=None)

        self.assertGreater(len(result.matches), 0)
        self.assertTrue(result.inlier_mask.all())
        self.assertIsNone(result.homography)

    def test_visualization_returns_a_copy_and_preserves_inputs(self):
        """Catches drawing matches in place on either source image."""
        self.assertIsNotNone(draw_feature_matches, "cv_labs.matching API отсутствует")
        original = self.image.copy()
        result = match_orb_images(self.image, self.image, max_features=400)

        canvas = draw_feature_matches(self.image, self.image, result, inliers_only=True)

        self.assertEqual(canvas.shape[0], self.image.shape[0])
        self.assertEqual(canvas.shape[1], self.image.shape[1] * 2)
        np.testing.assert_array_equal(self.image, original)

    def test_invalid_parameters_are_rejected_before_opencv(self):
        """Catches cryptic OpenCV failures for invalid matcher settings."""
        self.assertIsNotNone(match_orb_images, "cv_labs.matching API отсутствует")
        with self.assertRaises(ValueError):
            match_orb_images(self.image, self.image, max_features=0)
        with self.assertRaises(ValueError):
            match_orb_images(self.image, self.image, ratio_threshold=1.0)
        with self.assertRaises(ValueError):
            match_orb_images(self.image, self.image, ransac_reproj_threshold=0)


if __name__ == "__main__":
    unittest.main()
