import unittest

import cv2
import numpy as np

try:
    from cv_labs.roads import detect_roads, draw_road_overlay, road_color_candidates
except ModuleNotFoundError:
    detect_roads = None
    draw_road_overlay = None
    road_color_candidates = None


class RoadDetectionTest(unittest.TestCase):
    def setUp(self):
        functions = (detect_roads, draw_road_overlay, road_color_candidates)
        self.assertTrue(all(item is not None for item in functions), "cv_labs.roads API отсутствует")
        self.image = np.full((180, 240, 3), (45, 95, 50), dtype=np.uint8)
        self.road_truth = np.zeros(self.image.shape[:2], dtype=np.uint8)
        cv2.line(self.road_truth, (10, 45), (230, 45), 255, 7)
        cv2.line(self.road_truth, (30, 170), (205, 10), 255, 7)
        self.image[self.road_truth > 0] = (175, 178, 175)
        cv2.rectangle(self.image, (190, 120), (225, 155), (180, 180, 180), -1)
        self.building_mask = np.zeros(self.image.shape[:2], dtype=bool)
        self.building_mask[120:156, 190:226] = True

    def test_color_candidates_select_gray_roads_on_green_background(self):
        """Catches using brightness alone and classifying green vegetation as road."""
        candidates = road_color_candidates(self.image, max_saturation=65, min_value=120)

        road_recall = np.mean(candidates[self.road_truth > 0] > 0)
        background = (self.road_truth == 0) & ~self.building_mask
        background_rate = np.mean(candidates[background] > 0)
        self.assertGreater(road_recall, 0.95)
        self.assertLess(background_rate, 0.01)

    def test_directional_filter_keeps_roads_and_rejects_small_building(self):
        """Catches returning every low-saturation roof instead of long road structures."""
        result = detect_roads(
            self.image,
            max_saturation=65,
            min_value=120,
            line_length=21,
            min_component_area=60,
        )

        road_recall = np.mean(result.road_mask[self.road_truth > 0] > 0)
        building_rate = np.mean(result.road_mask[self.building_mask] > 0)
        self.assertGreater(road_recall, 0.55)
        self.assertLess(building_rate, 0.15)
        self.assertEqual(result.road_mask.dtype, np.uint8)
        self.assertEqual(result.road_mask.shape, self.image.shape[:2])

    def test_uniform_vegetation_returns_empty_masks(self):
        """Catches hallucinating roads on a uniform high-saturation scene."""
        vegetation = np.full((60, 80, 3), (40, 90, 45), dtype=np.uint8)

        result = detect_roads(vegetation)

        self.assertFalse(result.candidate_mask.any())
        self.assertFalse(result.linear_mask.any())
        self.assertFalse(result.road_mask.any())

    def test_overlay_returns_copy_and_preserves_source(self):
        """Catches road visualization modifying the satellite image in place."""
        original = self.image.copy()
        result = detect_roads(self.image, max_saturation=65, min_value=120, line_length=21)

        overlay = draw_road_overlay(self.image, result.road_mask)

        self.assertEqual(overlay.shape, self.image.shape)
        self.assertTrue(np.any(overlay[result.road_mask > 0] != original[result.road_mask > 0]))
        np.testing.assert_array_equal(self.image, original)

    def test_invalid_parameters_and_mask_shape_are_rejected(self):
        """Catches invalid HSV bounds and unusable morphology kernels."""
        with self.assertRaises(ValueError):
            road_color_candidates(self.image, max_saturation=256)
        with self.assertRaises(ValueError):
            road_color_candidates(self.image, min_value=-1)
        with self.assertRaises(ValueError):
            detect_roads(self.image, line_length=2)
        with self.assertRaises(ValueError):
            detect_roads(self.image, min_component_area=0)
        with self.assertRaises(ValueError):
            draw_road_overlay(self.image, np.zeros((10, 10), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
