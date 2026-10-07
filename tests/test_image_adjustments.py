import unittest

import numpy as np

try:
    from tasks.gamma_brightness_contrast_sliders import slider_values
except ImportError:
    slider_values = None

try:
    from tasks.gamma_brightness_contrast_sliders import apply_adjustments
except ImportError:
    apply_adjustments = None


class SliderValuesTest(unittest.TestCase):
    def test_decodes_neutral_slider_positions(self):
        self.assertIsNotNone(
            slider_values,
            "slider_values ещё не реализована",
        )

        values = slider_values(
            gamma_position=90,
            contrast_position=100,
            brightness_position=255,
        )

        self.assertEqual(values, (1.0, 1.0, 0))


class ApplyAdjustmentsTest(unittest.TestCase):
    def test_neutral_controls_preserve_image(self):
        self.assertIsNotNone(
            apply_adjustments,
            "apply_adjustments ещё не реализована",
        )
        image = np.array([[[0, 64, 255]]], dtype=np.uint8)

        result = apply_adjustments(
            image,
            gamma=1.0,
            contrast=1.0,
            brightness=0,
        )

        np.testing.assert_array_equal(result, image)

    def test_applies_contrast_and_brightness_with_clipping(self):
        image = np.array([[10, 100, 200]], dtype=np.uint8)

        result = apply_adjustments(
            image,
            gamma=1.0,
            contrast=2.0,
            brightness=-20,
        )

        expected = np.array([[0, 180, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_gamma_above_one_darkens_image_according_to_lab_formula(self):
        image = np.array([[64]], dtype=np.uint8)

        result = apply_adjustments(
            image,
            gamma=2.0,
            contrast=1.0,
            brightness=0,
        )

        expected = np.array([[16]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
