import unittest

import numpy as np

try:
    from utils.coordinate_picker import format_pixel_info
except ModuleNotFoundError:
    format_pixel_info = None

try:
    from utils.coordinate_picker import show_coordinate_picker
except ImportError:
    show_coordinate_picker = None


class FormatPixelInfoTest(unittest.TestCase):
    def test_formats_color_pixel_coordinates_and_bgr_value(self):
        self.assertIsNotNone(
            format_pixel_info,
            "utils.coordinate_picker.format_pixel_info ещё не реализована",
        )
        image = np.array([[[10, 20, 30]]], dtype=np.uint8)

        result = format_pixel_info(image, x=0, y=0)

        self.assertEqual(result, "x=0, y=0, BGR=(10, 20, 30)")

    def test_formats_grayscale_pixel_coordinates_and_value(self):
        image = np.array([[127]], dtype=np.uint8)

        try:
            result = format_pixel_info(image, x=0, y=0)
        except TypeError as error:
            self.fail(f"Grayscale-пиксель пока не поддерживается: {error}")

        self.assertEqual(result, "x=0, y=0, gray=127")


class ShowCoordinatePickerTest(unittest.TestCase):
    def test_rejects_missing_image_before_opening_window(self):
        self.assertIsNotNone(
            show_coordinate_picker,
            "utils.coordinate_picker.show_coordinate_picker ещё не реализована",
        )

        with self.assertRaisesRegex(ValueError, "изображение"):
            show_coordinate_picker(None)


if __name__ == "__main__":
    unittest.main()
