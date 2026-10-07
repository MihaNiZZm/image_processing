import unittest

import cv2
import numpy as np

try:
    from cv_labs.filtering import (
        add_gaussian_noise,
        add_uniform_noise,
        apply_custom_kernel,
        calculate_psnr,
        gaussian_filter,
        laplacian_edges,
        median_filter,
        sobel_edges,
    )
except ModuleNotFoundError:
    add_gaussian_noise = None
    add_uniform_noise = None
    apply_custom_kernel = None
    calculate_psnr = None
    gaussian_filter = None
    laplacian_edges = None
    median_filter = None
    sobel_edges = None


class FilteringTest(unittest.TestCase):
    def setUp(self):
        functions = (
            add_gaussian_noise,
            add_uniform_noise,
            apply_custom_kernel,
            calculate_psnr,
            gaussian_filter,
            laplacian_edges,
            median_filter,
            sobel_edges,
        )
        self.assertTrue(all(function is not None for function in functions), "cv_labs.filtering API отсутствует")
        self.image = np.full((32, 32, 3), 128, dtype=np.uint8)

    def test_noise_is_reproducible_for_same_seed_and_changes_for_another_seed(self):
        """Catches ignoring the explicit random seed."""
        noise_functions = (
            lambda seed: add_uniform_noise(self.image, amplitude=30, seed=seed),
            lambda seed: add_gaussian_noise(self.image, mean=0, stddev=25, seed=seed),
        )

        for make_noise in noise_functions:
            with self.subTest(make_noise=make_noise):
                np.testing.assert_array_equal(make_noise(42), make_noise(42))
                self.assertFalse(np.array_equal(make_noise(42), make_noise(43)))

    def test_noise_clips_to_uint8_and_preserves_input(self):
        """Catches uint8 overflow and accidental in-place edits."""
        extremes = np.array([[0, 255]], dtype=np.uint8)
        original = extremes.copy()

        uniform = add_uniform_noise(extremes, amplitude=255, seed=7)
        gaussian = add_gaussian_noise(extremes, mean=0, stddev=500, seed=7)

        self.assertEqual(uniform.dtype, np.uint8)
        self.assertEqual(gaussian.dtype, np.uint8)
        self.assertGreaterEqual(int(uniform.min()), 0)
        self.assertLessEqual(int(uniform.max()), 255)
        self.assertGreaterEqual(int(gaussian.min()), 0)
        self.assertLessEqual(int(gaussian.max()), 255)
        np.testing.assert_array_equal(extremes, original)

    def test_noise_rejects_negative_scale(self):
        """Catches invalid random-distribution parameters."""
        with self.assertRaisesRegex(ValueError, "amplitude"):
            add_uniform_noise(self.image, amplitude=-1, seed=1)
        with self.assertRaisesRegex(ValueError, "stddev"):
            add_gaussian_noise(self.image, mean=0, stddev=-1, seed=1)

    def test_filters_preserve_shape_dtype_and_input(self):
        """Catches filters returning incompatible arrays or mutating the source."""
        source = self.image.copy()
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        results = (
            gaussian_filter(self.image, 3),
            median_filter(self.image, 3),
            apply_custom_kernel(self.image, kernel),
        )

        for result in results:
            self.assertEqual(result.shape, self.image.shape)
            self.assertEqual(result.dtype, self.image.dtype)
        np.testing.assert_array_equal(self.image, source)

    def test_filters_reject_invalid_kernel_sizes(self):
        """Catches forwarding zero/even kernels to OpenCV."""
        for kernel_size in (0, 2, 4):
            with self.subTest(kernel_size=kernel_size):
                with self.assertRaisesRegex(ValueError, "kernel_size"):
                    gaussian_filter(self.image, kernel_size)
                with self.assertRaisesRegex(ValueError, "kernel_size"):
                    median_filter(self.image, kernel_size)
                with self.assertRaisesRegex(ValueError, "kernel_size"):
                    sobel_edges(self.image, kernel_size)
                with self.assertRaisesRegex(ValueError, "kernel_size"):
                    laplacian_edges(self.image, kernel_size)

    def test_edge_filters_find_a_synthetic_rectangle(self):
        """Catches a zero or incorrectly converted derivative result."""
        scene = np.zeros((64, 64), dtype=np.uint8)
        cv2.rectangle(scene, (16, 16), (48, 48), 255, thickness=-1)

        sobel = sobel_edges(scene, kernel_size=3)
        laplacian = laplacian_edges(scene, kernel_size=3)

        for result in (sobel, laplacian):
            self.assertEqual(result.shape, scene.shape)
            self.assertEqual(result.dtype, np.uint8)
            self.assertGreater(cv2.countNonZero(result), 0)

    def test_psnr_distinguishes_identical_and_changed_images(self):
        """Catches an incorrect quality metric direction or scale."""
        changed = self.image.copy()
        changed[0, 0] = 0

        identical_score = calculate_psnr(self.image, self.image.copy())
        changed_score = calculate_psnr(self.image, changed)

        self.assertTrue(np.isinf(identical_score))
        self.assertTrue(np.isfinite(changed_score))
        self.assertGreater(changed_score, 0)


if __name__ == "__main__":
    unittest.main()
