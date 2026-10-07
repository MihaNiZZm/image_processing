"""Добавление шума, пространственная фильтрация и выделение границ."""

import cv2
import numpy as np

from cv_labs.visualization import to_gray, validate_image


def _require_uint8(image: np.ndarray) -> None:
    validate_image(image)
    if image.dtype != np.uint8:
        raise ValueError("Для этой операции требуется изображение dtype=uint8")


def _validate_odd_kernel(kernel_size: int, *, minimum: int = 1) -> None:
    if not isinstance(kernel_size, int) or kernel_size < minimum or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size должен быть нечётным целым числом не меньше {minimum}"
        )


def add_uniform_noise(
    image: np.ndarray,
    amplitude: float,
    seed: int,
) -> np.ndarray:
    """Добавить равномерный шум из диапазона ``[-amplitude, amplitude]``."""
    _require_uint8(image)
    if amplitude < 0:
        raise ValueError("amplitude не может быть отрицательной")
    generator = np.random.default_rng(seed)
    noise = generator.uniform(-amplitude, amplitude, size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_gaussian_noise(
    image: np.ndarray,
    mean: float,
    stddev: float,
    seed: int,
) -> np.ndarray:
    """Добавить гауссов шум с заданными средним и стандартным отклонением."""
    _require_uint8(image)
    if stddev < 0:
        raise ValueError("stddev не может быть отрицательным")
    generator = np.random.default_rng(seed)
    noise = generator.normal(mean, stddev, size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def gaussian_filter(
    image: np.ndarray,
    kernel_size: int,
    sigma: float = 0,
) -> np.ndarray:
    """Сгладить изображение гауссовым фильтром."""
    _require_uint8(image)
    _validate_odd_kernel(kernel_size)
    if sigma < 0:
        raise ValueError("sigma не может быть отрицательной")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def median_filter(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Сгладить изображение медианным фильтром."""
    _require_uint8(image)
    _validate_odd_kernel(kernel_size, minimum=3)
    return cv2.medianBlur(image, kernel_size)


def apply_custom_kernel(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Применить произвольное двумерное ядро через ``cv2.filter2D``."""
    _require_uint8(image)
    if not isinstance(kernel, np.ndarray) or kernel.ndim != 2 or kernel.size == 0:
        raise ValueError("kernel должен быть непустой двумерной матрицей")
    if not np.isfinite(kernel).all():
        raise ValueError("kernel должен содержать только конечные числа")
    return cv2.filter2D(image, ddepth=-1, kernel=kernel.astype(np.float32))


def sobel_edges(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Вернуть нормализованный модуль градиента Собеля."""
    _require_uint8(image)
    _validate_odd_kernel(kernel_size)
    if kernel_size > 7:
        raise ValueError("kernel_size для Sobel не может быть больше 7")
    gray = to_gray(image)
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=kernel_size)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=kernel_size)
    magnitude = cv2.magnitude(gradient_x, gradient_y)
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def laplacian_edges(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Вернуть абсолютное значение лапласиана как uint8."""
    _require_uint8(image)
    _validate_odd_kernel(kernel_size)
    if kernel_size > 31:
        raise ValueError("kernel_size для Laplacian не может быть больше 31")
    gray = to_gray(image)
    response = cv2.Laplacian(gray, cv2.CV_32F, ksize=kernel_size)
    return cv2.convertScaleAbs(response)


def calculate_psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Вычислить PSNR; для идентичных массивов вернуть бесконечность."""
    _require_uint8(reference)
    _require_uint8(candidate)
    if reference.shape != candidate.shape:
        raise ValueError("reference и candidate должны иметь одинаковую форму")
    if np.array_equal(reference, candidate):
        return float("inf")
    return float(cv2.PSNR(reference, candidate))
