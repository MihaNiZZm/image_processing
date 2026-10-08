"""Маркерная сегментация изображений алгоритмом watershed."""

from dataclasses import dataclass

import cv2
import numpy as np

from cv_labs.visualization import to_gray, validate_image


@dataclass(frozen=True)
class WatershedResult:
    """Метки watershed и маска разделяющих границ."""

    labels: np.ndarray
    boundary_mask: np.ndarray

    @property
    def segment_count(self) -> int:
        """Количество foreground-сегментов без фона и границ."""
        return int(np.count_nonzero(np.unique(self.labels) > 1))


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def watershed_segment(
    image: np.ndarray,
    distance_ratio: float = 0.45,
    opening_iterations: int = 2,
    background_dilations: int = 3,
    invert: bool = False,
) -> WatershedResult:
    """Разделить foreground-объекты автоматическими watershed-маркерами."""
    validate_image(image)
    if not 0 < distance_ratio <= 1:
        raise ValueError("distance_ratio должен находиться в диапазоне (0, 1]")
    if not isinstance(opening_iterations, int) or opening_iterations < 0:
        raise ValueError("opening_iterations должен быть неотрицательным целым числом")
    if not isinstance(background_dilations, int) or background_dilations <= 0:
        raise ValueError("background_dilations должен быть положительным целым числом")

    gray = to_gray(image)
    if gray.dtype != np.uint8:
        raise ValueError("Для watershed требуется изображение dtype=uint8")
    threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, threshold_type | cv2.THRESH_OTSU)
    if not binary.any():
        labels = np.zeros(gray.shape, dtype=np.int32)
        return WatershedResult(labels, np.zeros(gray.shape, dtype=bool))

    kernel = np.ones((3, 3), dtype=np.uint8)
    opened = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=opening_iterations,
    )
    if not opened.any():
        labels = np.zeros(gray.shape, dtype=np.int32)
        return WatershedResult(labels, np.zeros(gray.shape, dtype=bool))

    sure_background = cv2.dilate(opened, kernel, iterations=background_dilations)
    distance = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
    maximum = float(distance.max())
    if maximum <= 0:
        labels = np.zeros(gray.shape, dtype=np.int32)
        return WatershedResult(labels, np.zeros(gray.shape, dtype=bool))
    _, sure_foreground = cv2.threshold(distance, distance_ratio * maximum, 255, cv2.THRESH_BINARY)
    sure_foreground = sure_foreground.astype(np.uint8)
    unknown = cv2.subtract(sure_background, sure_foreground)

    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0
    labels = cv2.watershed(_as_bgr(image), markers)
    return WatershedResult(labels, labels == -1)


def draw_watershed_boundaries(
    image: np.ndarray,
    result: WatershedResult,
    color: tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    """Наложить границы watershed на BGR-копию изображения."""
    validate_image(image)
    if result.labels.shape != image.shape[:2] or result.boundary_mask.shape != image.shape[:2]:
        raise ValueError("Размер результата watershed не совпадает с изображением")
    canvas = _as_bgr(image)
    canvas[result.boundary_mask] = color
    return canvas
