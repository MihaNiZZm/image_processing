"""Классическое выделение светлых линейных дорог на спутниковых снимках."""

from dataclasses import dataclass

import cv2
import numpy as np

from cv_labs.visualization import validate_image


@dataclass(frozen=True)
class RoadDetectionResult:
    """Промежуточные и итоговая маски детектора дорог."""

    candidate_mask: np.ndarray
    linear_mask: np.ndarray
    road_mask: np.ndarray


def road_color_candidates(
    image: np.ndarray,
    max_saturation: int = 70,
    min_value: int = 105,
) -> np.ndarray:
    """Выделить светлые малонасыщенные пиксели дорожного покрытия."""
    validate_image(image)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Для цветовой сегментации требуется BGR/BGRA-изображение")
    if not isinstance(max_saturation, int) or not 0 <= max_saturation <= 255:
        raise ValueError("max_saturation должен находиться в диапазоне [0, 255]")
    if not isinstance(min_value, int) or not 0 <= min_value <= 255:
        raise ValueError("min_value должен находиться в диапазоне [0, 255]")
    bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.shape[2] == 4 else image
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, min_value), (179, max_saturation, 255))


def _line_kernels(length: int) -> tuple[np.ndarray, ...]:
    center = length // 2
    horizontal = np.zeros((length, length), dtype=np.uint8)
    horizontal[center, :] = 1
    vertical = horizontal.T.copy()
    diagonal = np.eye(length, dtype=np.uint8)
    anti_diagonal = np.fliplr(diagonal).copy()
    return horizontal, vertical, diagonal, anti_diagonal


def _filter_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    result = np.zeros_like(mask)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
            result[labels == label] = 255
    return result


def detect_roads(
    image: np.ndarray,
    max_saturation: int = 70,
    min_value: int = 105,
    line_length: int = 17,
    min_component_area: int = 80,
) -> RoadDetectionResult:
    """Оставить протяжённые цветовые кандидаты четырёх направлений."""
    if not isinstance(line_length, int) or line_length < 3 or line_length % 2 == 0:
        raise ValueError("line_length должен быть нечётным целым числом не меньше 3")
    if not isinstance(min_component_area, int) or min_component_area <= 0:
        raise ValueError("min_component_area должен быть положительным целым числом")
    candidates = road_color_candidates(image, max_saturation, min_value)
    candidates = cv2.morphologyEx(
        candidates,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    linear = np.zeros_like(candidates)
    for kernel in _line_kernels(line_length):
        response = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, kernel)
        linear = cv2.bitwise_or(linear, response)
    blob_response = cv2.morphologyEx(
        candidates,
        cv2.MORPH_OPEN,
        np.ones((line_length, line_length), dtype=np.uint8),
    )
    linear = cv2.subtract(linear, blob_response)
    expanded = cv2.dilate(linear, np.ones((5, 5), dtype=np.uint8), iterations=1)
    road_mask = cv2.bitwise_and(expanded, candidates)
    road_mask = cv2.morphologyEx(
        road_mask,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), dtype=np.uint8),
    )
    road_mask = _filter_components(road_mask, min_component_area)
    return RoadDetectionResult(candidates, linear, road_mask)


def draw_road_overlay(
    image: np.ndarray,
    road_mask: np.ndarray,
    color: tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.55,
) -> np.ndarray:
    """Полупрозрачно выделить найденные дороги на копии снимка."""
    validate_image(image)
    if not isinstance(road_mask, np.ndarray) or road_mask.shape != image.shape[:2]:
        raise ValueError("road_mask должен совпадать с пространственным размером изображения")
    if not 0 < alpha <= 1:
        raise ValueError("alpha должен находиться в диапазоне (0, 1]")
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 1:
        canvas = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = image.copy()
    mask = road_mask > 0
    color_layer = np.empty_like(canvas)
    color_layer[:] = color
    canvas[mask] = cv2.addWeighted(canvas[mask], 1 - alpha, color_layer[mask], alpha, 0)
    return canvas
