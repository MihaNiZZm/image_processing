"""Детектор Кэнни, внешние контуры и оценка размера объекта."""

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from cv_labs.visualization import to_gray, validate_image


@dataclass(frozen=True)
class ObjectMeasurement:
    """Геометрические характеристики выбранного объекта."""

    contour: np.ndarray
    bounding_box: tuple[int, int, int, int]
    area: float
    area_ratio: float
    size_label: str


def detect_edges(
    image: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    blur_size: int = 5,
) -> np.ndarray:
    """Сгладить изображение и получить бинарную карту границ Кэнни."""
    if low_threshold < 0 or high_threshold > 255 or low_threshold >= high_threshold:
        raise ValueError("Пороги Canny должны удовлетворять 0 <= low < high <= 255")
    if not isinstance(blur_size, int) or blur_size < 1 or blur_size % 2 == 0:
        raise ValueError("blur_size должен быть положительным нечётным целым числом")
    gray = to_gray(image)
    if gray.dtype != np.uint8:
        raise ValueError("Для Canny требуется изображение dtype=uint8")
    blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    return cv2.Canny(blurred, low_threshold, high_threshold)


def find_external_contours(edge_image: np.ndarray) -> list[np.ndarray]:
    """Найти только внешние контуры на бинарной карте границ."""
    validate_image(edge_image)
    if edge_image.ndim != 2 or edge_image.dtype != np.uint8:
        raise ValueError("edge_image должен быть двумерным uint8-массивом")
    contours, _ = cv2.findContours(
        edge_image.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    return list(contours)


def classify_object_size(area_ratio: float) -> str:
    """Классифицировать объект по доле его площади в изображении."""
    if not 0 <= area_ratio <= 1:
        raise ValueError("area_ratio должен находиться в диапазоне [0, 1]")
    if area_ratio < 0.05:
        return "маленький"
    if area_ratio <= 0.20:
        return "средний"
    return "большой"


def _is_image_frame(
    bounding_box: tuple[int, int, int, int],
    width: int,
    height: int,
    tolerance: int,
) -> bool:
    x, y, box_width, box_height = bounding_box
    return (
        x <= tolerance
        and y <= tolerance
        and x + box_width >= width - tolerance
        and y + box_height >= height - tolerance
    )


def select_largest_object(
    contours: Sequence[np.ndarray],
    image_shape: tuple[int, ...],
    border_tolerance: int = 2,
) -> ObjectMeasurement | None:
    """Выбрать крупнейший положительный контур, не являющийся рамкой."""
    if len(image_shape) < 2 or image_shape[0] <= 0 or image_shape[1] <= 0:
        raise ValueError("image_shape должен содержать положительные height и width")
    if border_tolerance < 0:
        raise ValueError("border_tolerance не может быть отрицательным")
    height, width = image_shape[:2]
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        bounding_box = cv2.boundingRect(contour)
        if area <= 0 or _is_image_frame(bounding_box, width, height, border_tolerance):
            continue
        candidates.append((area, contour, bounding_box))

    if not candidates:
        return None

    area, contour, bounding_box = max(candidates, key=lambda item: item[0])
    area_ratio = area / float(height * width)
    return ObjectMeasurement(
        contour=contour.copy(),
        bounding_box=bounding_box,
        area=area,
        area_ratio=area_ratio,
        size_label=classify_object_size(area_ratio),
    )


def _drawing_canvas(image: np.ndarray) -> np.ndarray:
    validate_image(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def draw_all_contours(
    image: np.ndarray,
    contours: Sequence[np.ndarray],
) -> np.ndarray:
    """Нарисовать все контуры зелёным на копии изображения."""
    canvas = _drawing_canvas(image)
    cv2.drawContours(canvas, list(contours), -1, (0, 255, 0), 2, cv2.LINE_AA)
    return canvas


def draw_object_measurement(
    image: np.ndarray,
    measurement: ObjectMeasurement,
) -> np.ndarray:
    """Нарисовать выбранный контур, bounding box и численную подпись."""
    canvas = _drawing_canvas(image)
    cv2.drawContours(canvas, [measurement.contour], -1, (0, 255, 0), 3, cv2.LINE_AA)
    x, y, width, height = measurement.bounding_box
    cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), (0, 0, 255), 2)
    label = f"area={measurement.area_ratio:.1%}"
    cv2.putText(
        canvas,
        label,
        (x, max(18, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return canvas
