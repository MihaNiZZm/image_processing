"""Глобальная и адаптивная бинаризация изображений."""

from typing import Literal

import cv2
import numpy as np

from cv_labs.visualization import to_gray


AdaptiveMethod = Literal["mean", "gaussian"]


def otsu_threshold(image: np.ndarray) -> np.ndarray:
    """Выполнить глобальную бинаризацию с автоматическим порогом Оцу."""
    gray = to_gray(image)
    if gray.dtype != np.uint8:
        raise ValueError("Для бинаризации требуется изображение dtype=uint8")
    _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result


def adaptive_threshold(
    image: np.ndarray,
    method: AdaptiveMethod,
    block_size: int,
    c: float,
) -> np.ndarray:
    """Выполнить локальную mean- или gaussian-бинаризацию."""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size должен быть нечётным целым числом не меньше 3")

    methods = {
        "mean": cv2.ADAPTIVE_THRESH_MEAN_C,
        "gaussian": cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    }
    if method not in methods:
        raise ValueError("method должен быть 'mean' или 'gaussian'")

    gray = to_gray(image)
    if gray.dtype != np.uint8:
        raise ValueError("Для бинаризации требуется изображение dtype=uint8")
    return cv2.adaptiveThreshold(
        gray,
        255,
        methods[method],
        cv2.THRESH_BINARY,
        block_size,
        c,
    )
