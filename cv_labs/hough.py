"""Поиск отрезков вероятностным преобразованием Хафа."""

import cv2
import numpy as np

from cv_labs.contours import detect_edges
from cv_labs.visualization import validate_image


def detect_line_segments(
    image: np.ndarray,
    threshold: int,
    min_line_length: float,
    max_line_gap: float,
    canny_thresholds: tuple[float, float] = (50, 150),
) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть карту Кэнни и массив отрезков shape ``(N, 4)``."""
    if not isinstance(threshold, int) or threshold <= 0:
        raise ValueError("threshold должен быть положительным целым числом")
    if min_line_length <= 0:
        raise ValueError("min_line_length должен быть положительным")
    if max_line_gap < 0:
        raise ValueError("max_line_gap не может быть отрицательным")
    if len(canny_thresholds) != 2:
        raise ValueError("canny_thresholds должен содержать два значения")

    edges = detect_edges(image, canny_thresholds[0], canny_thresholds[1])
    detected = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    if detected is None:
        lines = np.empty((0, 4), dtype=np.int32)
    else:
        lines = np.asarray(detected, dtype=np.int32).reshape(-1, 4)
    return edges, lines


def draw_line_segments(
    image: np.ndarray,
    lines: np.ndarray,
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Нарисовать найденные отрезки на BGR-копии изображения."""
    validate_image(image)
    if not isinstance(lines, np.ndarray) or lines.ndim != 2 or lines.shape[1:] != (4,):
        raise ValueError("lines должен иметь форму (N, 4)")
    if thickness <= 0:
        raise ValueError("thickness должен быть положительным")

    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 1:
        canvas = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = image.copy()

    for x1, y1, x2, y2 in lines:
        cv2.line(
            canvas,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color,
            thickness,
            cv2.LINE_AA,
        )
    return canvas
