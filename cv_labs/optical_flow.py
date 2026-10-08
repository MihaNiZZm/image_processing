"""Разреженный оптический поток Лукаса–Канаде с обратной проверкой."""

from dataclasses import dataclass

import cv2
import numpy as np

from cv_labs.visualization import to_gray, validate_image


@dataclass(frozen=True)
class OpticalFlowResult:
    """Надёжные траектории между двумя кадрами."""

    previous_points: np.ndarray
    current_points: np.ndarray
    errors: np.ndarray
    forward_backward_errors: np.ndarray
    initial_count: int

    @property
    def survival_rate(self) -> float:
        """Доля исходных точек, прошедших все проверки."""
        return 0.0 if self.initial_count == 0 else len(self.current_points) / self.initial_count


def _empty_result(initial_count: int = 0) -> OpticalFlowResult:
    points = np.empty((0, 2), dtype=np.float32)
    values = np.empty((0,), dtype=np.float32)
    return OpticalFlowResult(points, points.copy(), values, values.copy(), initial_count)


def detect_track_points(
    image: np.ndarray,
    max_corners: int = 250,
    quality_level: float = 0.01,
    min_distance: float = 7.0,
    block_size: int = 7,
) -> np.ndarray:
    """Найти Shi–Tomasi-точки для последующего отслеживания."""
    validate_image(image)
    if not isinstance(max_corners, int) or max_corners <= 0:
        raise ValueError("max_corners должен быть положительным целым числом")
    if not 0 < quality_level <= 1:
        raise ValueError("quality_level должен находиться в диапазоне (0, 1]")
    if not np.isfinite(min_distance) or min_distance < 0:
        raise ValueError("min_distance должен быть конечным неотрицательным числом")
    if not isinstance(block_size, int) or block_size < 2:
        raise ValueError("block_size должен быть целым числом не меньше 2")
    gray = to_gray(image)
    if gray.dtype != np.uint8:
        raise ValueError("Для optical flow требуется изображение dtype=uint8")
    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        blockSize=block_size,
    )
    if points is None:
        return np.empty((0, 2), dtype=np.float32)
    return points.reshape(-1, 2).astype(np.float32)


def track_lucas_kanade(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    points: np.ndarray,
    win_size: tuple[int, int] = (21, 21),
    max_level: int = 3,
    fb_threshold: float = 1.5,
) -> OpticalFlowResult:
    """Отследить точки и отфильтровать их forward–backward проверкой."""
    validate_image(previous_frame)
    validate_image(current_frame)
    if previous_frame.shape[:2] != current_frame.shape[:2]:
        raise ValueError("Кадры должны иметь одинаковый размер")
    if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1:] != (2,):
        raise ValueError("points должен иметь форму (N, 2)")
    if not np.isfinite(points).all():
        raise ValueError("points должен содержать только конечные координаты")
    if (
        not isinstance(win_size, tuple)
        or len(win_size) != 2
        or not all(isinstance(value, int) and value > 0 for value in win_size)
    ):
        raise ValueError("win_size должен содержать два положительных целых числа")
    if not isinstance(max_level, int) or max_level < 0:
        raise ValueError("max_level должен быть неотрицательным целым числом")
    if not np.isfinite(fb_threshold) or fb_threshold <= 0:
        raise ValueError("fb_threshold должен быть положительным")
    if len(points) == 0:
        return _empty_result()

    previous_gray = to_gray(previous_frame)
    current_gray = to_gray(current_frame)
    if previous_gray.dtype != np.uint8 or current_gray.dtype != np.uint8:
        raise ValueError("Для optical flow требуются кадры dtype=uint8")
    source = points.astype(np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    tracked, forward_status, forward_errors = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        source,
        None,
        winSize=win_size,
        maxLevel=max_level,
        criteria=criteria,
    )
    if tracked is None or forward_status is None:
        return _empty_result(len(points))
    backtracked, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        current_gray,
        previous_gray,
        tracked,
        None,
        winSize=win_size,
        maxLevel=max_level,
        criteria=criteria,
    )
    if backtracked is None or backward_status is None:
        return _empty_result(len(points))

    source_flat = source.reshape(-1, 2)
    tracked_flat = tracked.reshape(-1, 2)
    backtracked_flat = backtracked.reshape(-1, 2)
    fb_errors = np.linalg.norm(source_flat - backtracked_flat, axis=1)
    height, width = previous_gray.shape
    inside = (
        (tracked_flat[:, 0] >= 0)
        & (tracked_flat[:, 0] < width)
        & (tracked_flat[:, 1] >= 0)
        & (tracked_flat[:, 1] < height)
    )
    valid = (
        forward_status.ravel().astype(bool)
        & backward_status.ravel().astype(bool)
        & np.isfinite(tracked_flat).all(axis=1)
        & np.isfinite(backtracked_flat).all(axis=1)
        & (fb_errors <= fb_threshold)
        & inside
    )
    errors = (
        np.full((len(points),), np.inf, dtype=np.float32)
        if forward_errors is None
        else forward_errors.ravel().astype(np.float32)
    )
    return OpticalFlowResult(
        previous_points=source_flat[valid].astype(np.float32),
        current_points=tracked_flat[valid].astype(np.float32),
        errors=errors[valid],
        forward_backward_errors=fb_errors[valid].astype(np.float32),
        initial_count=len(points),
    )


def draw_flow_tracks(
    frame: np.ndarray,
    result: OpticalFlowResult,
    line_color: tuple[int, int, int] = (0, 255, 0),
    point_color: tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    """Нарисовать векторы перемещения и текущие положения точек."""
    validate_image(frame)
    if frame.ndim == 2:
        canvas = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 1:
        canvas = cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        canvas = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    else:
        canvas = frame.copy()
    for previous, current in zip(result.previous_points, result.current_points):
        start = tuple(np.rint(previous).astype(int))
        end = tuple(np.rint(current).astype(int))
        cv2.line(canvas, start, end, line_color, 2, cv2.LINE_AA)
        cv2.circle(canvas, end, 3, point_color, -1, cv2.LINE_AA)
    return canvas
