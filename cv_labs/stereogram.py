"""Генерация карт глубины и одноизображенческих автостереограмм."""

import cv2
import numpy as np


def _validate_size(size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(size, tuple)
        or len(size) != 2
        or not all(isinstance(value, int) and value > 0 for value in size)
    ):
        raise ValueError("size должен быть парой положительных целых (height, width)")
    return size


def _validate_depth_value(depth: float) -> float:
    if not np.isfinite(depth) or not 0 < depth <= 1:
        raise ValueError("depth должен находиться в диапазоне (0, 1]")
    return float(depth)


def shape_depth_map(
    size: tuple[int, int],
    shape: str = "circle",
    depth: float = 1.0,
) -> np.ndarray:
    """Создать нормализованную карту глубины с центральной фигурой."""
    height, width = _validate_size(size)
    value = _validate_depth_value(depth)
    result = np.zeros((height, width), dtype=np.float32)
    center = (width // 2, height // 2)
    if shape == "circle":
        cv2.circle(result, center, max(1, min(height, width) // 4), value, thickness=-1)
    elif shape == "rectangle":
        cv2.rectangle(
            result,
            (width // 4, height // 4),
            (3 * width // 4, 3 * height // 4),
            value,
            thickness=-1,
        )
    elif shape == "triangle":
        points = np.array(
            [[center[0], height // 5], [width // 5, 4 * height // 5], [4 * width // 5, 4 * height // 5]],
            dtype=np.int32,
        )
        cv2.fillPoly(result, [points], value)
    else:
        raise ValueError("shape должен быть circle, rectangle или triangle")
    return result


def text_depth_map(
    text: str,
    size: tuple[int, int],
    depth: float = 1.0,
    font_scale: float | None = None,
    thickness: int | None = None,
) -> np.ndarray:
    """Создать карту глубины с текстом, центрированным на холсте."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text не должен быть пустым")
    height, width = _validate_size(size)
    value = _validate_depth_value(depth)
    if font_scale is None:
        font_scale = min(width / (45 * len(text)), height / 60)
    if not np.isfinite(font_scale) or font_scale <= 0:
        raise ValueError("font_scale должен быть положительным")
    if thickness is None:
        thickness = max(1, int(round(font_scale * 2)))
    if not isinstance(thickness, int) or thickness <= 0:
        raise ValueError("thickness должен быть положительным целым числом")

    mask = np.zeros((height, width), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    origin = (
        max(0, (width - text_width) // 2),
        min(height - baseline, (height + text_height) // 2),
    )
    cv2.putText(mask, text, origin, font, font_scale, 255, thickness, cv2.LINE_AA)
    return mask.astype(np.float32) * (value / 255.0)


def generate_autostereogram(
    depth_map: np.ndarray,
    pattern_width: int = 64,
    max_disparity: int = 12,
    seed: int = 42,
    color: bool = True,
) -> np.ndarray:
    """Закодировать глубину изменением локального периода случайной текстуры."""
    if not isinstance(depth_map, np.ndarray) or depth_map.ndim != 2 or depth_map.size == 0:
        raise ValueError("depth_map должен быть непустым двумерным массивом")
    if not np.isfinite(depth_map).all() or float(depth_map.min()) < 0 or float(depth_map.max()) > 1:
        raise ValueError("depth_map должен содержать конечные значения в диапазоне [0, 1]")
    if not isinstance(pattern_width, int) or pattern_width <= 1:
        raise ValueError("pattern_width должен быть целым числом больше 1")
    if not isinstance(max_disparity, int) or max_disparity < 0 or max_disparity >= pattern_width:
        raise ValueError("max_disparity должен быть целым в диапазоне [0, pattern_width)")
    if not isinstance(color, bool):
        raise ValueError("color должен быть логическим значением")
    height, width = depth_map.shape
    if width <= pattern_width:
        raise ValueError("Ширина depth_map должна быть больше pattern_width")

    channels = 3 if color else 1
    rng = np.random.default_rng(seed)
    result = np.empty((height, width, channels), dtype=np.uint8)
    result[:, :pattern_width] = rng.integers(
        0,
        256,
        size=(height, pattern_width, channels),
        dtype=np.uint8,
    )
    disparity = np.rint(depth_map * max_disparity).astype(np.int32)
    for x in range(pattern_width, width):
        source_columns = x - pattern_width + disparity[:, x]
        result[:, x] = result[np.arange(height), source_columns]
    return result if color else result[:, :, 0]
