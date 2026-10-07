"""Детекторы углов Harris/Ши–Томаси и преобразования изображений."""

import cv2
import numpy as np

from cv_labs.visualization import to_gray, validate_image


def _empty_points() -> np.ndarray:
    return np.empty((0, 2), dtype=np.int32)


def harris_corners(
    image: np.ndarray,
    block_size: int,
    aperture_size: int,
    k: float,
    response_threshold: float,
) -> np.ndarray:
    """Найти локальные максимумы отклика Harris как точки ``(x, y)``."""
    if not isinstance(block_size, int) or block_size < 2:
        raise ValueError("block_size должен быть целым числом не меньше 2")
    if aperture_size not in (3, 5, 7):
        raise ValueError("aperture_size должен быть равен 3, 5 или 7")
    if not 0 < k < 0.25:
        raise ValueError("k должен находиться в диапазоне (0, 0.25)")
    if not 0 < response_threshold <= 1:
        raise ValueError("response_threshold должен находиться в диапазоне (0, 1]")

    gray = to_gray(image)
    if gray.dtype != np.uint8:
        raise ValueError("Для Harris требуется изображение dtype=uint8")
    response = cv2.cornerHarris(
        gray.astype(np.float32),
        blockSize=block_size,
        ksize=aperture_size,
        k=k,
    )
    maximum = float(response.max())
    if maximum <= 0:
        return _empty_points()
    local_maxima = response == cv2.dilate(response, None)
    mask = local_maxima & (response > response_threshold * maximum)
    y_coordinates, x_coordinates = np.nonzero(mask)
    if len(x_coordinates) == 0:
        return _empty_points()
    return np.column_stack((x_coordinates, y_coordinates)).astype(np.int32)


def shi_tomasi_corners(
    image: np.ndarray,
    max_corners: int,
    quality_level: float,
    min_distance: float,
    block_size: int = 3,
) -> np.ndarray:
    """Найти углы Ши–Томаси как точки ``(x, y)``."""
    if not isinstance(max_corners, int) or max_corners <= 0:
        raise ValueError("max_corners должен быть положительным целым числом")
    if not 0 < quality_level <= 1:
        raise ValueError("quality_level должен находиться в диапазоне (0, 1]")
    if min_distance < 0:
        raise ValueError("min_distance не может быть отрицательным")
    if not isinstance(block_size, int) or block_size < 2:
        raise ValueError("block_size должен быть целым числом не меньше 2")

    gray = to_gray(image)
    if gray.dtype != np.uint8:
        raise ValueError("Для Shi–Tomasi требуется изображение dtype=uint8")
    detected = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        blockSize=block_size,
        useHarrisDetector=False,
    )
    if detected is None:
        return _empty_points()
    return np.rint(detected.reshape(-1, 2)).astype(np.int32)


def adjust_brightness_contrast(
    image: np.ndarray,
    brightness: float = 0,
    contrast: float = 1.0,
) -> np.ndarray:
    """Применить насыщаемое линейное преобразование ``contrast*x + brightness``."""
    validate_image(image)
    if image.dtype != np.uint8:
        raise ValueError("Для коррекции требуется изображение dtype=uint8")
    if not np.isfinite(brightness):
        raise ValueError("brightness должен быть конечным числом")
    if not np.isfinite(contrast) or contrast < 0:
        raise ValueError("contrast должен быть конечным неотрицательным числом")
    return cv2.addWeighted(image, contrast, np.zeros_like(image), 0, brightness)


def _validate_matrix(matrix: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if not isinstance(matrix, np.ndarray) or matrix.shape != shape:
        raise ValueError(f"matrix должен иметь форму {shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("matrix должен содержать только конечные числа")
    return matrix.astype(np.float32)


def warp_affine(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Применить аффинное преобразование, сохранив размер холста."""
    validate_image(image)
    transform = _validate_matrix(matrix, (2, 3))
    height, width = image.shape[:2]
    return cv2.warpAffine(image, transform, (width, height))


def warp_perspective(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Применить перспективное преобразование, сохранив размер холста."""
    validate_image(image)
    transform = _validate_matrix(matrix, (3, 3))
    height, width = image.shape[:2]
    return cv2.warpPerspective(image, transform, (width, height))


def draw_keypoints(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int] = (0, 0, 255),
    radius: int = 3,
) -> np.ndarray:
    """Нарисовать точки ``(x, y)`` на BGR-копии изображения."""
    validate_image(image)
    if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1:] != (2,):
        raise ValueError("points должен иметь форму (N, 2)")
    if radius <= 0:
        raise ValueError("radius должен быть положительным")

    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 1:
        canvas = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = image.copy()
    for x, y in points:
        cv2.circle(canvas, (int(x), int(y)), radius, color, thickness=-1, lineType=cv2.LINE_AA)
    return canvas
