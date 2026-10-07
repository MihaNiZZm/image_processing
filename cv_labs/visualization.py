"""Загрузка изображений и преобразования для отображения в Matplotlib."""

from pathlib import Path

import cv2
import numpy as np


def validate_image(image: np.ndarray) -> None:
    """Проверить, что передан непустой grayscale- или BGR-массив."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Нужно передать непустое изображение")
    if image.ndim == 2:
        return
    if image.ndim == 3 and image.shape[2] in (1, 3, 4):
        return
    raise ValueError("Изображение должно быть grayscale, BGR или BGRA")


def load_image(
    path: str | Path,
    flags: int = cv2.IMREAD_COLOR,
) -> np.ndarray:
    """Загрузить изображение или сообщить полный путь к нечитаемому файлу."""
    image_path = Path(path)
    image = cv2.imread(str(image_path), flags)
    if image is None:
        raise FileNotFoundError(f"OpenCV не смог прочитать изображение: {image_path.resolve()}")
    return image


def to_gray(image: np.ndarray) -> np.ndarray:
    """Вернуть grayscale-копию изображения."""
    validate_image(image)
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 1:
        return image[:, :, 0].copy()
    conversion = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, conversion)


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Вернуть RGB-копию изображения для Matplotlib."""
    validate_image(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    conversion = cv2.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv2.COLOR_BGR2RGB
    return cv2.cvtColor(image, conversion)

