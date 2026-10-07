"""Интерактивный просмотр координат и значений пикселей изображения."""

import cv2
import numpy as np


def format_pixel_info(image: np.ndarray, x: int, y: int) -> str:
    """Вернуть координаты и значение цветного или grayscale-пикселя."""
    if image.ndim == 2:
        value = int(image[y, x])
        return f"x={x}, y={y}, gray={value}"

    blue, green, red = map(int, image[y, x])
    return f"x={x}, y={y}, BGR=({blue}, {green}, {red})"


def show_coordinate_picker(
    image: np.ndarray,
    window_name: str = "Coordinate picker",
) -> None:
    """Показать изображение и печатать координаты пикселей под курсором."""
    if image is None or image.size == 0:
        raise ValueError("Нужно передать непустое изображение")

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        pixel_info = format_pixel_info(image, x, y)

        if event == cv2.EVENT_MOUSEMOVE:
            print(f"\r{pixel_info:<50}", end="", flush=True)
        elif event == cv2.EVENT_LBUTTONDOWN:
            print(f"\nВыбрано: {pixel_info}")

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)
    cv2.imshow(window_name, image)

    try:
        while True:
            key = cv2.waitKey(50) & 0xFF

            if key in (27, ord("q")):
                break

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyWindow(window_name)
        print()
