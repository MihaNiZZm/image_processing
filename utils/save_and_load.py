from pathlib import Path

import cv2

def load_image(image_path: Path):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(f"OpenCV не смог прочитать {image_path}. ")

    return image


def save_image(image, path: Path):
    cv2.imwrite(path, image)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Не удалось сохранить {path.resolve()}")

    print(f"Готово: {path.resolve()}")