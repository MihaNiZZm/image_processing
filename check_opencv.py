"""Проверка, что OpenCV и NumPy установлены и умеют обработать изображение."""

from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    image = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(image, (30, 30), (290, 210), (0, 180, 255), thickness=-1)
    cv2.putText(
        image,
        "OpenCV works!",
        (52, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    result_path = output_dir / "opencv_check.png"

    if not cv2.imwrite(str(result_path), edges):
        raise RuntimeError(f"Не удалось сохранить {result_path}")

    print(f"Python/OpenCV готовы: OpenCV {cv2.__version__}, NumPy {np.__version__}")
    print(f"Проверочное изображение: {result_path}")


if __name__ == "__main__":
    main()
