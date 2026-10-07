"""Минимальный пример чтения, преобразования и сохранения изображения."""

from pathlib import Path

import cv2
import utils.save_and_load as utils


def main() -> None:
    source = Path("../input/input.jpg")
    image = utils.load_image(str(source))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    destination = Path("../output") / "gray.jpg"
    destination.parent.mkdir(exist_ok=True)

    if not cv2.imwrite(str(destination), gray):
        raise RuntimeError(f"Не удалось сохранить {destination.resolve()}")

    print(f"Готово: {destination.resolve()}")


if __name__ == "__main__":
    main()
