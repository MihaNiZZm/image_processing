import cv2

from pathlib import Path

import numpy as np

from utils.coordinate_picker import show_coordinate_picker


def main():
    path: Path = Path("../input/cat.jpg")
    image = cv2.imread(str(path))
    image = rect(image, tl=(370, 513), br=(500, 580))
    image = ellipse(image, center=(310, 434), axes=(66, 57))
    image = ellipse(image, center=(575, 445), axes=(68, 63))

    left_ear = np.array(
        [
            [129, 345],
            [90, 55],
            [137, 35],
            [305, 211],
        ],
        dtype=np.int32,
    )
    right_ear = np.array(
        [
            [587, 207],
            [756, 65],
            [799, 86],
            [775, 330],
        ],
        dtype=np.int32,
    )
    image = cv2.polylines(image, [left_ear, right_ear], True, (0, 128, 255), 10, cv2.LINE_AA)

    smile = np.array(
        [
            [260, 626],
            [326, 678],
            [434, 629],
            [540, 689],
            [600, 621],
        ]
    )
    image = cv2.polylines(image, [smile], False, (0, 255, 0), 10, cv2.LINE_AA)

    show_coordinate_picker(image, "image")
    cv2.imwrite("../output/cat.jpg", image)


def ellipse(
        img,
        center: tuple = (0, 0),
        axes: tuple = (0, 0),
        angle: float = 0,
        color: tuple = (255, 0, 255),
        thickness: int = 10,
        line_type = cv2.LINE_AA,
):
    return cv2.ellipse(img, center, axes, angle, 0, 360, color, thickness, line_type)


def rect(
        img,
        tl: tuple = (0, 0),
        br: tuple = (250, 250),
        color: tuple = (0, 0, 255),
        thickness: int = 10,
        line_type=cv2.LINE_AA,
):
    return cv2.rectangle(img, tl, br, color, thickness, line_type)


if __name__ == "__main__":
    main()
