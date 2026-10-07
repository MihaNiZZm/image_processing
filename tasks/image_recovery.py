import cv2

import numpy as np


def add_circle(image: np.ndarray) -> np.ndarray:
    addition = 25
    row_idx: int = np.random.randint(0 - addition, image.shape[0] + addition)
    col_idx: int = np.random.randint(0 - addition, image.shape[1] + addition)
    radius: int = np.random.randint(25, 250)
    cv2.circle(image, (col_idx, row_idx), radius, (0, 0, 0), -1)
    return image

def main():
    image = cv2.imread("../input/lenna.jpeg")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imshow("image", image)

    dataset_size: int = 10
    images = []
    for _ in range(dataset_size):
       images.append(add_circle(image.copy()))

    for i in range(3):
        cv2.imshow("image" + str(i), images[i])

    result = np.ndarray(shape=(image.shape[0], image.shape[1], 1), dtype=np.uint8)
    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            pixel_value = 0.0
            for image in images:
                pixel_value += image[row][col] / dataset_size
            result[row][col] = int(max(min(pixel_value, 255), 0))

    cv2.imshow("result", result)

    cv2.waitKey(0)


if __name__ == "__main__":
    main()