import cv2

from pathlib import Path
from utils.save_and_load import load_image


def main():
    threshold = int(input("Write threshold: "))
    image = load_image(Path("../input/input.jpg"))
    cv2.imshow("Raw input", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imshow("Grayscale", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    image = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)[1]

    pixel_count = image.shape[0] * image.shape[1]
    right_pixel_count = cv2.countNonZero(image)

    print(f'''
    ---
    Общее количество пикселей изображения: {pixel_count}
    Количество пикселей, значение яркости которых больше {threshold}: {right_pixel_count}
    Доля пикселей, значение яркости которых больше {threshold}: {100*right_pixel_count/pixel_count}%
    ---
    ''')


if __name__ == "__main__":
    main()