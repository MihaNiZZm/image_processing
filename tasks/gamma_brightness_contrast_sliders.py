import cv2
import numpy as np


def slider_values(
        gamma_position: int,
        contrast_position: int,
        brightness_position: int,
) -> tuple[float, float, int]:
    gamma = gamma_position / 100
    contrast = contrast_position / 100
    brightness = brightness_position - 256
    return gamma, contrast, brightness


def apply_linear_correction(
        image: np.ndarray,
        contrast: float,
        brightness: int,
) -> np.ndarray:
    return cv2.addWeighted(
        image,
        contrast,
        image,
        0,
        brightness,
    )


def apply_gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:
    gamma_table = np.array(
        [
            round(255 * (value / 255) ** gamma)
            for value in range(256)
        ],
        dtype=np.uint8,
    )

    return cv2.LUT(image, gamma_table)


def nothing(x):
    pass


def lab3():
    image_path = "../input/input.jpg"
    img = cv2.imread(str(image_path))

    linear_window = "Linear correction"
    gamma_window = "Gamma correction"

    cv2.namedWindow(linear_window)
    cv2.namedWindow(gamma_window)

    cv2.createTrackbar("Contrast", linear_window, 100, 300, nothing)
    cv2.createTrackbar("Brightness", linear_window, 256, 512, nothing)
    cv2.createTrackbar("Gamma", gamma_window, 100, 300, nothing)

    while True:
        gamma_position = cv2.getTrackbarPos("Gamma", gamma_window)
        contrast_position = cv2.getTrackbarPos("Contrast", linear_window)
        brightness_position = cv2.getTrackbarPos("Brightness", linear_window)

        gamma, contrast, brightness = slider_values(
            gamma_position,
            contrast_position,
            brightness_position,
        )

        linear_result = apply_linear_correction(img, contrast=contrast, brightness=brightness)
        gamma_result = apply_gamma_correction(img, gamma)

        cv2.imshow(
            linear_window,
            linear_result,
        )
        cv2.imshow(
            gamma_window,
            gamma_result,
        )

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cv2.destroyAllWindows()


def draw_histogram_graph(
        values: np.ndarray,
        title: str,
        color: tuple[int, int, int],
        height: int = 400,
        width: int = 400,
) -> np.ndarray:
    graph = np.zeros((height, width, 3), dtype=np.uint8)

    normalized = cv2.normalize(
        values,
        None,
        0,
        height - 50,
        cv2.NORM_MINMAX,
    ).reshape(-1)

    x_coordinates = np.linspace(
        0,
        width - 1,
        len(normalized),
    )

    y_coordinates = height - 1 - normalized

    points = np.column_stack([
        x_coordinates,
        y_coordinates,
    ]).astype(np.int32)

    polygon = np.vstack([
        [0, height - 1],
        points,
        [width - 1, height - 1],
    ]).astype(np.int32)
    polygon = polygon.reshape((-1, 1, 2))

    cv2.fillPoly(
        graph,
        [polygon],
        color,
        lineType=cv2.LINE_AA,
    )

    cv2.putText(
        graph,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return graph


def histogram_image(
        img: np.ndarray,
        image_title: str,
        histogram_title: str,
        cumulative_title: str,
        histogram_color: tuple[int, int, int],
        cumulative_color: tuple[int, int, int],
) -> np.ndarray:
    histogram = cv2.calcHist(
        [img],
        [0],
        None,
        [256],
        [0, 256],
    ).flatten()

    cumulative_histogram = np.cumsum(histogram)

    height = 400

    image_width = round(img.shape[1] * height / img.shape[0])
    image_preview = cv2.resize(
        img,
        (image_width, height),
    )

    if image_preview.ndim == 2:
        image_preview = cv2.cvtColor(
            image_preview,
            cv2.COLOR_GRAY2BGR,
        )

    cv2.putText(
        image_preview,
        image_title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        histogram_color,
        2,
        cv2.LINE_AA,
    )

    histogram_graph = draw_histogram_graph(
        histogram,
        histogram_title,
        histogram_color,
        height=height,
    )

    cumulative_graph = draw_histogram_graph(
        cumulative_histogram,
        cumulative_title,
        cumulative_color,
        height=height,
    )

    return cv2.hconcat([
        image_preview,
        histogram_graph,
        cumulative_graph,
    ])


def lab4():
    image_path = "../input/input.jpg"
    img = cv2.imread(str(image_path))
    window = "Histograms"

    cv2.namedWindow(window)
    cv2.createTrackbar("Contrast", window, 100, 300, nothing)
    cv2.createTrackbar("Brightness", window, 256, 512, nothing)
    cv2.createTrackbar("Gamma", window, 100, 300, nothing)

    while True:
        gamma_position = cv2.getTrackbarPos("Gamma", window)
        contrast_position = cv2.getTrackbarPos("Contrast", window)
        brightness_position = cv2.getTrackbarPos("Brightness", window)

        gamma, contrast, brightness = slider_values(
            gamma_position,
            contrast_position,
            brightness_position,
        )

        linear_result = apply_linear_correction(img, contrast=contrast, brightness=brightness)
        gamma_result = apply_gamma_correction(linear_result, gamma)
        gray = cv2.cvtColor(gamma_result, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)

        cv2.imshow(window, cv2.vconcat(
            [
                histogram_image(
                    gray,
                    "Original Image",
                    "Original Histogram",
                    "Cumulative Original Histogram",
                    (255, 0, 0),
                    (255, 128, 128),
                ),
                histogram_image(
                    equalized,
                    "Equalized Image",
                    "Equalized Histogram",
                    "Cumulative Equalized Histogram",
                    (0, 0, 255),
                    (128, 128, 255),
                ),
            ]
        ))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break


def main():
    lab4()


if __name__ == "__main__":
    main()
