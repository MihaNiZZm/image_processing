# OpenCV Tasks 6–10 Notebooks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Реализовать задания 6–10 как пять воспроизводимых Jupyter-ноутбуков с тестируемой логикой в пакете `cv_labs`.

**Architecture:** Каждый тематический модуль `cv_labs` предоставляет небольшие функции OpenCV, которые не изменяют входные массивы и возвращают изображения вместе с измеримыми результатами. Соответствующий ноутбук загружает данные, запускает сетку экспериментов, визуализирует результаты через Matplotlib и формулирует выводы по вычисленным значениям.

**Tech Stack:** Python 3.11, OpenCV 4.x, NumPy, Matplotlib, JupyterLab/nbconvert, `unittest`.

**Spec:** `docs/superpowers/specs/2026-10-07-tasks-06-10-notebooks-design.md`

## Global Constraints

- Использовать OpenCV для обработки и Matplotlib для вывода в ноутбуках; не использовать `cv2.imshow`.
- Ноутбуки выполняются целиком без ручного ввода и находят корень репозитория независимо от текущего рабочего каталога.
- Функции не изменяют входные `numpy.ndarray`; случайность управляется явным seed.
- Некорректные изображения и параметры отклоняются понятным `ValueError`; нечитаемый путь — `FileNotFoundError`.
- Существующие задания 1–5 не изменять.

## Review Focus

- Цветное и grayscale-изображение: каждая публичная функция принимает заявленные варианты без неожиданной смены формы.
- Пустой массив или `None`: функция отклоняет его до вызова OpenCV с `ValueError`.
- Граничные нечётные ядра: `1` допустимо только там, где это разрешает OpenCV; адаптивный `block_size` начинается с `3`.
- Детектор ничего не нашёл: линии и углы возвращаются как пустые массивы согласованной формы, объект — как `None`.
- Входной массив после шума, фильтра, рисования и преобразования остаётся побитно неизменным.

---

### Task 1: Общая инфраструктура и адаптивная бинаризация

**Files:**
- Create: `cv_labs/__init__.py`
- Create: `cv_labs/visualization.py`
- Create: `cv_labs/thresholding.py`
- Create: `tests/test_thresholding.py`
- Create: `input/task_06_text.jpg`
- Create: `notebooks/task_06_adaptive_threshold.ipynb`

**Interfaces:**
- Consumes: исходное фото текста, извлечённое как image 4 со страницы 2 PDF.
- Produces: `load_image(path, flags=cv2.IMREAD_COLOR) -> np.ndarray`, `to_gray(image) -> np.ndarray`, `to_rgb(image) -> np.ndarray`, `otsu_threshold(image) -> np.ndarray`, `adaptive_threshold(image, method, block_size, c) -> np.ndarray`.

- [ ] **Step 1: Написать падающие тесты бинаризации**

  Добавить тесты: `load_image` сообщает отсутствующий путь; `to_gray(None)` и пустой массив дают `ValueError`; Otsu и оба адаптивных метода возвращают `uint8` той же высоты/ширины со значениями только 0/255; `block_size=2` и неизвестный метод отклоняются; входной цветной массив не меняется.

- [ ] **Step 2: Проверить красную фазу**

  Run: `python -m unittest tests.test_thresholding -v`
  Expected: FAIL из-за отсутствующего пакета `cv_labs`.

- [ ] **Step 3: Реализовать инфраструктуру и бинаризацию**

  `visualization.py` валидирует изображения, загружает пути и выполняет BGR→RGB/gray. `thresholding.py` вызывает `cv2.threshold(..., THRESH_BINARY + THRESH_OTSU)` и `cv2.adaptiveThreshold` с отображением строк `mean`/`gaussian` на константы OpenCV.

- [ ] **Step 4: Извлечь исходное фото и создать ноутбук задачи 6**

  Извлечь image 4 через `pdfimages`, сохранить JPEG под заданным именем. Ноутбук сравнивает Otsu, mean и gaussian, перебирает `block_size=(15, 31, 61)` и `c=(3, 9, 15)`, печатает долю чёрных пикселей и содержит вывод о локальном пороге.

- [ ] **Step 5: Проверить тест и исполнение ноутбука**

  Run: `python -m unittest tests.test_thresholding -v`
  Expected: PASS.

  Run: `jupyter nbconvert --to notebook --execute notebooks/task_06_adaptive_threshold.ipynb --output /tmp/task_06.ipynb --ExecutePreprocessor.timeout=180`
  Expected: exit 0.

- [ ] **Step 6: Commit**

  `git add cv_labs tests/test_thresholding.py input/task_06_text.jpg notebooks/task_06_adaptive_threshold.ipynb && git commit -m "feat: add adaptive thresholding notebook"`

### Task 2: Шум, фильтрация и границы

**Files:**
- Create: `cv_labs/filtering.py`
- Create: `tests/test_filtering.py`
- Create: `notebooks/task_07_filtering.ipynb`

**Interfaces:**
- Consumes: `load_image`, `to_gray`, `to_rgb` из Task 1.
- Produces: `add_uniform_noise(image, amplitude, seed)`, `add_gaussian_noise(image, mean, stddev, seed)`, `gaussian_filter(image, kernel_size, sigma=0)`, `median_filter(image, kernel_size)`, `apply_custom_kernel(image, kernel)`, `sobel_edges(image, kernel_size)`, `laplacian_edges(image, kernel_size)`, `calculate_psnr(reference, candidate)`.

- [ ] **Step 1: Написать падающие тесты фильтрации**

  Проверить одинаковый seed и различный seed для обоих шумов; клиппинг в `[0, 255]`; неизменность входа; отклонение отрицательной амплитуды/stddev и чётных ядер; сохранение формы/dtype всеми фильтрами; бесконечный PSNR для одинаковых изображений и конечный для разных; Sobel/Laplacian находят границу синтетического прямоугольника.

- [ ] **Step 2: Проверить красную фазу**

  Run: `python -m unittest tests.test_filtering -v`
  Expected: FAIL из-за отсутствующего `cv_labs.filtering`.

- [ ] **Step 3: Реализовать модуль фильтрации**

  Шум считать во временном `float32`, затем clip/cast в исходный `uint8`. Sobel объединяет абсолютные производные X/Y через magnitude и нормализует в `uint8`; Laplacian возвращает абсолютный `uint8`-результат. PSNR делегировать `cv2.PSNR`.

- [ ] **Step 4: Создать ноутбук задачи 7**

  Использовать `lenna.jpeg`, uniform amplitude `30`, Gaussian stddev `25`, seed `42`; сравнить Gaussian/median с ядрами `3, 5, 9`; показать sharpening kernel; Sobel/Laplacian с ядрами `1, 3, 5`; вывести таблицу PSNR и автоматически назвать лучший фильтр для каждого шума.

- [ ] **Step 5: Проверить модуль и ноутбук**

  Run: `python -m unittest tests.test_filtering -v`
  Expected: PASS.

  Run: `jupyter nbconvert --to notebook --execute notebooks/task_07_filtering.ipynb --output /tmp/task_07.ipynb --ExecutePreprocessor.timeout=180`
  Expected: exit 0.

- [ ] **Step 6: Commit**

  `git add cv_labs/filtering.py tests/test_filtering.py notebooks/task_07_filtering.ipynb && git commit -m "feat: add image filtering notebook"`

### Task 3: Кэнни, контуры и классификация размера

**Files:**
- Create: `cv_labs/contours.py`
- Create: `tests/test_contours.py`
- Create: `notebooks/task_08_canny_contours.ipynb`

**Interfaces:**
- Consumes: общие преобразования изображения из Task 1.
- Produces: frozen dataclass `ObjectMeasurement(contour, bounding_box, area, area_ratio, size_label)`, `detect_edges(image, low_threshold, high_threshold, blur_size=5)`, `find_external_contours(edge_image)`, `classify_object_size(area_ratio)`, `select_largest_object(contours, image_shape, border_tolerance=2)`, `draw_all_contours(image, contours)`, `draw_object_measurement(image, measurement)`.

- [ ] **Step 1: Написать падающие тесты контуров**

  Проверить классы для `0.049`, `0.05`, `0.20`, `0.201`; Canny возвращает `(H,W)`/`uint8` и не меняет вход; пустая сцена даёт пустой список и `None`; рамка по всем краям исключается; из двух прямоугольников выбирается больший и его площадь/box корректны; функции рисования возвращают копию.

- [ ] **Step 2: Проверить красную фазу**

  Run: `python -m unittest tests.test_contours -v`
  Expected: FAIL из-за отсутствующего `cv_labs.contours`.

- [ ] **Step 3: Реализовать контурный конвейер**

  Использовать `RETR_EXTERNAL`/`CHAIN_APPROX_SIMPLE`; площадь нормализовать на `height * width`; рамкой считать bounding box, попавший в допуск ко всем четырём границам. Рисование выполнять на `image.copy()`.

- [ ] **Step 4: Создать ноутбук задачи 8**

  На `input.jpg` показать оригинал, blurred gray, Canny, все контуры и выбранный объект; сравнить пороги Кэнни `(30,90)`, `(60,150)`, `(100,220)`; вывести площадь, долю и размер или сообщение об отсутствии объекта.

- [ ] **Step 5: Проверить модуль и ноутбук**

  Run: `python -m unittest tests.test_contours -v`
  Expected: PASS.

  Run: `jupyter nbconvert --to notebook --execute notebooks/task_08_canny_contours.ipynb --output /tmp/task_08.ipynb --ExecutePreprocessor.timeout=180`
  Expected: exit 0.

- [ ] **Step 6: Commit**

  `git add cv_labs/contours.py tests/test_contours.py notebooks/task_08_canny_contours.ipynb && git commit -m "feat: add Canny contour analysis notebook"`

### Task 4: Вероятностное преобразование Хафа

**Files:**
- Create: `cv_labs/hough.py`
- Create: `tests/test_hough.py`
- Create: `notebooks/task_09_hough_lines.ipynb`

**Interfaces:**
- Consumes: `detect_edges` из Task 3 и цветовые преобразования из Task 1.
- Produces: `detect_line_segments(image, threshold, min_line_length, max_line_gap, canny_thresholds=(50, 150)) -> tuple[np.ndarray, np.ndarray]`, где линии всегда имеют shape `(N, 4)`; `draw_line_segments(image, lines) -> np.ndarray`.

- [ ] **Step 1: Написать падающие тесты Хафа**

  На синтетическом изображении с двумя толстыми прямыми проверить непустой `(N,4)`-результат; на пустом изображении — `(0,4)`; отклонить неположительные `threshold`/`min_line_length` и отрицательный gap; проверить неизменность входа и рисование на копии.

- [ ] **Step 2: Проверить красную фазу**

  Run: `python -m unittest tests.test_hough -v`
  Expected: FAIL из-за отсутствующего `cv_labs.hough`.

- [ ] **Step 3: Реализовать поиск и отрисовку линий**

  Вызвать `cv2.HoughLinesP` с `rho=1`, `theta=np.pi/180`; нормализовать `None` в пустой `int32`-массив `(0,4)` и результат OpenCV в `(N,4)`.

- [ ] **Step 4: Создать ноутбук задачи 9**

  На `input.jpg` исследовать базовый набор `(threshold=60, minLineLength=60, maxLineGap=10)`, затем менять по одному параметру: threshold `40/80/120`, длина `30/80/140`, gap `5/20/50`. Вывести число сегментов для каждого опыта, сетку наложений и рекомендованный набор `80/80/20`.

- [ ] **Step 5: Проверить модуль и ноутбук**

  Run: `python -m unittest tests.test_hough -v`
  Expected: PASS.

  Run: `jupyter nbconvert --to notebook --execute notebooks/task_09_hough_lines.ipynb --output /tmp/task_09.ipynb --ExecutePreprocessor.timeout=180`
  Expected: exit 0.

- [ ] **Step 6: Commit**

  `git add cv_labs/hough.py tests/test_hough.py notebooks/task_09_hough_lines.ipynb && git commit -m "feat: add Hough line notebook"`

### Task 5: Harris, Shi–Tomasi и преобразования

**Files:**
- Create: `cv_labs/features.py`
- Create: `tests/test_features.py`
- Create: `notebooks/task_10_corner_detectors.ipynb`

**Interfaces:**
- Consumes: `to_gray`/`to_rgb` из Task 1.
- Produces: `harris_corners(image, block_size, aperture_size, k, response_threshold) -> np.ndarray`, `shi_tomasi_corners(image, max_corners, quality_level, min_distance, block_size=3) -> np.ndarray`, `adjust_brightness_contrast(image, brightness=0, contrast=1.0)`, `warp_affine(image, matrix)`, `warp_perspective(image, matrix)`, `draw_keypoints(image, points)`; точки всегда shape `(N,2)` в порядке `(x,y)`.

- [ ] **Step 1: Написать падающие тесты особенностей**

  На белом квадрате проверить не менее четырёх Harris- и Shi–Tomasi-точек и форму `(N,2)`; однотонное непустое изображение возвращает `(0,2)`; массив нулевого размера отклоняется; некорректные `k`, quality, distance, aperture и формы матриц отклоняются; нейтральные яркость/контраст сохраняют значения; warp сохраняет размер; все операции сохраняют вход.

- [ ] **Step 2: Проверить красную фазу**

  Run: `python -m unittest tests.test_features -v`
  Expected: FAIL из-за отсутствующего `cv_labs.features`.

- [ ] **Step 3: Реализовать детекторы и преобразования**

  Harris: threshold относительно максимального положительного отклика и non-maximum suppression через dilation, координаты `(x,y)`. Shi–Tomasi: нормализовать `None` и OpenCV shape `(N,1,2)` в `(N,2)`. Яркость/контраст считать через `cv2.convertScaleAbs`; warp использовать исходный `(width,height)`.

- [ ] **Step 4: Создать ноутбук задачи 10**

  Создать фиксированные affine/perspective matrices для `lenna.jpeg`; сравнить original, brightness `+50`, contrast `1.5`, affine и perspective. Вывести таблицу числа точек обоих методов. Harris исследовать на `block_size=2/4/8`, `aperture_size=3/5`, `k=0.04/0.08`; Shi–Tomasi — `quality_level=0.01/0.05/0.10`, `min_distance=5/15/30`; показать наложения и выводы по фактическим counts.

- [ ] **Step 5: Проверить модуль и ноутбук**

  Run: `python -m unittest tests.test_features -v`
  Expected: PASS.

  Run: `jupyter nbconvert --to notebook --execute notebooks/task_10_corner_detectors.ipynb --output /tmp/task_10.ipynb --ExecutePreprocessor.timeout=180`
  Expected: exit 0.

- [ ] **Step 6: Commit**

  `git add cv_labs/features.py tests/test_features.py notebooks/task_10_corner_detectors.ipynb && git commit -m "feat: add corner detector notebook"`

### Task 6: Интеграция, документация и итоговая проверка

**Files:**
- Modify: `README.md`
- Modify: `cv_labs/__init__.py`

**Interfaces:**
- Consumes: все публичные функции Tasks 1–5.
- Produces: документированный способ запуска и стабильные импорты пакета.

- [ ] **Step 1: Зафиксировать исходное состояние старых тестов**

  Run: `python -m unittest discover -s tests -p 'test_*.py' -v`
  Expected: новые тесты PASS; существующие сбои заданий 1–5, если есть, записать без изменения старого кода.

- [ ] **Step 2: Обновить README и публичные импорты**

  Добавить раздел о структуре `cv_labs`, запуске `jupyter lab`, выполнении ноутбуков и тестов. В `__init__.py` экспортировать только основные функции, используемые пользователем повторно; не экспортировать внутренние валидаторы.

- [ ] **Step 3: Выполнить все новые тесты одной командой**

  Run: `python -m unittest tests.test_thresholding tests.test_filtering tests.test_contours tests.test_hough tests.test_features -v`
  Expected: PASS, 0 failures/errors.

- [ ] **Step 4: Выполнить все ноутбуки с чистого состояния**

  Run each notebook with `jupyter nbconvert --to notebook --execute <path> --output /tmp/<name>.ipynb --ExecutePreprocessor.timeout=180`.
  Expected: пять exit code 0; executed notebooks содержат code outputs и изображения.

- [ ] **Step 5: Проверить качество изменений**

  Run: `python -m compileall -q cv_labs tests`
  Expected: exit 0.

  Run: `git diff --check`
  Expected: no output.

  Просмотреть `git status --short`, убедиться, что PDF пользователя не включён в коммиты реализации и старые файлы `tasks/`/`utils/` не изменены.

- [ ] **Step 6: Commit**

  `git add README.md cv_labs/__init__.py && git commit -m "docs: explain OpenCV notebook workflow"`
