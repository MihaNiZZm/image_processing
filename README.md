# Учебное окружение OpenCV

Проект использует Python 3.11 и локальное виртуальное окружение `.venv`.
Установленные здесь пакеты не меняют глобальный Python и другие проекты.

## Каждый раз перед работой

```bash
cd ~/Projects/opencv-course
source .venv/bin/activate
python check_opencv.py
```

После активации в начале строки терминала появится `(.venv)`. Проверить,
какой Python выбран:

```bash
which python
python --version
python -m pip --version
```

Все три команды должны указывать на `~/Projects/opencv-course/.venv` и
Python 3.11. Выйти из окружения можно командой `deactivate`.

## Как устроены части

- Python запускает программу.
- NumPy хранит изображение как массив чисел: высота × ширина × каналы.
- OpenCV (`import cv2`) читает и преобразует этот массив.
- Matplotlib показывает изображения и графики в ноутбуках.
- JupyterLab запускает интерактивные `.ipynb`-ноутбуки.
- `.venv` изолирует версии библиотек этого проекта от остальных.
- `requirements.txt` — воспроизводимый список прямых зависимостей.

## Задания 6–10

Новые работы оформлены как воспроизводимые отчёты в `notebooks/`, а их
переиспользуемая логика находится в пакете `cv_labs/`:

| Ноутбук | Содержание |
| --- | --- |
| `task_06_adaptive_threshold.ipynb` | порог Оцу и адаптивная бинаризация текста |
| `task_07_filtering.ipynb` | шум, фильтрация, PSNR, Собель и Лаплас |
| `task_08_canny_contours.ipynb` | Кэнни, внешние контуры и размер объекта |
| `task_09_hough_lines.ipynb` | поиск линий через `HoughLinesP` |
| `task_10_corner_detectors.ipynb` | Harris, Shi–Tomasi и преобразования |

Вычисления выполняются OpenCV, а графики выводятся Matplotlib прямо в
ноутбуках. Все ноутбуки запускаются сверху вниз без ручного ввода.

Пример повторного использования функций:

```python
from cv_labs import adaptive_threshold, load_image

image = load_image("input/task_06_text.jpg")
binary = adaptive_threshold(image, "gaussian", block_size=31, c=9)
```

Запуск JupyterLab из корня проекта:

```bash
source .venv/bin/activate
jupyter lab
```

Запуск только тестов для заданий 6–10:

```bash
python -m unittest \
  tests.test_thresholding \
  tests.test_filtering \
  tests.test_contours \
  tests.test_hough \
  tests.test_features -v
```

Автоматическое выполнение отдельного ноутбука:

```bash
jupyter nbconvert --to notebook --execute \
  notebooks/task_06_adaptive_threshold.ipynb \
  --output /tmp/task_06.ipynb \
  --ExecutePreprocessor.timeout=180
```

## Задания 11–14

Продолжение использует ту же схему: исследование и графики находятся в
ноутбуках, а тестируемые функции — в небольших модулях `cv_labs/`.

| Ноутбук | Содержание | Модуль |
| --- | --- | --- |
| `task_11_feature_matching.ipynb` | ORB, BFMatcher, ratio test и RANSAC | `cv_labs/matching.py` |
| `task_12_watershed.ipynb` | маркерная сегментация watershed | `cv_labs/segmentation.py` |
| `task_13_mnist_cnn.ipynb` | CNN на MNIST и анализ ошибок | `cv_labs/mnist_cnn.py` |
| `task_14_autostereogram.ipynb` | текстовые и геометрические автостереограммы | `cv_labs/stereogram.py` |

Задача 13 использует CPU или CUDA автоматически. При первом запуске MNIST
скачивается в `data/`, а обученные веса сохраняются в `artifacts/`. Обе папки
игнорируются Git. Для установки CPU-сборки PyTorch без CUDA можно использовать
официальный индекс колёс:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  "torch>=2.10,<3" "torchvision>=0.25,<1"
python -m pip install -r requirements.txt
```

Запуск тестов только для заданий 11–14:

```bash
python -m unittest \
  tests.test_matching \
  tests.test_segmentation \
  tests.test_mnist_cnn \
  tests.test_stereogram -v
```

## Задания 15–16

| Ноутбук | Содержание | Модуль |
| --- | --- | --- |
| `task_15_optical_flow.ipynb` | Shi–Tomasi и пирамидальный Lucas–Kanade с forward–backward проверкой | `cv_labs/optical_flow.py` |
| `task_16_road_detection.ipynb` | HSV-сегментация и направленная морфология дорог | `cv_labs/roads.py` |

Спутниковый снимок `input/task_16_satellite.jpg` извлечён из исходного PDF
задания, поэтому эксперимент не зависит от сетевых ресурсов.

Запуск тестов заданий 15–16:

```bash
python -m unittest tests.test_optical_flow tests.test_roads -v
```

OpenCV обычно хранит цветные изображения в порядке BGR, а Matplotlib ожидает
RGB. Перед `plt.imshow` преобразуйте цвет:

```python
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

## Запуск JupyterLab

```bash
cd ~/Projects/opencv-course
source .venv/bin/activate
jupyter lab
```

Остановить сервер: `Control-C` в том же терминале.

## Первая обработка своего изображения

Положите файл `input.jpg` в корень проекта и выполните:

```bash
python lesson_01.py
```

Результат появится в `output/gray.jpg`.

## Если что-то сломалось

Сначала убедитесь, что активировано правильное окружение:

```bash
cd ~/Projects/opencv-course
source .venv/bin/activate
which python
python -c "import cv2; print(cv2.__version__)"
```

Если пакеты повреждены или потерялись, переустановите их:

```bash
python -m pip install -r requirements.txt
```

Если окружение окончательно запуталось, его можно пересоздать. Все ваши `.py`
и `.ipynb` останутся на месте; удаляется только набор установленных пакетов:

```bash
deactivate 2>/dev/null || true
rm -rf .venv
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_opencv.py
```

Типичные причины ошибок:

- `ModuleNotFoundError: cv2` — запущен не тот Python или пакет не установлен.
- `imread(...): can't open/read file` — неверный путь к изображению.
- Неверные цвета в Matplotlib — забыто преобразование BGR → RGB.
- Камера не открывается — macOS не выдала терминалу или IDE доступ к камере.
- `pip` ставит пакет не туда — используйте `python -m pip`, а не просто `pip`.

## Настройка PyCharm

Откройте папку `~/Projects/opencv-course`, затем выберите интерпретатор:

`Settings → Project → Python Interpreter → Add Interpreter → Existing`

Путь к интерпретатору:

`~/Projects/opencv-course/.venv/bin/python`
