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
