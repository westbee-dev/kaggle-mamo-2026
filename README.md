# Итоговый проект МАМО 2026. ТЮМГУ

*Состав команды:*
- Алиев Альберт Динарович
- Булатов Илья Андреевич

## Запуск генерации сабмита

**Требования:** стандартный Python 3.9–3.13 (с [python.org](https://www.python.org/downloads/)).  
> На Windows используйте обычный **Git Bash** (или CMD). Не запускайте из-под MSYS2 / `UCRT64` — его встроенный Python не поддерживает готовые `.whl`-пакеты PyPI и пытается компилировать `pandas` из исходников.

### 1. Клонирование репозитория
```bash
git clone git@github.com:westbee-dev/kaggle-mamo-2026.git
cd kaggle-mamo-2026
```
*(или по HTTPS: `git clone https://github.com/westbee-dev/kaggle-mamo-2026.git`)*

### 2. Данные
Папка `data/` не хранится в Git (см. `.gitignore`). Создайте её и поместите внутрь `train.csv` и `sample_submission.csv`:
```text
kaggle-mamo-2026/
└── data/
    ├── train.csv
    └── sample_submission.csv
```

### 3. Установка зависимостей
**Git Bash (Windows):**
```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

**Bash (macOS / Linux):**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Запуск
```bash
python make_submission.py
```

Скрипт выведет метрики 4-сезонной CV (`WAPE`, `median_MASE`) и LOCO-проверки, после чего сохранит итоговый файл `submission.csv` в корне проекта (время выполнения — около 3 минут).

### Альтернативный запуск на Windows (`make_submission.bat`)
После клонирования репозитория и добавления файлов в `data/` можно запустить скрипт двойным кликом по `make_submission.bat` в Проводнике Windows (или из командной строки `make_submission.bat`). Батник сам проверит данные, создаст `venv`, установит зависимости из `requirements.txt` и запустит `make_submission.py`.


