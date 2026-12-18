# Итоговый проект по дисциплине "Методы и Алгоритмы Машинного обучения" ТюмГУ 2026.

**Преподаватель:** Зитцер Данил Константинович

**Ссылка на соревнование:**
https://www.kaggle.com/competitions/utmn-sku-sales-forecast-2026

**Название команды в соревновании:** Aliev1-Bulatov2

**Состав команды:**
- Алиев Альберт Динарович
- Булатов Илья Андреевич

**О соревновании:**
Нужно спрогнозировать месячные продажи 1656 товаров (англ. stock keeping unit, SKU) на три месяца вперёд: на декабрь 2021, январь 2022 и февраль 2022.

Дана история продаж с января 2019 по ноябрь 2021. В ней есть то, что встречается в реальных данных: сезонность, резкие изменения спроса, новые и выведенные товары, большой разброс объёмов, нули и отрицательные значения.

*(Подробнее можно узнать, перейдя по ссылке выше)*


## Запуск генерации сабмита

**Требования к запуску:** стандартный Python 3.9–3.13.

### 1. Клонирование репозитория

**SSH:**
```bash
git clone git@github.com:westbee-dev/kaggle-mamo-2026.git
cd kaggle-mamo-2026
```

**HTTPS:**
```bash
git clone https://github.com/westbee-dev/kaggle-mamo-2026.git
cd kaggle-mamo-2026
```

### 2. Данные
Поместите внутрь репозитория папку data с наборами данных: `train.csv`, `test.csv` и `sample_submission.csv`:
```text
kaggle-mamo-2026/
└── data/
    ├── sample_submission.csv
    ├── test.csv
    └── train.csv
```

### 3. Создание и активация виртуального окружения и установка зависимостей из requirements.txt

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

Скрипт выполняется около 2–3 минут на CPU и сохраняет `submission.csv` в корень проекта:

### Альтернативный запуск на Windows (`make_submission.bat`)
После клонирования репозитория и добавления файлов в `data/` можно запустить скрипт двойным кликом по `make_submission.bat` в Проводнике Windows (или из командной строки `make_submission.bat`). Батник сам проверит данные, создаст `venv`, установит зависимости из `requirements.txt` и запустит `make_submission.py`.


