# Итоговый проект МАМО 2026. ТЮМГУ

*Состав команды:*
- Алиев Альберт Динарович
- Булатов Илья Андреевич

## Запуск генерации сабмита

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
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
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

