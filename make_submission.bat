@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "data\train.csv" (
    echo [Ошибка] Не найден файл data\train.csv
    echo Положите train.csv и sample_submission.csv в папку data\
    pause
    exit /b 1
)

if not exist "data\sample_submission.csv" (
    echo [Ошибка] Не найден файл data\sample_submission.csv
    echo Положите train.csv и sample_submission.csv в папку data\
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo Создаю виртуальное окружение venv...
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3 -m venv venv
    ) else (
        python -m venv venv
    )
    if errorlevel 1 (
        echo [Ошибка] Не удалось создать venv. Проверьте, что Python установлен и добавлен в PATH.
        pause
        exit /b 1
    )

    echo Устанавливаю зависимости из requirements.txt...
    "venv\Scripts\python.exe" -m pip install --upgrade pip
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Ошибка] Не удалось установить зависимости.
        pause
        exit /b 1
    )
)

echo Запускаю make_submission.py...
"venv\Scripts\python.exe" make_submission.py
if errorlevel 1 (
    echo.
    echo [Ошибка] Скрипт завершился с ошибкой.
    pause
    exit /b 1
)

echo.
echo Готово! Файл submission.csv сформирован.
pause
