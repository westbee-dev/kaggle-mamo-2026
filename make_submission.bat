@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist "data\train.csv" (
    echo [Error] File not found: data\train.csv
    echo Put train.csv and sample_submission.csv into the data\ folder.
    pause
    exit /b 1
)

if not exist "data\sample_submission.csv" (
    echo [Error] File not found: data\sample_submission.csv
    echo Put train.csv and sample_submission.csv into the data\ folder.
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" goto :create_venv
goto :run_script

:create_venv
echo Creating virtual environment venv...
where py >nul 2>&1
if errorlevel 1 (
    python -m venv venv
) else (
    py -3 -m venv venv
)
if errorlevel 1 (
    echo [Error] Failed to create venv. Make sure Python is installed and added to PATH.
    pause
    exit /b 1
)

echo Installing dependencies from requirements.txt...
"venv\Scripts\python.exe" -m pip install --upgrade pip
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [Error] Failed to install dependencies.
    pause
    exit /b 1
)

:run_script
echo Running make_submission.py...
"venv\Scripts\python.exe" make_submission.py
if errorlevel 1 (
    echo.
    echo [Error] Script finished with an error.
    pause
    exit /b 1
)

echo.
echo Done! submission.csv has been generated.
pause
