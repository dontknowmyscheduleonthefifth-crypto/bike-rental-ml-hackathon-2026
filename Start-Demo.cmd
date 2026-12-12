@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" bike_serve.py --browser
) else (
  where uv.exe >nul 2>nul
  if errorlevel 1 (
    echo Create .venv with Python 3.12 as shown in README.md or install uv.
    pause
    exit /b 1
  )
  uv.exe run --no-project --python 3.12 --with-requirements requirements-demo.txt python bike_serve.py --browser
)
if errorlevel 1 pause
