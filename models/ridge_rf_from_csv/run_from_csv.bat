@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create .venv and install requirements first. See README_KO.md.
  exit /b 1
)
if "%~1"=="" (
  echo Usage: run_from_csv.bat --data-root "D:\your_raw_data" --jobs 4
  exit /b 1
)
".venv\Scripts\python.exe" run_comparison.py %*
exit /b %errorlevel%
