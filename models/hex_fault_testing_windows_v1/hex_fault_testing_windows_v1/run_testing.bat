@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "HEX_TRAIN_PY=%~dp0..\hex_fault_training_windows_v1\.venv\Scripts\python.exe"
if not exist "%HEX_TRAIN_PY%" (
    echo Existing training environment not found.
    echo Keep this folder next to hex_fault_training_windows_v1 in Downloads.
    exit /b 1
)
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
"%HEX_TRAIN_PY%" -u evaluate.py %*
exit /b %errorlevel%
