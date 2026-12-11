@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "HEX_PY_CMD="
for %%V in (3.12 3.11 3.10 3.13) do (
    py -%%V -c "import struct; assert struct.calcsize('P')==8" >nul 2>&1
    if not errorlevel 1 (
        set "HEX_PY_CMD=py -%%V"
        goto :python_found
    )
)
python -c "import sys,struct; assert (3,10) <= sys.version_info[:2] <= (3,13) and struct.calcsize('P')==8" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Install 64-bit Python 3.12 with the Python launcher, then retry.
    echo Supported Python versions: 3.10, 3.11, 3.12, 3.13.
    exit /b 1
)
set "HEX_PY_CMD=python"
:python_found
echo Using %HEX_PY_CMD%
%HEX_PY_CMD% -m venv .venv
if errorlevel 1 goto :setup_failed
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :setup_failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :setup_failed
".venv\Scripts\python.exe" -c "import sklearn; print('Setup complete. scikit-learn:', sklearn.__version__)"
exit /b %errorlevel%
:setup_failed
echo ERROR: Setup failed. Copy the error above for troubleshooting.
exit /b 1
