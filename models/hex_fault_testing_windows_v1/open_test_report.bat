@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist "latest_test_run.txt" (
    echo No completed test run found.
    exit /b 1
)
set /p HEX_TEST_DIR=<latest_test_run.txt
if not exist "%HEX_TEST_DIR%\report.html" (
    echo Report not found.
    exit /b 1
)
start "" "%HEX_TEST_DIR%\report.html"
