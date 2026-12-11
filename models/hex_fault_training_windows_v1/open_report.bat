@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup_windows.bat first.
    exit /b 1
)
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -c "from pathlib import Path; import os; record=Path('latest_run.txt'); assert record.exists(), 'No run found'; folder=Path(record.read_text(encoding='utf-8').strip()); report=folder/'report.html'; assert report.exists(), 'Report not ready. Check run.log and error.txt in '+str(folder); print('Report:',report); print('Share this file:',folder/'review_results.zip'); os.startfile(str(report))"
exit /b %errorlevel%
