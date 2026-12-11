@echo off
cd /d "%~dp0.."
set GLOG_minloglevel=3
set TF_CPP_MIN_LOG_LEVEL=3
set ABSL_MIN_LOG_LEVEL=3
echo === 1. Extracting 30-frame pose dataset ===
.\venv\Scripts\python.exe -u extract_dataset.py
if errorlevel 1 (
    echo [ERROR] extract_dataset.py failed!
    pause
    exit /b 1
)
echo [DONE] Dataset extracted to data\processed\dataset.npz
pause
