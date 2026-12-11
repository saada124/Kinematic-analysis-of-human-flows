@echo off
cd /d "%~dp0.."
echo === 2. Training MLP, 1D-CNN, and Bi-LSTM ===
.\venv\Scripts\python.exe -u train_benchmark.py
if errorlevel 1 (
    echo [ERROR] train_benchmark.py failed!
    pause
    exit /b 1
)
echo [DONE] Models trained and benchmarked.
pause
