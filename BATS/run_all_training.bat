@echo off
cd /d "%~dp0.."
set GLOG_minloglevel=3
set TF_CPP_MIN_LOG_LEVEL=3
set ABSL_MIN_LOG_LEVEL=3
echo === Step 1/3: Extracting dataset ===
.\venv\Scripts\python.exe -u extract_dataset.py
if errorlevel 1 goto :err

echo.
echo === Step 2/3: Training benchmark models ===
.\venv\Scripts\python.exe -u train_benchmark.py
if errorlevel 1 goto :err

echo.
echo === Step 3/3: Exporting ONNX and INT8 ===
.\venv\Scripts\python.exe -u export_onnx.py
if errorlevel 1 goto :err

echo.
echo [SUCCESS] All 3 steps completed!
pause
exit /b 0

:err
echo.
echo [ERROR] A step failed. Check the output above.
pause
exit /b 1
