@echo off
cd /d "%~dp0.."
echo === 3. Exporting ONNX and INT8 models ===
.\venv\Scripts\python.exe -u export_onnx.py
if errorlevel 1 (
    echo [ERROR] export_onnx.py failed!
    pause
    exit /b 1
)
echo [DONE] ONNX models exported to models\onnx\
pause
