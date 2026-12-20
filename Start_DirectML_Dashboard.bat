@echo off
cd /d "%~dp0"
echo Starting YOLO DirectML dashboard and opening the browser...
del /q "directml_startup.log" 2>nul
start "YOLO DirectML Server" cmd /k "set YOLO_USE_DIRECTML=1 && C:\Users\chana\yolo-venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 > directml_startup.log 2>&1"
timeout /t 8 /nobreak >nul
start "" http://localhost:8501
