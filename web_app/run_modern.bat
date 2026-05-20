@echo off
echo ===================================================
echo     Alzheimer's Diagnostic System (Modern UI)
echo ===================================================
echo.
echo Installing requirements...
pip install -r requirements_api.txt

echo.
echo ===================================================
echo.
echo SERVER RUNNING! Open your browser to:
echo http://localhost:8005
echo.
echo ===================================================
echo.
echo Starting FastAPI Web Server...
python api.py
pause
