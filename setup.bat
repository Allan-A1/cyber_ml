@echo off
echo ====================================
echo Cyberbullying Detection Setup
echo ====================================
echo.

echo [1/4] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo Error: Failed to create virtual environment
    pause
    exit /b 1
)

echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo [3/4] Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Error: Failed to install dependencies
    pause
    exit /b 1
)

echo [4/4] Setup complete!
echo.
echo ====================================
echo Next Steps:
echo ====================================
echo 1. Download model files (model.pth and label_encoder.pkl)
echo 2. Place them in this directory
echo 3. Run: python app.py
echo 4. Open browser to: http://127.0.0.1:5000
echo ====================================
echo.

pause
