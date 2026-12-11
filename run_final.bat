@echo off
title AutoValue Egypt - Used Car Price Prediction Website
cd /d "%~dp0"

echo ==================================================
echo   AutoValue Egypt - Used Car Price Regression
echo ==================================================
echo.

python -c "import pandas, sklearn, xgboost, joblib, matplotlib, flask" 2>nul
if errorlevel 1 (
    echo Installing missing Python packages from requirements.txt ...
    python -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)

if not exist "hatla2ee_cleaned.csv" (
    echo [1/3] Cleaning dataset...
    python clean_data.py
    if errorlevel 1 goto :error
)

if not exist "best_car_price_model.joblib" (
    echo [2/3] Training models...
    python train_models.py
    if errorlevel 1 goto :error
)

if not exist "plots\model_comparison.png" (
    echo [3/3] Generating plots...
    python generate_plots.py
    if errorlevel 1 goto :error
)

echo Starting AutoValue Egypt Web App at http://127.0.0.1:5000 ...
echo (Close this window or press Ctrl+C to stop the server)
echo.
start "" "http://127.0.0.1:5000"
python web_app.py --host 127.0.0.1 --port 5000
goto :eof

:error
echo.
echo An error occurred. Press any key to exit.
pause >nul
