@echo off
REM Install script for Fake News Detection Model
REM Run this script to properly install all dependencies for Python 3.13

echo.
echo ============================================================================
echo FAKE NEWS DETECTION MODEL - INSTALLATION SCRIPT
echo ============================================================================
echo.

REM Check if pip exists
python -m pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python pip is not installed or not in PATH
    echo Please ensure Python is installed and added to PATH
    pause
    exit /b 1
)

echo Step 1: Upgrading pip, setuptools, and wheel...
echo ---------------------------------------------------------------------------
python -m pip install --upgrade pip setuptools wheel --no-cache-dir
if %errorlevel% neq 0 (
    echo ERROR: Failed to upgrade pip, setuptools, and wheel
    pause
    exit /b 1
)
echo ✓ pip, setuptools, and wheel upgraded

echo.
echo Step 2: Installing dependencies from requirements.txt...
echo ---------------------------------------------------------------------------
python -m pip install -r requirements.txt --no-cache-dir
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo ✓ All dependencies installed successfully

echo.
echo Step 3: Verifying installation...
echo ---------------------------------------------------------------------------
python -c "import numpy, pandas, sklearn, xgboost; print('✓ All packages imported successfully')" >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Package verification failed
    pause
    exit /b 1
)
echo ✓ Package verification passed

echo.
echo ============================================================================
echo ✓ INSTALLATION COMPLETE!
echo ============================================================================
echo.
echo Next steps:
echo   1. Run the quick start: python QUICKSTART.py
echo   2. Run examples: python examples.py
echo   3. Start the API: python fake_news_api.py
echo.
pause
