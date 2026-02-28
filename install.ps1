# Installation Script - Fake News Detection Model
Write-Host ""
Write-Host "========================================================================"
Write-Host "FAKE NEWS DETECTION - INSTALLATION" -ForegroundColor Cyan
Write-Host "========================================================================"
Write-Host ""

# Verify Python
python --version
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python not found" -ForegroundColor Red
    exit 1
}
Write-Host "Python OK" -ForegroundColor Green
Write-Host ""

# Step 1: Upgrade pip
Write-Host "Step 1: Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip setuptools wheel --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR installing pip" -ForegroundColor Red
    exit 1
}
Write-Host "Step 1 DONE" -ForegroundColor Green
Write-Host ""

# Step 2: Install packages
Write-Host "Step 2: Installing packages..." -ForegroundColor Yellow
python -m pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR installing packages" -ForegroundColor Red
    exit 1
}
Write-Host "Step 2 DONE" -ForegroundColor Green
Write-Host ""

# Step 3: Verify
Write-Host "Step 3: Verifying..." -ForegroundColor Yellow
python -c "import numpy, pandas, sklearn, xgboost; print('OK')"
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Verification failed" -ForegroundColor Red
    exit 1
}
Write-Host "Step 3 DONE" -ForegroundColor Green
Write-Host ""

# Success
Write-Host "========================================================================"
Write-Host "INSTALLATION COMPLETE!" -ForegroundColor Green
Write-Host "========================================================================"
Write-Host ""
Write-Host "Next steps:"
Write-Host "  python QUICKSTART.py"
Write-Host "  python examples.py"
Write-Host "  python fake_news_api.py"
Write-Host ""
