@echo off
chcp 65001 >nul
title Image Inpainting — GenAI Server

echo.
echo ╔══════════════════════════════════════════════╗
echo ║      Image Inpainting — GenAI Demo           ║
echo ║      FastAPI + PyTorch Backend               ║
echo ╚══════════════════════════════════════════════╝
echo.

REM ── Kiểm tra Python ──────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python chưa được cài. Tải tại https://python.org
    pause
    exit /b 1
)
echo [OK] Python found.

REM ── Tạo virtual environment nếu chưa có ─────────
if not exist "venv\" (
    echo [INFO] Tạo virtual environment...
    python -m venv venv
)

REM ── Activate venv ────────────────────────────────
call venv\Scripts\activate.bat

REM ── Cài thư viện nếu cần ─────────────────────────
echo [INFO] Kiểm tra thư viện...
pip show fastapi >nul 2>&1
if errorlevel 1 (
    echo [INFO] Cài thư viện lần đầu (có thể mất vài phút)...
    pip install -r requirements.txt --quiet
    if errorlevel 1 (
        echo [ERROR] Cài thư viện thất bại!
        pause
        exit /b 1
    )
)
echo [OK] Thư viện đã sẵn sàng.

REM ── Tạo thư mục weights nếu chưa có ─────────────
if not exist "weights\" mkdir weights
echo [INFO] Thư mục weights: %cd%\weights

REM ── Mở browser ───────────────────────────────────
echo [INFO] Mở trình duyệt...
timeout /t 2 /nobreak >nul
start "" "frontend\index.html"

REM ── Chạy FastAPI server ───────────────────────────
echo.
echo [SERVER] Khởi động tại http://localhost:8000
echo [SERVER] API docs  tại http://localhost:8000/docs
echo [SERVER] Nhấn Ctrl+C để dừng
echo.
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload

pause
