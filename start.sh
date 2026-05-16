#!/bin/bash
set -e
echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║      Image Inpainting — GenAI Demo           ║"
echo "║      FastAPI + PyTorch Backend               ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# Kiểm tra Python
if ! command -v python3 &>/dev/null; then
  echo "[ERROR] Python3 chưa cài. Chạy: sudo apt install python3"
  exit 1
fi
echo "[OK] $(python3 --version)"

# Tạo venv
if [ ! -d "venv" ]; then
  echo "[INFO] Tạo virtual environment..."
  python3 -m venv venv
fi

source venv/bin/activate

# Cài thư viện
if ! python3 -c "import fastapi" &>/dev/null; then
  echo "[INFO] Cài thư viện..."
  pip install -r requirements.txt -q
fi
echo "[OK] Thư viện sẵn sàng."

# Tạo weights dir
mkdir -p weights

# Mở frontend
echo "[INFO] Mở frontend..."
if command -v xdg-open &>/dev/null; then
  xdg-open frontend/index.html &
elif command -v open &>/dev/null; then
  open frontend/index.html &
fi

# Chạy server
echo ""
echo "[SERVER] Khởi động tại http://localhost:8000"
echo "[SERVER] API docs  tại http://localhost:8000/docs"
echo "[SERVER] Nhấn Ctrl+C để dừng"
echo ""
cd backend
python3 -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
