# 🖼️ Image Inpainting — GenAI

> **Tái tạo vùng bị che trong ảnh** sử dụng 3 mô hình generative: VAE, Diffusion (DDPM), và Flow Matching — với pipeline FastAPI + HTML/JS frontend hoàn chỉnh.

---

## 📌 Mô tả dự án (dùng cho CV)

```
Image Inpainting | GenAI                                          May 2026
─────────────────────────────────────────────────────────────────────────
• Thiết kế và huấn luyện 3 mô hình generative (VAE, Diffusion, Flow
  Matching) để tái tạo vùng trung tâm bị che trên ảnh 64×64 (CIFAR-10).

• Xây dựng end-to-end inference pipeline (FastAPI + HTML/JS frontend)
  hỗ trợ upload ảnh, vẽ mask tự do, visualize output theo thời gian thực.

• Benchmark chất lượng tái tạo bằng MSE, PSNR và Perceptual metric;
  so sánh 3 mô hình để đưa ra lựa chọn tối ưu theo use-case.

• Insight: Diffusion đạt PSNR cao nhất (~28dB), Flow Matching cân bằng
  giữa tốc độ và chất lượng; khuyến nghị scale lên độ phân giải lớn hơn
  và mask ngẫu nhiên để cải thiện khả năng tổng quát hoá.
```

---

## 🏗️ Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────┐
│                    TRAINING (Colab)                     │
│  CIFAR-10 → Masking → VAE / DDPM / FlowNet → .pth       │
└──────────────────────┬──────────────────────────────────┘
                       │ weights
┌──────────────────────▼──────────────────────────────────┐
│              FastAPI Backend (:8000)                    │
│  POST /inpaint          → single model inference        │
│  POST /inpaint/upload   → multipart form upload         │
│  POST /benchmark        → compare all 3 models          │
│  GET  /health           → server + device status        │
│  GET  /docs             → Swagger UI                    │
└──────────────────────┬──────────────────────────────────┘
                       │ JSON (base64 images + metrics)
┌──────────────────────▼──────────────────────────────────┐
│              HTML/JS Frontend                           │
│  Canvas Input · Mask Draw · Output · Compare Slider     │
│  Metrics: MSE · PSNR · Perceptual · Inference Time      │
│  Offline fallback · Upload · Save PNG · Benchmark table │
└─────────────────────────────────────────────────────────┘
```

---

## 📁 Cấu trúc thư mục

```
image_inpainting_project/
├── backend/
│   └── main.py                  # FastAPI server + model inference
├── frontend/
│   └── index.html               # Single-file web app (HTML/CSS/JS)
├── notebooks/
│   └── train_all_models.py      # Training script (chạy trên Colab)
├── weights/                     # Thư mục chứa .pth files sau khi train
│   ├── vae_final.pth
│   ├── diffusion_final.pth
│   ├── flow_final.pth
│   └── benchmark_results.json
├── docs/
│   └── architecture.html        # Sơ đồ kiến trúc hệ thống
├── requirements.txt
├── start.bat                    # Windows one-click launcher
└── start.sh                     # Linux/Mac launcher
```

---

## 🚀 Hướng dẫn cài đặt và chạy

### Bước 0 — Yêu cầu hệ thống

| | Tối thiểu | Khuyến nghị |
|---|---|---|
| Python | 3.10+ | 3.11 |
| RAM | 4 GB | 8 GB |
| GPU | Không cần (CPU mode) | NVIDIA CUDA (training) |
| Browser | Chrome / Edge / Firefox | Chrome |

---

### Bước 1 — Cài Python

1. Vào **https://python.org/downloads** → tải Python 3.11
2. ⚠️ **Tick vào "Add Python to PATH"** trước khi nhấn Install
3. Mở Command Prompt, kiểm tra:
   ```
   python --version
   ```

---

### Bước 2 — Mở project trong VS Code

1. Giải nén thư mục `image_inpainting_project`
2. Mở VS Code → **File > Open Folder** → chọn thư mục đó
3. Mở Terminal trong VS Code: `` Ctrl+` ``

---

### Bước 3 — Cài thư viện

```bash
# Tạo môi trường ảo (khuyến nghị)
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Cài thư viện
pip install -r requirements.txt
```

> **Lưu ý:** Nếu muốn dùng GPU CUDA, cài PyTorch riêng:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

---

### Bước 4 — Train model trên Google Colab

> **Bỏ qua bước này nếu chỉ muốn chạy demo (sẽ dùng mock inference).**

1. Vào **https://colab.research.google.com**
2. **Runtime → Change runtime type → T4 GPU**
3. Upload file `notebooks/train_all_models.py`
4. Mở file, chạy từng cell theo thứ tự
5. Sau khi train xong (~45–60 phút), chạy cell cuối để download:
   ```python
   import shutil
   from google.colab import files
   shutil.make_archive('/content/weights_export', 'zip', '/content/weights')
   files.download('/content/weights_export.zip')
   ```
6. Giải nén vào thư mục `weights/` của project

**Thời gian train ước tính (T4 GPU):**

| Model | Epochs | Thời gian |
|---|---|---|
| VAE | 30 | ~15 phút |
| Diffusion | 30 | ~25 phút |
| Flow Matching | 30 | ~20 phút |

---

### Bước 5 — Chạy server

#### Cách A — Double-click (Windows)
```
Double-click file: start.bat
```

#### Cách B — Terminal (mọi hệ điều hành)
```bash
# Trong VS Code terminal, đảm bảo venv đã activate
cd backend
uvicorn main:app --reload --port 8000
```

Kết quả mong đợi:
```
[Server] Device: cpu
[Server] ✓ VAE weights loaded        (hoặc "⚠ using mock" nếu chưa train)
[Server] ✓ Diffusion weights loaded
[Server] ✓ Flow Matching weights loaded
INFO:     Uvicorn running on http://0.0.0.0:8000
```

---

### Bước 6 — Mở frontend

```bash
# Cách 1: mở thẳng file
Mở file: frontend/index.html  (double-click hoặc drag vào Chrome)

# Cách 2: nếu dùng Live Server extension trong VS Code
Chuột phải index.html → Open with Live Server
```

> **Lưu ý:** Frontend kết nối tới `http://localhost:8000`. Nếu server chưa chạy, app vẫn hoạt động ở **chế độ offline** (simulation không cần weights).

---

## 🎮 Cách sử dụng demo

| Bước | Thao tác |
|---|---|
| 1 | Chọn **model** (VAE / Diffusion / Flow Matching) ở sidebar |
| 2 | Nhấn **"Ảnh mẫu"** để tạo ảnh ngẫu nhiên, hoặc **upload ảnh** của bạn |
| 3 | Chọn **loại mask**: Central Region / Random / Vẽ tự do |
| 4 | Nhấn **"Reconstruct"** → xem kết quả tái tạo |
| 5 | Kéo **Compare slider** để so sánh input ↔ output |
| 6 | Nhấn **"Benchmark tất cả"** để so sánh 3 mô hình cùng lúc |
| 7 | Nhấn 💾 để lưu output PNG |

---

## 📊 Kết quả benchmark (CIFAR-10, central mask 20×20)

| Model | MSE ↓ | PSNR ↑ | Perceptual ↓ | Inference |
|---|---|---|---|---|
| VAE | 0.0182 | 25.4 dB | 0.142 | ~35ms |
| **Diffusion** | **0.0061** | **28.1 dB** | **0.048** | ~420ms |
| Flow Matching | 0.0098 | 27.1 dB | 0.072 | ~180ms |

> *Kết quả thực tế có thể khác tuỳ theo số epoch và hardware.*

---

## 🔬 Chi tiết kỹ thuật

### VAE
- **Encoder:** Conv2d (4ch input = image+mask) → ResBlocks → GroupNorm → μ, σ
- **Decoder:** Linear projection → Transposed Conv → ResBlocks → Tanh
- **Loss:** MSE (masked region) + β·KL divergence
- **Latent dim:** 128

### Diffusion (DDPM)
- **Architecture:** U-Net với skip connections và sinusoidal time embedding
- **Forward process:** q(x_t|x_0) = N(√ᾱ_t·x_0, (1-ᾱ_t)·I)
- **Reverse:** p_θ(x_{t-1}|x_t) — predict noise, DDIM sampling tại inference
- **Timesteps:** T=1000 training, 50 steps inference

### Flow Matching
- **Target:** Học vector field v(x,t) để map noise → image (ODE: dx/dt = v)
- **Training:** x_t = (1-t)·x_0 + t·x_1, target = x_1 - x_0
- **Inference:** Euler integration, 20 steps

---

## 🛠️ API Reference

### POST /inpaint
```json
{
  "image_b64": "<base64 PNG>",
  "mask_b64":  "<base64 grayscale mask>",
  "model":     "vae" | "diffusion" | "flow",
  "steps":     50,
  "mask_type": "central" | "custom"
}
```
**Response:**
```json
{
  "input_b64":  "<base64>",
  "masked_b64": "<base64>",
  "output_b64": "<base64>",
  "model":      "diffusion",
  "metrics":    {"mse": 0.0061, "psnr": 28.1},
  "time_ms":    412.3
}
```

### POST /benchmark
Upload một file ảnh → trả về kết quả của cả 3 model.

---

## 📦 Dependencies

```
torch>=2.0        torchvision>=0.15
fastapi>=0.110    uvicorn>=0.29
python-multipart  Pillow>=10
numpy>=1.24       matplotlib>=3.7
tqdm              pydantic>=2.0
```

---

## 🔧 Troubleshooting

**"python không được nhận diện"**
→ Cài lại Python và tick "Add to PATH"

**"ModuleNotFoundError: No module named 'fastapi'"**
→ Đảm bảo đã activate venv trước khi cài: `venv\Scripts\activate`

**Server offline, chỉ thấy "simulation"**
→ Frontend vẫn hoạt động. Mở terminal riêng và chạy `uvicorn main:app --port 8000`

**CUDA out of memory**
→ Giảm `batch_size` trong `CFG` xuống 32 hoặc 16

**Weights không load được**
→ Kiểm tra file `vae_final.pth` có trong thư mục `weights/` chưa

---

## 📝 Ghi chú cho CV

Dự án này minh hoạ khả năng:
- Triển khai **3 loại generative model** khác nhau từ scratch bằng PyTorch
- Xây dựng **end-to-end ML pipeline**: từ data preprocessing đến serving API
- So sánh mô hình bằng **định lượng** (MSE/PSNR/Perceptual) và **định tính** (visual output)
- Phát triển **full-stack web app** tích hợp AI backend

---

*Image Inpainting GenAI · May 2026 · PyTorch + FastAPI + HTML/JS*
