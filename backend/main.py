"""
Image Inpainting — FastAPI Backend
===================================
Chạy: uvicorn main:app --reload --port 8000
API docs: http://localhost:8000/docs
"""

import os, io, json, time, math, base64
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

# ── Config ────────────────────────────────────────────────────
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE    = 64
LATENT_DIM  = 128
WEIGHTS_DIR = Path(__file__).parent.parent / "weights"

print(f"[Server] Device: {DEVICE}")
print(f"[Server] Weights dir: {WEIGHTS_DIR}")

# ══════════════════════════════════════════════════════════════
#  MODEL DEFINITIONS (phải match với train_all_models.py)
# ══════════════════════════════════════════════════════════════

class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, ch), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.GroupNorm(8, ch), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
    def forward(self, x): return x + self.net(x)

class VAEEncoder(nn.Module):
    def __init__(self, in_ch=4, base=64, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, 1, 1), ResBlock(base),
            nn.Conv2d(base, base*2, 4, 2, 1), ResBlock(base*2),
            nn.Conv2d(base*2, base*4, 4, 2, 1), ResBlock(base*4),
            nn.Conv2d(base*4, base*4, 4, 2, 1), ResBlock(base*4),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.mu_head   = nn.Linear(base*4, latent_dim)
        self.logv_head = nn.Linear(base*4, latent_dim)
    def forward(self, x):
        h = self.net(x)
        return self.mu_head(h), self.logv_head(h)

class VAEDecoder(nn.Module):
    def __init__(self, latent_dim=128, base=64):
        super().__init__()
        self.proj = nn.Linear(latent_dim, base*4*8*8)
        self.net  = nn.Sequential(
            ResBlock(base*4),
            nn.ConvTranspose2d(base*4, base*2, 4, 2, 1), ResBlock(base*2),
            nn.ConvTranspose2d(base*2, base,   4, 2, 1), ResBlock(base),
            nn.ConvTranspose2d(base,   base,   4, 2, 1), ResBlock(base),
            nn.GroupNorm(8, base), nn.SiLU(),
            nn.Conv2d(base, 3, 3, 1, 1), nn.Tanh(),
        )
    def forward(self, z):
        return self.net(self.proj(z).view(-1, 256, 8, 8))

class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = VAEEncoder(in_ch=4, latent_dim=latent_dim)
        self.decoder = VAEDecoder(latent_dim=latent_dim)
    def forward(self, masked_img, mask):
        x = torch.cat([masked_img, mask], dim=1)
        mu, logv = self.encoder(x)
        z = mu + (0.5*logv).exp() * torch.randn_like(mu)
        return self.decoder(z), mu, logv
    def inpaint(self, masked_img, mask):
        with torch.no_grad():
            recon, _, _ = self.forward(masked_img, mask)
        return masked_img*(1-mask) + recon*mask

class SinusoidalPE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-math.log(10000)*torch.arange(half, device=t.device)/half)
        args = t[:,None].float() * freq[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pe  = SinusoidalPE(dim)
        self.mlp = nn.Sequential(nn.Linear(dim,dim*4),nn.SiLU(),nn.Linear(dim*4,dim))
    def forward(self, t): return self.mlp(self.pe(t))

class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1  = nn.GroupNorm(8, in_ch)
        self.conv1  = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2  = nn.GroupNorm(8, out_ch)
        self.conv2  = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.skip   = nn.Conv2d(in_ch, out_ch, 1) if in_ch!=out_ch else nn.Identity()
    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:,:,None,None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class UNet(nn.Module):
    def __init__(self, in_ch=4, base=64, t_dim=128):
        super().__init__()
        self.t_emb = TimeEmbedding(t_dim)
        self.enc1  = UNetBlock(in_ch, base,   t_dim); self.down1=nn.Conv2d(base,  base,  4,2,1)
        self.enc2  = UNetBlock(base,  base*2, t_dim); self.down2=nn.Conv2d(base*2,base*2,4,2,1)
        self.enc3  = UNetBlock(base*2,base*4, t_dim); self.down3=nn.Conv2d(base*4,base*4,4,2,1)
        self.mid1  = UNetBlock(base*4,base*4, t_dim)
        self.mid2  = UNetBlock(base*4,base*4, t_dim)
        self.up3   = nn.ConvTranspose2d(base*4,base*4,4,2,1)
        self.dec3  = UNetBlock(base*8,base*2, t_dim)
        self.up2   = nn.ConvTranspose2d(base*2,base*2,4,2,1)
        self.dec2  = UNetBlock(base*4,base,   t_dim)
        self.up1   = nn.ConvTranspose2d(base,  base,  4,2,1)
        self.dec1  = UNetBlock(base*2,base,   t_dim)
        self.out   = nn.Conv2d(base, 3, 1)
    def forward(self, x, t, mask):
        inp = torch.cat([x, mask], dim=1)
        te  = self.t_emb(t)
        e1=self.enc1(inp,te); e2=self.enc2(self.down1(e1),te); e3=self.enc3(self.down2(e2),te)
        m=self.mid2(self.mid1(self.down3(e3),te),te)
        d3=self.dec3(torch.cat([self.up3(m),e3],1),te)
        d2=self.dec2(torch.cat([self.up2(d3),e2],1),te)
        d1=self.dec1(torch.cat([self.up1(d2),e1],1),te)
        return self.out(d1)

class FlowNet(nn.Module):
    def __init__(self, in_ch=4, base=64, t_dim=128):
        super().__init__()
        self.t_emb = TimeEmbedding(t_dim)
        self.enc1  = UNetBlock(in_ch, base,   t_dim); self.down1=nn.Conv2d(base,  base,  4,2,1)
        self.enc2  = UNetBlock(base,  base*2, t_dim); self.down2=nn.Conv2d(base*2,base*2,4,2,1)
        self.enc3  = UNetBlock(base*2,base*4, t_dim); self.down3=nn.Conv2d(base*4,base*4,4,2,1)
        self.mid   = UNetBlock(base*4,base*4, t_dim)
        self.up3   = nn.ConvTranspose2d(base*4,base*4,4,2,1)
        self.dec3  = UNetBlock(base*8,base*2, t_dim)
        self.up2   = nn.ConvTranspose2d(base*2,base*2,4,2,1)
        self.dec2  = UNetBlock(base*4,base,   t_dim)
        self.up1   = nn.ConvTranspose2d(base,  base,  4,2,1)
        self.dec1  = UNetBlock(base*2,base,   t_dim)
        self.out   = nn.Conv2d(base, 3, 1)
    def forward(self, x, t, mask):
        t_int = (t*999).long().clamp(0,999)
        inp   = torch.cat([x, mask], dim=1)
        te    = self.t_emb(t_int)
        e1=self.enc1(inp,te); e2=self.enc2(self.down1(e1),te); e3=self.enc3(self.down2(e2),te)
        m=self.mid(self.down3(e3),te)
        d3=self.dec3(torch.cat([self.up3(m),e3],1),te)
        d2=self.dec2(torch.cat([self.up2(d3),e2],1),te)
        d1=self.dec1(torch.cat([self.up1(d2),e1],1),te)
        return self.out(d1)

# ══════════════════════════════════════════════════════════════
#  MODEL LOADER
# ══════════════════════════════════════════════════════════════

class ModelManager:
    def __init__(self):
        self.models  = {}
        self.ddpm_ab = None
        self._init_ddpm_schedule()
        self._load_models()

    def _init_ddpm_schedule(self):
        T = 1000
        betas = torch.linspace(1e-4, 0.02, T, device=DEVICE)
        self.ddpm_ab = torch.cumprod(1-betas, 0)

    def _load_models(self):
        # VAE
        vae_path = WEIGHTS_DIR / "vae_final.pth"
        if vae_path.exists():
            m = VAE(LATENT_DIM).to(DEVICE)
            m.load_state_dict(torch.load(vae_path, map_location=DEVICE))
            m.eval()
            self.models["vae"] = m
            print("[Server] ✓ VAE weights loaded")
        else:
            print(f"[Server] ⚠ VAE weights not found at {vae_path} — using mock")
            self.models["vae"] = None

        # Diffusion (UNet)
        diff_path = WEIGHTS_DIR / "diffusion_final.pth"
        if diff_path.exists():
            m = UNet(in_ch=4, base=64).to(DEVICE)
            m.load_state_dict(torch.load(diff_path, map_location=DEVICE))
            m.eval()
            self.models["diffusion"] = m
            print("[Server] ✓ Diffusion weights loaded")
        else:
            print(f"[Server] ⚠ Diffusion weights not found — using mock")
            self.models["diffusion"] = None

        # Flow Matching
        flow_path = WEIGHTS_DIR / "flow_final.pth"
        if flow_path.exists():
            m = FlowNet(in_ch=4, base=64).to(DEVICE)
            m.load_state_dict(torch.load(flow_path, map_location=DEVICE))
            m.eval()
            self.models["flow"] = m
            print("[Server] ✓ Flow Matching weights loaded")
        else:
            print(f"[Server] ⚠ Flow weights not found — using mock")
            self.models["flow"] = None

    @property
    def loaded(self):
        return {k: v is not None for k, v in self.models.items()}

    def inpaint_vae(self, img_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
        if self.models["vae"] is None:
            return self._mock_inpaint(img_t, mask_t, noise=0.18)
        return self.models["vae"].inpaint(img_t, mask_t)

    def inpaint_diffusion(self, img_t: torch.Tensor, mask_t: torch.Tensor,
                          steps: int = 50) -> torch.Tensor:
        if self.models["diffusion"] is None:
            return self._mock_inpaint(img_t, mask_t, noise=0.08)
        unet = self.models["diffusion"]
        with torch.no_grad():
            xt = torch.randn_like(img_t)
            skip = 1000 // steps
            timesteps = list(range(0, 1000, skip))[::-1]
            for t_idx in timesteps:
                ab   = self.ddpm_ab[t_idx]
                ab_m1= self.ddpm_ab[t_idx-1] if t_idx>0 else torch.tensor(1.0, device=DEVICE)
                beta = 1 - ab/ab_m1
                t    = torch.full((xt.shape[0],), t_idx, device=DEVICE, dtype=torch.long)
                pred = unet(xt, t, mask_t)
                x0   = ((xt - (1-ab).sqrt()*pred) / ab.sqrt()).clamp(-1,1)
                mean = (ab_m1.sqrt()*beta/(1-ab))*x0 + ((1-ab_m1).sqrt()*(1-beta/(1-ab)))*xt
                xt   = mean if t_idx==0 else mean + beta.sqrt()*torch.randn_like(xt)*0.5
                xt   = img_t*(1-mask_t) + xt*mask_t
        return xt

    def inpaint_flow(self, img_t: torch.Tensor, mask_t: torch.Tensor,
                     steps: int = 20) -> torch.Tensor:
        if self.models["flow"] is None:
            return self._mock_inpaint(img_t, mask_t, noise=0.12)
        flow = self.models["flow"]
        with torch.no_grad():
            x  = torch.randn_like(img_t)
            dt = 1.0 / steps
            for i in range(steps):
                t = torch.full((x.shape[0],), i*dt, device=DEVICE)
                v = flow(x, t, mask_t)
                x = x + dt*v
                x = img_t*(1-mask_t) + x*mask_t
        return x.clamp(-1,1)

    def _mock_inpaint(self, img_t, mask_t, noise=0.1):
        """Fallback khi chưa có weights."""
        out = img_t.clone()
        out = out * (1-mask_t) + (torch.randn_like(img_t)*noise + img_t*0.85) * mask_t
        return out.clamp(-1, 1)

manager = ModelManager()

# ══════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════

def img_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    """PIL RGB → (1,3,64,64) tensor [-1,1]"""
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 127.5 - 1.0   # [0,255]→[-1,1]
    t   = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)
    return t.to(DEVICE)

def tensor_to_b64(t: torch.Tensor) -> str:
    """(1,3,H,W) [-1,1] → base64 PNG string"""
    arr = ((t.squeeze(0).permute(1,2,0).cpu().numpy()*0.5+0.5)*255).clip(0,255).astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def mask_from_b64(b64: str, h=IMG_SIZE, w=IMG_SIZE) -> torch.Tensor:
    """base64 mask PNG (grayscale) → (1,1,H,W) float tensor"""
    data = base64.b64decode(b64)
    img  = Image.open(io.BytesIO(data)).convert("L").resize((w, h), Image.NEAREST)
    arr  = np.array(img, dtype=np.float32) / 255.0
    t    = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return (t > 0.5).float().to(DEVICE)

def central_mask(b=1, h=IMG_SIZE, w=IMG_SIZE, size=20) -> torch.Tensor:
    mask = torch.zeros(b,1,h,w, device=DEVICE)
    cy, cx = h//2, w//2
    h2, w2 = size//2, size//2
    mask[:,:, cy-h2:cy+h2, cx-w2:cx+w2] = 1.0
    return mask

def compute_metrics(pred, target, mask):
    mse  = (((pred-target)*mask)**2).sum() / (mask.sum()*3 + 1e-8)
    psnr = (-10*torch.log10(mse+1e-10)).item()
    return {"mse": round(mse.item(), 6), "psnr": round(psnr, 2)}

# ══════════════════════════════════════════════════════════════
#  FASTAPI APP
# ══════════════════════════════════════════════════════════════

app = FastAPI(
    title="Image Inpainting API",
    description="GenAI Inpainting — VAE · Diffusion · Flow Matching",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

# ── Pydantic models ───────────────────────────────────────────
class InpaintRequest(BaseModel):
    image_b64: str              # base64 PNG image
    mask_b64:  str | None = None  # base64 grayscale mask (None → central mask)
    model:     Literal["vae","diffusion","flow"] = "vae"
    steps:     int = 50         # diffusion / flow steps
    mask_type: Literal["central","custom"] = "central"

class InpaintResponse(BaseModel):
    input_b64:  str
    masked_b64: str
    output_b64: str
    model:      str
    metrics:    dict
    time_ms:    float

# ── Routes ────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    index = frontend_dir / "index.html"
    if index.exists():
        return HTMLResponse(index.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>Image Inpainting API — <a href='/docs'>API Docs</a></h2>")

@app.get("/health")
async def health():
    return {"status": "ok", "device": DEVICE, "models_loaded": manager.loaded}

@app.get("/models")
async def get_models():
    return {
        "available": ["vae", "diffusion", "flow"],
        "loaded": manager.loaded,
        "device": DEVICE,
    }

@app.post("/inpaint", response_model=InpaintResponse)
async def inpaint(req: InpaintRequest):
    try:
        # Decode image
        img_bytes = base64.b64decode(req.image_b64)
        pil_img   = Image.open(io.BytesIO(img_bytes))
        img_t     = img_to_tensor(pil_img)

        # Build mask
        if req.mask_b64 and req.mask_type == "custom":
            mask_t = mask_from_b64(req.mask_b64)
        else:
            mask_t = central_mask()

        masked_t = img_t * (1 - mask_t)

        # Run model
        t0 = time.time()
        if req.model == "vae":
            out_t = manager.inpaint_vae(masked_t, mask_t)
        elif req.model == "diffusion":
            out_t = manager.inpaint_diffusion(masked_t, mask_t, steps=req.steps)
        else:
            out_t = manager.inpaint_flow(masked_t, mask_t, steps=req.steps)
        elapsed = (time.time() - t0) * 1000

        metrics = compute_metrics(out_t, img_t, mask_t)

        return InpaintResponse(
            input_b64  = tensor_to_b64(img_t),
            masked_b64 = tensor_to_b64(masked_t),
            output_b64 = tensor_to_b64(out_t),
            model      = req.model,
            metrics    = metrics,
            time_ms    = round(elapsed, 1),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/inpaint/upload")
async def inpaint_upload(
    file:       UploadFile = File(...),
    model:      str = "vae",
    steps:      int = 50,
    mask_type:  str = "central",
):
    """Upload ảnh trực tiếp (multipart form), trả về JSON."""
    contents = await file.read()
    b64      = base64.b64encode(contents).decode()
    req = InpaintRequest(image_b64=b64, model=model, steps=steps, mask_type=mask_type)
    return await inpaint(req)

@app.post("/benchmark")
async def benchmark(file: UploadFile = File(...)):
    """Chạy tất cả 3 models trên cùng 1 ảnh, trả về bảng so sánh."""
    contents = await file.read()
    b64      = base64.b64encode(contents).decode()
    results  = {}
    for model_name in ["vae", "diffusion", "flow"]:
        req = InpaintRequest(image_b64=b64, model=model_name)
        res = await inpaint(req)
        results[model_name] = {
            "metrics":   res.metrics,
            "time_ms":   res.time_ms,
            "output_b64": res.output_b64,
        }
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
