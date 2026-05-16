# ============================================================
#  IMAGE INPAINTING — COLAB TRAINING SCRIPT
#  Chạy file này trên Google Colab (Runtime > T4 GPU)
#  Train 3 models: VAE, Diffusion, Flow Matching trên CIFAR-10
# ============================================================
#
# HƯỚNG DẪN COLAB:
#   1. Vào https://colab.research.google.com
#   2. New notebook → Runtime → Change runtime type → T4 GPU
#   3. Upload file này hoặc copy từng cell vào notebook
#   4. Chạy từng cell theo thứ tự
#   5. Sau khi train xong, download thư mục /content/weights/
# ============================================================

# ── CELL 1: Cài thư viện ────────────────────────────────────
"""
!pip install torch torchvision tqdm matplotlib Pillow fastapi uvicorn
"""

# ── CELL 2: Import & Config ──────────────────────────────────
import os, math, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from torchvision.utils import make_grid, save_image
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Config ───────────────────────────────────────────────────
class CFG:
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    img_size    = 64          # resize CIFAR lên 64×64
    mask_size   = 20          # vùng central bị che (pixels)
    latent_dim  = 128         # VAE latent dim
    batch_size  = 64
    lr          = 2e-4
    # Epochs — để nhanh cho demo, tăng lên nếu muốn quality tốt hơn
    vae_epochs       = 30
    diff_epochs      = 30
    flow_epochs      = 30
    save_every       = 5      # lưu checkpoint mỗi N epoch
    weight_dir       = "/content/weights"
    sample_dir       = "/content/samples"
    num_workers      = 2

os.makedirs(CFG.weight_dir, exist_ok=True)
os.makedirs(CFG.sample_dir, exist_ok=True)
print(f"Device: {CFG.device}")
print(f"CUDA available: {torch.cuda.is_available()}")

# ── CELL 3: Dataset & Masking ────────────────────────────────
transform = T.Compose([
    T.Resize((CFG.img_size, CFG.img_size)),
    T.ToTensor(),          # [0,1]
    T.Normalize([0.5]*3, [0.5]*3)  # [-1,1]
])

def get_loaders():
    train_ds = torchvision.datasets.CIFAR10(
        root="/content/data", train=True,  download=True, transform=transform)
    val_ds   = torchvision.datasets.CIFAR10(
        root="/content/data", train=False, download=True, transform=transform)
    train_dl = DataLoader(train_ds, batch_size=CFG.batch_size,
                          shuffle=True,  num_workers=CFG.num_workers, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=CFG.batch_size,
                          shuffle=False, num_workers=CFG.num_workers, pin_memory=True)
    return train_dl, val_dl

def make_central_mask(B, C, H, W, mask_size=None):
    """Tạo mask 1 = vùng bị che (central square), 0 = vùng giữ nguyên."""
    m = mask_size or CFG.mask_size
    mask = torch.zeros(B, 1, H, W)
    cy, cx = H // 2, W // 2
    h2, w2 = m // 2, m // 2
    mask[:, :, cy-h2:cy+h2, cx-w2:cx+w2] = 1.0
    return mask  # (B,1,H,W)

def apply_mask(imgs, mask):
    """Che vùng mask bằng 0 (mean color)."""
    return imgs * (1 - mask)      # masked region → 0

def denorm(t):
    """[-1,1] → [0,1]"""
    return (t * 0.5 + 0.5).clamp(0, 1)

# ── CELL 4: MODEL — VAE ──────────────────────────────────────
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
            nn.Conv2d(in_ch, base, 3, 1, 1),
            ResBlock(base),
            nn.Conv2d(base, base*2, 4, 2, 1),   # 64→32
            ResBlock(base*2),
            nn.Conv2d(base*2, base*4, 4, 2, 1), # 32→16
            ResBlock(base*4),
            nn.Conv2d(base*4, base*4, 4, 2, 1), # 16→8
            ResBlock(base*4),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.mu_head  = nn.Linear(base*4, latent_dim)
        self.logv_head= nn.Linear(base*4, latent_dim)

    def forward(self, x):
        h = self.net(x)
        return self.mu_head(h), self.logv_head(h)

class VAEDecoder(nn.Module):
    def __init__(self, latent_dim=128, base=64):
        super().__init__()
        self.proj = nn.Linear(latent_dim, base*4 * 8 * 8)
        self.net  = nn.Sequential(
            ResBlock(base*4),
            nn.ConvTranspose2d(base*4, base*2, 4, 2, 1),  # 8→16
            ResBlock(base*2),
            nn.ConvTranspose2d(base*2, base,   4, 2, 1),  # 16→32
            ResBlock(base),
            nn.ConvTranspose2d(base,   base,   4, 2, 1),  # 32→64
            ResBlock(base),
            nn.GroupNorm(8, base), nn.SiLU(),
            nn.Conv2d(base, 3, 3, 1, 1),
            nn.Tanh(),
        )
    def forward(self, z):
        h = self.proj(z).view(-1, 256, 8, 8)
        return self.net(h)

class VAE(nn.Module):
    def __init__(self, latent_dim=CFG.latent_dim):
        super().__init__()
        self.encoder = VAEEncoder(in_ch=4, latent_dim=latent_dim)
        self.decoder = VAEDecoder(latent_dim=latent_dim)

    def reparam(self, mu, logv):
        std = (0.5 * logv).exp()
        return mu + std * torch.randn_like(std)

    def forward(self, masked_img, mask):
        x = torch.cat([masked_img, mask], dim=1)  # (B,4,H,W)
        mu, logv = self.encoder(x)
        z = self.reparam(mu, logv)
        recon = self.decoder(z)
        return recon, mu, logv

    def inpaint(self, masked_img, mask):
        """Inference: chỉ tái tạo vùng bị mask."""
        with torch.no_grad():
            recon, _, _ = self.forward(masked_img, mask)
        # Giữ nguyên vùng không mask, thay thế vùng mask bằng output
        return masked_img * (1-mask) + recon * mask

def vae_loss(recon, target, mu, logv, mask, beta=1.0):
    # Recon loss chỉ tính trên vùng mask
    recon_loss = F.mse_loss(recon * mask, target * mask, reduction='sum') / (mask.sum() + 1e-8)
    kl_loss    = -0.5 * torch.mean(1 + logv - mu.pow(2) - logv.exp())
    return recon_loss + beta * kl_loss, recon_loss, kl_loss

# ── CELL 5: MODEL — Diffusion (DDPM) ─────────────────────────
class SinusoidalPE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freq[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pe  = SinusoidalPE(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim))
    def forward(self, t): return self.mlp(self.pe(t))

class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.skip  = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:,:,None,None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class UNet(nn.Module):
    """Lightweight U-Net for 64×64 diffusion."""
    def __init__(self, in_ch=4, base=64, t_dim=128):
        super().__init__()
        self.t_emb = TimeEmbedding(t_dim)
        # Encoder
        self.enc1 = UNetBlock(in_ch,    base,   t_dim)
        self.down1 = nn.Conv2d(base,   base,   4, 2, 1)
        self.enc2 = UNetBlock(base,    base*2, t_dim)
        self.down2 = nn.Conv2d(base*2, base*2, 4, 2, 1)
        self.enc3 = UNetBlock(base*2,  base*4, t_dim)
        self.down3 = nn.Conv2d(base*4, base*4, 4, 2, 1)
        # Bottleneck
        self.mid1 = UNetBlock(base*4, base*4, t_dim)
        self.mid2 = UNetBlock(base*4, base*4, t_dim)
        # Decoder
        self.up3   = nn.ConvTranspose2d(base*4, base*4, 4, 2, 1)
        self.dec3  = UNetBlock(base*8, base*2, t_dim)
        self.up2   = nn.ConvTranspose2d(base*2, base*2, 4, 2, 1)
        self.dec2  = UNetBlock(base*4, base,   t_dim)
        self.up1   = nn.ConvTranspose2d(base,   base,   4, 2, 1)
        self.dec1  = UNetBlock(base*2, base,   t_dim)
        self.out   = nn.Conv2d(base, 3, 1)

    def forward(self, x, t, mask):
        inp = torch.cat([x, mask], dim=1)
        te  = self.t_emb(t)
        e1 = self.enc1(inp, te)
        e2 = self.enc2(self.down1(e1), te)
        e3 = self.enc3(self.down2(e2), te)
        m  = self.mid2(self.mid1(self.down3(e3), te), te)
        d3 = self.dec3(torch.cat([self.up3(m), e3], 1), te)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1), te)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1), te)
        return self.out(d1)

class DDPM:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.device = device
        betas  = torch.linspace(beta_start, beta_end, T, device=device)
        alphas = 1 - betas
        self.alpha_bar = torch.cumprod(alphas, 0)

    def q_sample(self, x0, t, noise=None):
        """Forward process: add noise to x0 at timestep t."""
        if noise is None: noise = torch.randn_like(x0)
        ab = self.alpha_bar[t][:, None, None, None]
        return ab.sqrt() * x0 + (1-ab).sqrt() * noise, noise

    @torch.no_grad()
    def p_sample(self, model, xt, mask, t_idx):
        """One reverse step."""
        t = torch.full((xt.shape[0],), t_idx, device=self.device, dtype=torch.long)
        ab    = self.alpha_bar[t_idx]
        ab_m1 = self.alpha_bar[t_idx-1] if t_idx > 0 else torch.tensor(1.0)
        beta  = 1 - ab / ab_m1
        pred_noise = model(xt, t, mask)
        x0_pred = (xt - (1-ab).sqrt() * pred_noise) / ab.sqrt()
        x0_pred = x0_pred.clamp(-1, 1)
        mean = (ab_m1.sqrt() * beta / (1-ab)) * x0_pred + \
               ((1-ab_m1).sqrt() * (1-beta/(1-ab))) * xt
        if t_idx == 0: return mean
        return mean + beta.sqrt() * torch.randn_like(xt) * 0.5

    @torch.no_grad()
    def inpaint(self, model, masked_img, mask, steps=50):
        """DDIM-style inpainting với ít steps hơn cho inference."""
        B = masked_img.shape[0]
        xt = torch.randn_like(masked_img).to(self.device)
        skip = self.T // steps
        timesteps = list(range(0, self.T, skip))[::-1]
        for t_idx in tqdm(timesteps, desc="Diffusion steps", leave=False):
            xt = self.p_sample(model, xt, mask, t_idx)
            # Ghép lại: giữ vùng không mask từ input
            xt = masked_img * (1-mask) + xt * mask
        return xt

# ── CELL 6: MODEL — Flow Matching ────────────────────────────
class FlowNet(nn.Module):
    """
    Conditional Flow Matching: học vector field v(x,t) để map noise → image.
    Architecture tương tự U-Net nhưng t là continuous [0,1].
    """
    def __init__(self, in_ch=4, base=64, t_dim=128):
        super().__init__()
        self.t_emb = TimeEmbedding(t_dim)
        self.enc1  = UNetBlock(in_ch,   base,   t_dim)
        self.down1 = nn.Conv2d(base,    base,   4, 2, 1)
        self.enc2  = UNetBlock(base,    base*2, t_dim)
        self.down2 = nn.Conv2d(base*2,  base*2, 4, 2, 1)
        self.enc3  = UNetBlock(base*2,  base*4, t_dim)
        self.down3 = nn.Conv2d(base*4,  base*4, 4, 2, 1)
        self.mid   = UNetBlock(base*4,  base*4, t_dim)
        self.up3   = nn.ConvTranspose2d(base*4, base*4, 4, 2, 1)
        self.dec3  = UNetBlock(base*8,  base*2, t_dim)
        self.up2   = nn.ConvTranspose2d(base*2, base*2, 4, 2, 1)
        self.dec2  = UNetBlock(base*4,  base,   t_dim)
        self.up1   = nn.ConvTranspose2d(base,   base,   4, 2, 1)
        self.dec1  = UNetBlock(base*2,  base,   t_dim)
        self.out   = nn.Conv2d(base, 3, 1)

    def forward(self, x, t, mask):
        # t: (B,) float [0,1] → integer index cho TimeEmbedding
        t_int = (t * 999).long().clamp(0, 999)
        inp   = torch.cat([x, mask], dim=1)
        te    = self.t_emb(t_int)
        e1 = self.enc1(inp, te)
        e2 = self.enc2(self.down1(e1), te)
        e3 = self.enc3(self.down2(e2), te)
        m  = self.mid(self.down3(e3), te)
        d3 = self.dec3(torch.cat([self.up3(m),  e3], 1), te)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1), te)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1), te)
        return self.out(d1)

    @torch.no_grad()
    def inpaint(self, masked_img, mask, steps=20):
        """Euler integration của ODE từ t=0 (noise) → t=1 (image)."""
        x = torch.randn_like(masked_img)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((x.shape[0],), i*dt, device=x.device)
            v = self(x, t, mask)
            x = x + dt * v
            x = masked_img * (1-mask) + x * mask
        return x.clamp(-1, 1)

# ── CELL 7: Metrics ──────────────────────────────────────────
def compute_mse(pred, target, mask):
    diff = ((pred - target) * mask) ** 2
    return diff.sum() / (mask.sum() * 3 + 1e-8)

def compute_psnr(mse):
    if mse < 1e-10: return torch.tensor(100.0)
    return 10 * torch.log10(torch.tensor(4.0) / mse)  # range=[-1,1] → max=4

def compute_perceptual(pred, target, mask):
    """Simplified perceptual: L1 trong không gian gradient (Sobel-like)."""
    def sobel(x):
        kx = torch.tensor([[[-1,0,1],[-2,0,2],[-1,0,1]]],
                           dtype=x.dtype, device=x.device).unsqueeze(0).repeat(3,1,1,1)
        ky = torch.tensor([[[-1,-2,-1],[0,0,0],[1,2,1]]],
                           dtype=x.dtype, device=x.device).unsqueeze(0).repeat(3,1,1,1)
        gx = F.conv2d(x, kx, padding=1, groups=3)
        gy = F.conv2d(x, ky, padding=1, groups=3)
        return (gx**2 + gy**2).sqrt()
    return F.l1_loss(sobel(pred)*mask, sobel(target)*mask)

# ── CELL 8: Training — VAE ───────────────────────────────────
def train_vae(train_dl, val_dl):
    print("\n" + "="*60)
    print("  TRAINING VAE")
    print("="*60)
    model = VAE(CFG.latent_dim).to(CFG.device)
    opt   = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG.vae_epochs)
    history = []

    for epoch in range(1, CFG.vae_epochs+1):
        model.train()
        t_loss = 0
        for imgs, _ in tqdm(train_dl, desc=f"VAE Epoch {epoch}/{CFG.vae_epochs}", leave=False):
            imgs = imgs.to(CFG.device)
            B, C, H, W = imgs.shape
            mask   = make_central_mask(B, C, H, W).to(CFG.device)
            masked = apply_mask(imgs, mask)
            recon, mu, logv = model(masked, mask)
            loss, rl, kl = vae_loss(recon, imgs, mu, logv, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            t_loss += loss.item()
        sched.step()

        # Validation
        model.eval()
        v_mse = v_psnr = v_perc = 0
        with torch.no_grad():
            for imgs, _ in val_dl:
                imgs = imgs.to(CFG.device)
                B, C, H, W = imgs.shape
                mask   = make_central_mask(B, C, H, W).to(CFG.device)
                masked = apply_mask(imgs, mask)
                output = model.inpaint(masked, mask)
                mse    = compute_mse(output, imgs, mask)
                v_mse  += mse.item()
                v_psnr += compute_psnr(mse).item()
                v_perc += compute_perceptual(output, imgs, mask).item()

        n = len(val_dl)
        rec = {"epoch": epoch, "train_loss": t_loss/len(train_dl),
               "mse": v_mse/n, "psnr": v_psnr/n, "perceptual": v_perc/n}
        history.append(rec)
        print(f"[VAE] Epoch {epoch:3d} | Loss={rec['train_loss']:.4f} | "
              f"MSE={rec['mse']:.5f} | PSNR={rec['psnr']:.2f}dB | Perc={rec['perceptual']:.4f}")

        if epoch % CFG.save_every == 0 or epoch == CFG.vae_epochs:
            torch.save(model.state_dict(), f"{CFG.weight_dir}/vae_epoch{epoch}.pth")
            # Save sample
            sample_imgs = imgs[:4].to(CFG.device)
            sample_mask = make_central_mask(4, C, H, W).to(CFG.device)
            sample_masked = apply_mask(sample_imgs, sample_mask)
            sample_out = model.inpaint(sample_masked, sample_mask)
            grid = make_grid(torch.cat([
                denorm(sample_imgs), denorm(sample_masked), denorm(sample_out)
            ], 0), nrow=4)
            save_image(grid, f"{CFG.sample_dir}/vae_epoch{epoch}.png")

    # Save final + history
    torch.save(model.state_dict(), f"{CFG.weight_dir}/vae_final.pth")
    with open(f"{CFG.weight_dir}/vae_history.json","w") as f:
        json.dump(history, f, indent=2)
    print("✓ VAE training complete → vae_final.pth")
    return model, history

# ── CELL 9: Training — Diffusion ─────────────────────────────
def train_diffusion(train_dl, val_dl):
    print("\n" + "="*60)
    print("  TRAINING DIFFUSION (DDPM)")
    print("="*60)
    unet   = UNet(in_ch=4, base=64).to(CFG.device)
    ddpm   = DDPM(T=1000, device=CFG.device)
    opt    = torch.optim.AdamW(unet.parameters(), lr=CFG.lr, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG.diff_epochs)
    history = []

    for epoch in range(1, CFG.diff_epochs+1):
        unet.train()
        t_loss = 0
        for imgs, _ in tqdm(train_dl, desc=f"Diff Epoch {epoch}/{CFG.diff_epochs}", leave=False):
            imgs = imgs.to(CFG.device)
            B, C, H, W = imgs.shape
            mask   = make_central_mask(B, C, H, W).to(CFG.device)
            masked = apply_mask(imgs, mask)
            t      = torch.randint(0, 1000, (B,), device=CFG.device)
            noisy, noise = ddpm.q_sample(imgs, t)
            # Chỉ add noise vào vùng mask, giữ nguyên vùng còn lại
            noisy_masked = masked * (1-mask) + noisy * mask
            pred_noise   = unet(noisy_masked, t, mask)
            loss = F.mse_loss(pred_noise * mask, noise * mask)
            opt.zero_grad(); loss.backward(); opt.step()
            t_loss += loss.item()
        sched.step()

        # Validation (dùng 50-step sampling để nhanh)
        unet.eval()
        v_mse = v_psnr = v_perc = 0
        with torch.no_grad():
            for imgs, _ in list(val_dl)[:5]:  # chỉ 5 batch cho nhanh
                imgs = imgs.to(CFG.device)
                B, C, H, W = imgs.shape
                mask   = make_central_mask(B, C, H, W).to(CFG.device)
                masked = apply_mask(imgs, mask)
                output = ddpm.inpaint(unet, masked, mask, steps=20)
                mse    = compute_mse(output, imgs, mask)
                v_mse  += mse.item()
                v_psnr += compute_psnr(mse).item()
                v_perc += compute_perceptual(output, imgs, mask).item()

        n = max(1, min(5, len(val_dl)))
        rec = {"epoch": epoch, "train_loss": t_loss/len(train_dl),
               "mse": v_mse/n, "psnr": v_psnr/n, "perceptual": v_perc/n}
        history.append(rec)
        print(f"[Diff] Epoch {epoch:3d} | Loss={rec['train_loss']:.5f} | "
              f"MSE={rec['mse']:.5f} | PSNR={rec['psnr']:.2f}dB | Perc={rec['perceptual']:.4f}")

        if epoch % CFG.save_every == 0 or epoch == CFG.diff_epochs:
            torch.save(unet.state_dict(), f"{CFG.weight_dir}/diffusion_epoch{epoch}.pth")

    torch.save(unet.state_dict(), f"{CFG.weight_dir}/diffusion_final.pth")
    with open(f"{CFG.weight_dir}/diffusion_history.json","w") as f:
        json.dump(history, f, indent=2)
    print("✓ Diffusion training complete → diffusion_final.pth")
    return unet, ddpm, history

# ── CELL 10: Training — Flow Matching ────────────────────────
def train_flow(train_dl, val_dl):
    print("\n" + "="*60)
    print("  TRAINING FLOW MATCHING")
    print("="*60)
    model  = FlowNet(in_ch=4, base=64).to(CFG.device)
    opt    = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG.flow_epochs)
    history = []

    for epoch in range(1, CFG.flow_epochs+1):
        model.train()
        t_loss = 0
        for imgs, _ in tqdm(train_dl, desc=f"Flow Epoch {epoch}/{CFG.flow_epochs}", leave=False):
            imgs = imgs.to(CFG.device)
            B, C, H, W = imgs.shape
            mask   = make_central_mask(B, C, H, W).to(CFG.device)
            masked = apply_mask(imgs, mask)
            # Sample t ∈ [0,1], x_t = (1-t)*noise + t*img (linear interpolation)
            t    = torch.rand(B, device=CFG.device)
            x0   = torch.randn_like(imgs)
            xt   = (1-t[:,None,None,None]) * x0 + t[:,None,None,None] * imgs
            # Target vector field: v = img - noise
            v_target = imgs - x0
            # Chỉ tính loss trên vùng mask
            xt_masked = masked * (1-mask) + xt * mask
            v_pred    = model(xt_masked, t, mask)
            loss = F.mse_loss(v_pred * mask, v_target * mask)
            opt.zero_grad(); loss.backward(); opt.step()
            t_loss += loss.item()
        sched.step()

        model.eval()
        v_mse = v_psnr = v_perc = 0
        with torch.no_grad():
            for imgs, _ in list(val_dl)[:5]:
                imgs = imgs.to(CFG.device)
                B, C, H, W = imgs.shape
                mask   = make_central_mask(B, C, H, W).to(CFG.device)
                masked = apply_mask(imgs, mask)
                output = model.inpaint(masked, mask, steps=20)
                mse    = compute_mse(output, imgs, mask)
                v_mse  += mse.item()
                v_psnr += compute_psnr(mse).item()
                v_perc += compute_perceptual(output, imgs, mask).item()

        n = max(1, min(5, len(val_dl)))
        rec = {"epoch": epoch, "train_loss": t_loss/len(train_dl),
               "mse": v_mse/n, "psnr": v_psnr/n, "perceptual": v_perc/n}
        history.append(rec)
        print(f"[Flow] Epoch {epoch:3d} | Loss={rec['train_loss']:.5f} | "
              f"MSE={rec['mse']:.5f} | PSNR={rec['psnr']:.2f}dB | Perc={rec['perceptual']:.4f}")

        if epoch % CFG.save_every == 0 or epoch == CFG.flow_epochs:
            torch.save(model.state_dict(), f"{CFG.weight_dir}/flow_epoch{epoch}.pth")

    torch.save(model.state_dict(), f"{CFG.weight_dir}/flow_final.pth")
    with open(f"{CFG.weight_dir}/flow_history.json","w") as f:
        json.dump(history, f, indent=2)
    print("✓ Flow Matching training complete → flow_final.pth")
    return model, history

# ── CELL 11: Plot training curves ────────────────────────────
def plot_all_history(vae_h, diff_h, flow_h):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric, title in zip(axes, ['mse','psnr','perceptual'],
                                         ['MSE ↓','PSNR ↑ (dB)','Perceptual ↓']):
        for h, label, color in [
            (vae_h, 'VAE', '#4f8ef7'),
            (diff_h,'Diffusion','#8b5cf6'),
            (flow_h,'Flow Matching','#34d399')
        ]:
            vals = [r[metric] for r in h]
            ax.plot(vals, label=label, color=color, linewidth=2)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{CFG.sample_dir}/training_curves.png", dpi=150)
    plt.show()
    print(f"✓ Training curves saved: {CFG.sample_dir}/training_curves.png")

# ── CELL 12: Final benchmark ─────────────────────────────────
def final_benchmark(vae_model, unet, ddpm, flow_model, val_dl):
    print("\n" + "="*60)
    print("  FINAL BENCHMARK")
    print("="*60)
    results = {}
    imgs_batch, _ = next(iter(val_dl))
    imgs = imgs_batch[:8].to(CFG.device)
    B, C, H, W = imgs.shape
    mask   = make_central_mask(B, C, H, W).to(CFG.device)
    masked = apply_mask(imgs, mask)

    for name, fn in [
        ("VAE",          lambda: vae_model.inpaint(masked, mask)),
        ("Diffusion",    lambda: ddpm.inpaint(unet, masked, mask, steps=50)),
        ("FlowMatching", lambda: flow_model.inpaint(masked, mask, steps=20)),
    ]:
        t0 = time.time()
        with torch.no_grad(): out = fn()
        elapsed = (time.time()-t0)*1000
        mse  = compute_mse(out, imgs, mask).item()
        psnr = compute_psnr(torch.tensor(mse)).item()
        perc = compute_perceptual(out, imgs, mask).item()
        results[name] = {"mse": mse, "psnr": psnr, "perceptual": perc, "time_ms": elapsed}
        print(f"  {name:<15} MSE={mse:.5f} | PSNR={psnr:.2f}dB | "
              f"Perceptual={perc:.4f} | Time={elapsed:.0f}ms")
        # Save visual comparison
        grid = make_grid(torch.cat([
            denorm(imgs), denorm(masked), denorm(out)
        ], 0), nrow=8)
        save_image(grid, f"{CFG.sample_dir}/benchmark_{name.lower()}.png")

    with open(f"{CFG.weight_dir}/benchmark_results.json","w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Benchmark saved → {CFG.weight_dir}/benchmark_results.json")
    return results

# ── CELL 13: RUN ALL ─────────────────────────────────────────
if __name__ == "__main__":
    print("Loading CIFAR-10...")
    train_dl, val_dl = get_loaders()
    print(f"Train: {len(train_dl.dataset)} | Val: {len(val_dl.dataset)}")

    vae_model,          vae_hist  = train_vae(train_dl, val_dl)
    unet, ddpm,         diff_hist = train_diffusion(train_dl, val_dl)
    flow_model,         flow_hist = train_flow(train_dl, val_dl)

    plot_all_history(vae_hist, diff_hist, flow_hist)
    results = final_benchmark(vae_model, unet, ddpm, flow_model, val_dl)

    print("\n" + "="*60)
    print("  TRAINING COMPLETE!")
    print(f"  Weights saved to: {CFG.weight_dir}/")
    print("  Files to download:")
    print("    - vae_final.pth")
    print("    - diffusion_final.pth")
    print("    - flow_final.pth")
    print("    - benchmark_results.json")
    print("="*60)

# ── CELL 14: Download weights (chạy trong Colab) ─────────────
"""
# Zip và download toàn bộ weights
import shutil
shutil.make_archive('/content/inpainting_weights', 'zip', '/content/weights')

from google.colab import files
files.download('/content/inpainting_weights.zip')
files.download('/content/samples/training_curves.png')
files.download('/content/samples/benchmark_vae.png')
files.download('/content/samples/benchmark_diffusion.png')
files.download('/content/samples/benchmark_flowmatching.png')
"""
