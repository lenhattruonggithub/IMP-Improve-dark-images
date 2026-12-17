# =============================================================================
#  BRLIENet — main.py
#  PyTorch 2.x  |  CUDA 12.8  |  RTX 5060
#
#  Train: python main.py --phase train
#  Test : python main.py --phase test --test_dir ./data/test/low
# =============================================================================

import os
import argparse
import random
import time
from glob import glob
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import torchvision.utils as vutils

from model import BRLIENet

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description='BRLIENet Training/Testing')

parser.add_argument('--phase',      default='train',
                    choices=['train', 'test'], help='train or test')
parser.add_argument('--gpu_idx',    default='0',   help='GPU index')
parser.add_argument('--epoch',      type=int,   default=500)
parser.add_argument('--batch_size', type=int,   default=16)
parser.add_argument('--patch_size', type=int,   default=48)
parser.add_argument('--start_lr',   type=float, default=1e-3)
parser.add_argument('--num_workers',type=int,   default=4,
                    help='DataLoader workers')
parser.add_argument('--eval_every_epoch', type=int, default=10)
parser.add_argument('--channel',     type=int, default=64,
                    help='DecomNet feature channels')
parser.add_argument('--mid_channels', type=int, default=24,
                    help='BinRelightNet mid channels (BRVE style, default 24)')
parser.add_argument('--decom_layers', type=int, default=3)

parser.add_argument('--ckpt_dir',   default='./checkpoint')
parser.add_argument('--sample_dir', default='./sample')
parser.add_argument('--save_dir',   default='./test_results')
parser.add_argument('--test_dir',   default='./data/test/low')
parser.add_argument('--decom',      type=int, default=0,
                    help='1 = also save R/I decomposition maps during test')
parser.add_argument('--train_phase', default='both',
                    choices=['both', 'decom', 'relight'],
                    help='both=train cả 2, decom=chỉ Decom, relight=chỉ Relight')

# loss weights (giữ nguyên tỉ lệ gốc của RetinexNet)
parser.add_argument('--w_recon',    type=float, default=1.0)
parser.add_argument('--w_mutual',   type=float, default=0.001)
parser.add_argument('--w_smooth',   type=float, default=0.1)
parser.add_argument('--w_equal_r',  type=float, default=0.01)
parser.add_argument('--w_relight',  type=float, default=1.0)
parser.add_argument('--w_smooth_d', type=float, default=3.0)

args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_idx
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[*] Using device: {DEVICE}')


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_image(path):
    """Load PNG/JPG → float32 tensor [C,H,W] in [0,1]."""
    img = Image.open(path).convert('RGB')
    return TF.to_tensor(img)   # [3,H,W], float32 [0,1]


class LOLDataset(Dataset):
    """
    Paired low/normal-light dataset.
    Applies random crop + 8-mode augmentation (flip + rotate).
    """
    AUG_MODES = 8

    def __init__(self, low_paths, high_paths, patch_size):
        assert len(low_paths) == len(high_paths)
        self.low_paths  = low_paths
        self.high_paths = high_paths
        self.patch_size = patch_size

    def __len__(self):
        return len(self.low_paths)

    def __getitem__(self, idx):
        low  = load_image(self.low_paths[idx])
        high = load_image(self.high_paths[idx])

        # random crop
        ps = self.patch_size
        _, H, W = low.shape
        x = random.randint(0, H - ps)
        y = random.randint(0, W - ps)
        low  = low[:,  x:x+ps, y:y+ps]
        high = high[:, x:x+ps, y:y+ps]

        # 8-mode augmentation
        mode = random.randint(0, self.AUG_MODES - 1)
        low  = self._augment(low,  mode)
        high = self._augment(high, mode)
        return low, high

    @staticmethod
    def _augment(t, mode):
        if mode == 0:  return t
        if mode == 1:  return t.flip(-1)
        if mode == 2:  return t.flip(-2)
        if mode == 3:  return t.flip(-1).flip(-2)
        if mode == 4:  return t.transpose(-1, -2)
        if mode == 5:  return t.transpose(-1, -2).flip(-1)
        if mode == 6:  return t.transpose(-1, -2).flip(-2)
        if mode == 7:  return t.transpose(-1, -2).flip(-1).flip(-2)


class TestDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return load_image(self.paths[idx]), self.paths[idx]


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

class GradientLoss(nn.Module):
    """Structure-aware illumination smoothness loss (giống gốc RetinexNet)."""
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[0., 0.], [-1., 1.]]).view(1, 1, 2, 2)
        ky = kx.transpose(-1, -2)
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)

    def _grad(self, t, k):
        return torch.abs(F.conv2d(t, k, padding='same'))

    def forward(self, I, R):
        """
        I : illumination [B,1,H,W]
        R : reflectance  [B,3,H,W]
        """
        import torch.nn.functional as F
        R_gray = 0.2126 * R[:, 0:1] + \
                 0.7152 * R[:, 1:2] + \
                 0.0722 * R[:, 2:3]   # [B,1,H,W]

        grad_Ix = self._grad(I, self.kx)
        grad_Iy = self._grad(I, self.ky)

        avg_Rx  = F.avg_pool2d(
            self._grad(R_gray, self.kx), 3, stride=1, padding=1)
        avg_Ry  = F.avg_pool2d(
            self._grad(R_gray, self.ky), 3, stride=1, padding=1)

        smooth = (grad_Ix * torch.exp(-10 * avg_Rx) +
                  grad_Iy * torch.exp(-10 * avg_Ry))
        return smooth.mean()


class DecomLoss(nn.Module):
    def __init__(self, w_recon=1.0, w_mutual=0.001,
                 w_smooth=0.1, w_equal_r=0.01):
        super().__init__()
        self.w_recon   = w_recon
        self.w_mutual  = w_mutual
        self.w_smooth  = w_smooth
        self.w_equal_r = w_equal_r
        self.smooth    = GradientLoss()

    def forward(self, R_low, I_low, R_high, I_high,
                input_low, input_high):
        I_low_3  = I_low.expand_as(R_low)
        I_high_3 = I_high.expand_as(R_high)

        recon_low    = (R_low  * I_low_3  - input_low ).abs().mean()
        recon_high   = (R_high * I_high_3 - input_high).abs().mean()
        mutual_low   = (R_high * I_low_3  - input_low ).abs().mean()
        mutual_high  = (R_low  * I_high_3 - input_high).abs().mean()
        equal_r      = (R_low  - R_high).abs().mean()
        smooth_low   = self.smooth(I_low,  R_low)
        smooth_high  = self.smooth(I_high, R_high)

        loss = (self.w_recon   * (recon_low + recon_high)
              + self.w_mutual  * (mutual_low + mutual_high)
              + self.w_smooth  * (smooth_low + smooth_high)
              + self.w_equal_r * equal_r)
        return loss


class SSIMLoss(nn.Module):
    """SSIM loss — tối ưu trực tiếp structural similarity."""
    def __init__(self, window_size=11, C1=0.01**2, C2=0.03**2):
        super().__init__()
        self.ws = window_size
        self.C1 = C1
        self.C2 = C2
        # Gaussian kernel cố định
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        kernel = g.outer(g)                          # [ws, ws]
        self.register_buffer('kernel', kernel.unsqueeze(0).unsqueeze(0))

    def _ssim(self, x, y):
        C = x.shape[1]
        k = self.kernel.expand(C, 1, self.ws, self.ws)
        pad = self.ws // 2
        mu1    = F.conv2d(x, k, padding=pad, groups=C)
        mu2    = F.conv2d(y, k, padding=pad, groups=C)
        mu1_sq = mu1 * mu1;  mu2_sq = mu2 * mu2;  mu12 = mu1 * mu2
        s1  = F.conv2d(x*x, k, padding=pad, groups=C) - mu1_sq
        s2  = F.conv2d(y*y, k, padding=pad, groups=C) - mu2_sq
        s12 = F.conv2d(x*y, k, padding=pad, groups=C) - mu12
        num = (2*mu12 + self.C1) * (2*s12 + self.C2)
        den = (mu1_sq + mu2_sq + self.C1) * (s1 + s2 + self.C2)
        return num / den

    def forward(self, pred, target):
        return 1.0 - self._ssim(pred, target).mean()


class RelightLoss(nn.Module):
    def __init__(self, w_relight=1.0, w_smooth_d=3.0, w_ssim=0.5):
        super().__init__()
        self.w_relight  = w_relight
        self.w_smooth_d = w_smooth_d
        self.w_ssim     = w_ssim
        self.smooth     = GradientLoss()
        self.ssim_loss  = SSIMLoss()

    def forward(self, R_low, I_delta, input_high):
        I_delta_3   = I_delta.expand_as(R_low)
        S           = R_low * I_delta_3
        relight     = (S - input_high).abs().mean()
        smooth_d    = self.smooth(I_delta, R_low)
        # SSIM loss trên ảnh cuối (S vs high) — không phải I_delta
        ssim        = self.ssim_loss(S, input_high)
        return (self.w_relight  * relight
              + self.w_smooth_d * smooth_d
              + self.w_ssim     * ssim)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_ckpt(model, optimizer, epoch, path, tag):
    os.makedirs(path, exist_ok=True)
    fpath = os.path.join(path, f'BRLIENet-{tag}-epoch{epoch:04d}.pth')
    torch.save({
        'epoch':     epoch,
        'model':     model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, fpath)
    print(f'[*] Saved checkpoint → {fpath}')



def _has_ckpt(path, tag):
    """Kiểm tra có tồn tại checkpoint với tag không."""
    from glob import glob
    return len(glob(os.path.join(path, f'BRLIENet-{tag}-epoch*.pth'))) > 0


def load_ckpt(model, optimizer, path, tag):
    """Load latest checkpoint matching tag. Returns start_epoch."""
    ckpts = sorted(glob(os.path.join(path, f'BRLIENet-{tag}-epoch*.pth')))
    if not ckpts:
        print(f'[*] No checkpoint found for tag "{tag}" in {path}')
        return 0
    ckpt = torch.load(ckpts[-1], map_location=DEVICE)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
    epoch = ckpt['epoch']
    print(f'[*] Loaded checkpoint: {ckpts[-1]}  (epoch {epoch})')
    return epoch


# ---------------------------------------------------------------------------
# Eval — tính PSNR/SSIM + save sample images during training
# ---------------------------------------------------------------------------

def psnr(pred, target, max_val=1.0):
    """PSNR giữa 2 tensor [B,C,H,W] ∈ [0,1]."""
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return torch.tensor(100.0)
    return 10 * torch.log10(max_val ** 2 / mse)


def ssim_map(pred, target, window_size=11, C1=0.01**2, C2=0.03**2):
    """
    SSIM đơn giản, per-image.
    pred, target: [1, C, H, W] ∈ [0,1]
    """
    # gaussian kernel
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = g.outer(g).unsqueeze(0).unsqueeze(0)  # [1,1,ws,ws]
    kernel = kernel.to(pred.device)

    C = pred.shape[1]
    kernel_c = kernel.expand(C, 1, window_size, window_size)
    pad = window_size // 2

    mu1 = F.conv2d(pred,   kernel_c, padding=pad, groups=C)
    mu2 = F.conv2d(target, kernel_c, padding=pad, groups=C)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred   * pred,   kernel_c, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel_c, padding=pad, groups=C) - mu2_sq
    sigma12   = F.conv2d(pred   * target, kernel_c, padding=pad, groups=C) - mu1_mu2

    ssim = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
           ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim.mean().item()


@torch.no_grad()
def evaluate(model, eval_pairs, sample_dir, epoch, phase):
    """
    eval_pairs: list of (low_path, high_path)
    Tính PSNR + SSIM trên toàn bộ eval set, save ảnh grid 8 mẫu đầu.
    """
    model.eval()
    os.makedirs(sample_dir, exist_ok=True)

    psnr_list, ssim_list = [], []

    for idx, (low_path, high_path) in enumerate(eval_pairs):
        low  = load_image(low_path).unsqueeze(0).to(DEVICE)
        high = load_image(high_path).unsqueeze(0).to(DEVICE)

        R, I, I_delta, S = model(low)

        # tính metric trên ảnh cuối (phase Relight) hoặc reconstruction (Decom)
        if phase == 'Relight':
            pred = S
        else:
            # Decom phase: so sánh R*I với low (reconstruction)
            pred = R * I.expand_as(R)

        psnr_val = psnr(pred, high if phase == 'Relight' else low).item()
        ssim_val = ssim_map(pred, high if phase == 'Relight' else low)
        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)

        # save grid cho 8 mẫu đầu
        if idx < 8:
            if phase == 'Decom':
                imgs = torch.cat([low, R, I.expand_as(R)], dim=0)
            else:
                imgs = torch.cat([low, S, high], dim=0)
            grid = vutils.make_grid(imgs, nrow=3, normalize=False)
            vutils.save_image(
                grid,
                os.path.join(sample_dir,
                             f'eval_{phase}_epoch{epoch:04d}_{idx+1}.png'))

    avg_psnr = sum(psnr_list) / len(psnr_list)
    avg_ssim = sum(ssim_list) / len(ssim_list)
    print(f'  [Eval] Phase={phase} Epoch={epoch:4d} | '
          f'PSNR={avg_psnr:.2f} dB | SSIM={avg_ssim:.4f}')

    model.train()
    return avg_psnr, avg_ssim


# ---------------------------------------------------------------------------
# Train phase: "Decom"
# Chỉ update DecomNet, freeze BinRelightNet
# ---------------------------------------------------------------------------

def train_decom(model, train_loader, eval_pairs):
    print('\n[*] ===== Phase 1: Training DecomNet =====')
    os.makedirs(os.path.join(args.ckpt_dir, 'Decom'), exist_ok=True)

    for p in model.relight_net.parameters():
        p.requires_grad = False
    for p in model.decom_net.parameters():
        p.requires_grad = True

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.start_lr, betas=(0.9, 0.999))

    def lr_lambda(epoch):
        return 1.0 if epoch < 20 else 0.1
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = DecomLoss(
        w_recon=args.w_recon, w_mutual=args.w_mutual,
        w_smooth=args.w_smooth, w_equal_r=args.w_equal_r).to(DEVICE)

    start_epoch = load_ckpt(
        model, optimizer,
        os.path.join(args.ckpt_dir, 'Decom'), 'Decom-best')
    best_psnr = 0.0

    for ep in range(start_epoch, args.epoch):
        t0    = time.time()
        total = 0.0

        for i, (low, high) in enumerate(train_loader):
            low, high = low.to(DEVICE), high.to(DEVICE)

            R_low,  I_low,  _, _ = model(low)
            R_high, I_high, _, _ = model(high)

            loss = criterion(R_low, I_low, R_high, I_high, low, high)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total += loss.item()
            if (i + 1) % 50 == 0:
                print(f'  Decom Epoch [{ep+1:3d}/{args.epoch}] '
                      f'Step [{i+1:4d}/{len(train_loader)}] '
                      f'Loss: {loss.item():.6f} '
                      f'Time: {time.time()-t0:.1f}s')

        scheduler.step()
        avg = total / len(train_loader)
        print(f'Decom Epoch [{ep+1:3d}] avg_loss={avg:.6f} '
              f'lr={scheduler.get_last_lr()[0]:.2e}')

        if (ep + 1) % args.eval_every_epoch == 0:
            cur_psnr, _ = evaluate(model, eval_pairs,
                                   args.sample_dir, ep + 1, 'Decom')
            # lưu checkpoint thường + best riêng
            save_ckpt(model, optimizer, ep + 1,
                      os.path.join(args.ckpt_dir, 'Decom'), 'Decom-best')
            if cur_psnr > best_psnr:
                best_psnr = cur_psnr
                save_ckpt(model, optimizer, ep + 1,
                          os.path.join(args.ckpt_dir, 'Decom'), 'Decom-best')
                print(f'  [*] New best Decom PSNR: {best_psnr:.2f} dB')

    print('[*] DecomNet training finished.')


# ---------------------------------------------------------------------------
# Train phase: "Relight"
# Freeze DecomNet, update BinRelightNet only
# ---------------------------------------------------------------------------

def train_relight(model, train_loader, eval_pairs):
    print('\n[*] ===== Phase 2: End-to-end fine-tuning =====')
    os.makedirs(os.path.join(args.ckpt_dir, 'Relight'), exist_ok=True)

    # Load best DecomNet
    load_ckpt(model, None,
              os.path.join(args.ckpt_dir, 'Decom'), 'Decom-best')

    # Unfreeze TẤT CẢ — train end-to-end
    # DecomNet dùng lr nhỏ hơn 10x để không quên
    for p in model.parameters():
        p.requires_grad = True

    optimizer = optim.Adam([
        {'params': model.decom_net.parameters(),   'lr': args.start_lr * 0.1},
        {'params': model.relight_net.parameters(), 'lr': args.start_lr},
    ], betas=(0.9, 0.999))

    def lr_lambda(epoch):
        if epoch < 40:   return 1.0
        elif epoch < 70: return 0.2
        else:            return 0.05
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Loss: kết hợp Decom loss (nhẹ) + Relight loss (chính)
    decom_criterion   = DecomLoss(
        w_recon=0.1, w_mutual=0.0001,
        w_smooth=0.01, w_equal_r=0.001).to(DEVICE)
    relight_criterion = RelightLoss(
        w_relight=1.0, w_smooth_d=0.05, w_ssim=0.5).to(DEVICE)

    start_epoch = load_ckpt(
        model, optimizer,
        os.path.join(args.ckpt_dir, 'Relight'), 'Relight')
    best_psnr = 0.0

    for ep in range(start_epoch, args.epoch):
        t0    = time.time()
        total = 0.0

        for i, (low, high) in enumerate(train_loader):
            low, high = low.to(DEVICE), high.to(DEVICE)

            # Forward toàn bộ pipeline
            R_low,  I_low,  I_delta, S = model(low)
            R_high, I_high, _,       _ = model(high)

            # Decom loss — giữ decomposition không collapse
            loss_decom = decom_criterion(
                R_low, I_low, R_high, I_high, low, high)

            # Relight loss — mục tiêu chính
            loss_relight = relight_criterion(R_low, I_delta, high)

            loss = loss_relight + loss_decom

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total += loss_relight.item()
            if (i + 1) % 50 == 0:
                print(f'  E2E Epoch [{ep+1:3d}/{args.epoch}] '
                      f'[{i+1:4d}/{len(train_loader)}] '
                      f'relight={loss_relight.item():.4f} '
                      f'decom={loss_decom.item():.4f} '
                      f't={time.time()-t0:.1f}s')

        scheduler.step()
        avg = total / len(train_loader)
        print(f'E2E Epoch [{ep+1:3d}] avg_relight={avg:.6f} '
              f'lr_relight={optimizer.param_groups[1]["lr"]:.2e}')

        if (ep + 1) % args.eval_every_epoch == 0:
            cur_psnr, _ = evaluate(model, eval_pairs,
                                   args.sample_dir, ep + 1, 'Relight')
            save_ckpt(model, optimizer, ep + 1,
                      os.path.join(args.ckpt_dir, 'Relight'), 'Relight')
            if cur_psnr > best_psnr:
                best_psnr = cur_psnr
                save_ckpt(model, optimizer, ep + 1,
                          os.path.join(args.ckpt_dir, 'Relight'), 'Relight-best')
                print(f'  [*] New best PSNR: {best_psnr:.2f} dB')

    print('[*] End-to-end training finished.')


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

@torch.no_grad()
def test(model):
    if not args.test_dir:
        print('[!] Please provide --test_dir')
        exit(1)

    os.makedirs(args.save_dir, exist_ok=True)

    # load cả 2 phase weights
    load_ckpt(model, None,
              os.path.join(args.ckpt_dir, 'Decom'),   'Decom')
    load_ckpt(model, None,
              os.path.join(args.ckpt_dir, 'Relight'), 'Relight')
    model.eval()

    test_paths = sorted(
        glob(os.path.join(args.test_dir, '*.*')))
    print(f'[*] Testing on {len(test_paths)} images...')

    for path in test_paths:
        name   = os.path.splitext(os.path.basename(path))[0]
        ext    = os.path.splitext(path)[1]
        low    = load_image(path).unsqueeze(0).to(DEVICE)

        R, I, I_delta, S = model(low)

        # Debug: in range giá trị để phát hiện ảnh đen
        print(f'    S   : min={S.min():.4f}  max={S.max():.4f}  mean={S.mean():.4f}')
        print(f'    R   : min={R.min():.4f}  max={R.max():.4f}')
        print(f'    I_d : min={I_delta.min():.4f}  max={I_delta.max():.4f}')

        vutils.save_image(S,
            os.path.join(args.save_dir, f'{name}_S{ext}'))

        if args.decom:
            vutils.save_image(R,
                os.path.join(args.save_dir, f'{name}_R{ext}'))
            vutils.save_image(I.expand_as(R),
                os.path.join(args.save_dir, f'{name}_I{ext}'))
            vutils.save_image(I_delta.expand_as(R),
                os.path.join(args.save_dir, f'{name}_I_delta{ext}'))

        print(f'  Saved: {name}_S{ext}')

    print(f'[*] Done. Results saved to {args.save_dir}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # seed cho reproducibility
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        # RTX 5060: bật TF32 và cudnn benchmark
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32        = True
        torch.backends.cudnn.benchmark         = True

    model = BRLIENet(
        decom_layers=args.decom_layers,
        channel=args.channel,
        mid_channels=args.mid_channels,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    bin_params   = sum(p.numel() for m in model.modules()
                       if hasattr(m, 'weight') and
                          m.__class__.__name__ == 'BinaryConv2d'
                       for p in m.parameters())
    print(f'[*] Total params : {total_params:,}')
    print(f'[*] Binary params: {bin_params:,}')

    if args.phase == 'train':
        os.makedirs(args.ckpt_dir,  exist_ok=True)
        os.makedirs(args.sample_dir, exist_ok=True)

        # load data
        low_paths  = sorted(
            glob('./data/our485/low/*.png') + glob('./data/syn/low/*.png'))
        high_paths = sorted(
            glob('./data/our485/high/*.png') + glob('./data/syn/high/*.png'))
        assert len(low_paths) == len(high_paths), \
            'low/high image counts mismatch!'
        print(f'[*] Training pairs: {len(low_paths)}')

        eval_low_paths  = sorted(glob('./data/eval/low/*.*'))
        eval_high_paths = sorted(glob('./data/eval/high/*.*'))
        assert len(eval_low_paths) == len(eval_high_paths), \
            'eval low/high counts mismatch! Kiểm tra ./data/eval/high/'
        eval_pairs = list(zip(eval_low_paths, eval_high_paths))
        print(f'[*] Eval pairs   : {len(eval_pairs)}')

        dataset = LOLDataset(low_paths, high_paths, args.patch_size)
        loader  = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True)

        if args.train_phase in ('both', 'decom'):
            train_decom(model, loader, eval_pairs)
        if args.train_phase in ('both', 'relight'):
            train_relight(model, loader, eval_pairs)

    elif args.phase == 'test':
        test(model)
    else:
        print('[!] Unknown phase')
        exit(1)


if __name__ == '__main__':
    main()