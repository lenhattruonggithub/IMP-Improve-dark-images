# =============================================================================
#  BRLIENet — Binarized Retinex-inspired Low-light Image Enhancement
#  PyTorch 2.x  |  CUDA 12.8  |  RTX 5060
#
#  BNN primitives port trực tiếp từ DABC.py (BRVE) — không thay đổi logic:
#    LearnableBias, BinaryQuantize_Quad, HardBinaryConv, DACA, RPReLU
#    DABCConv2d, BinaryConv2dSkip1x1, BNNDownSample, BNNSkipUpSample
#  Kiến trúc theo bnnvd.py: BNNUnet + input scaling k
# =============================================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# ===  BNN PRIMITIVES — port 1:1 từ DABC.py  ================================
# ===========================================================================

class LearnableBias(nn.Module):
    """Learnable per-channel additive bias — shift activation trước sign."""
    def __init__(self, out_chn):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, out_chn, 1, 1))

    def forward(self, x):
        return x + self.bias.expand_as(x)


class BinaryQuantize_Quad(torch.autograd.Function):
    """
    STE với gradient quadratic (BRVE dùng cái này, KHÔNG phải clip đơn giản).
    forward : sign(x)
    backward: (2 - |2x|).clamp(min=0)  — hình tam giác, peak tại x=0
    """
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.sign(input)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = (2 - torch.abs(2 * input)).clamp(min=0)
        return grad_input * grad_output.clone()


class HardBinaryConv(nn.Conv2d):
    """
    Binary conv với per-INPUT-channel alpha scaling (BRVE cách tính alpha).
    STE trên weight: clamp(-1,1) thay vì sign — khác với cách naïve.
    """
    def __init__(self, in_chn, out_chn, kernel_size=3,
                 stride=1, padding=1, bias=True):
        super().__init__(in_chn, out_chn, kernel_size,
                         stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        w = self.weight
        # alpha: per-input-channel mean |w|  — shape [1, C_in, 1, 1]
        alpha = w.abs().mean(dim=[0, 2, 3], keepdim=True)  # theo BRVE: mean ở dim 1,2,3 → keepdim
        # Chú ý: BRVE code dùng dim=3,2,1 liên tiếp → tương đương mean([1,2,3])
        # nhưng keepdim ở mỗi step → cuối cùng shape [out,1,1,1]
        # Để giống hoàn toàn:
        alpha = (w.abs()
                 .mean(dim=3, keepdim=True)
                 .mean(dim=2, keepdim=True)
                 .mean(dim=1, keepdim=True))   # [out_chn, 1, 1, 1]
        alpha = alpha.detach()

        binary_weights_no_grad = alpha * torch.sign(w)
        # STE trên weight: dùng clamp thay vì sign để gradient chảy về w
        clipped = torch.clamp(w, -1.0, 1.0)
        binary_weights = (binary_weights_no_grad.detach()
                          - clipped.detach()
                          + clipped)           # trick: grad chỉ qua clipped
        return F.conv2d(x, binary_weights, self.bias,
                        stride=self.stride, padding=self.padding)


class DACA(nn.Module):
    """
    Distribution-Aware Channel Attention.
    Input: feature map [B, C, H, W]
    Tính 3 statistics: |mean|, mean, std → concat → Conv1d → sigmoid scale.
    """
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        t = int(abs((math.log(channels, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        self.conv    = nn.Conv1d(3, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, eps=1e-6):
        b, c, h, w = x.shape
        ch_mean = x.view(b, c, -1).mean(dim=2, keepdim=True)           # [B,C,1]
        ch_std  = (x.view(b, c, -1).var(dim=2, keepdim=True) + eps).sqrt()
        ch_abs  = self.avg_pool(x.abs()).squeeze(-1)                    # [B,C,1]

        y = torch.cat([ch_abs, ch_mean, ch_std], dim=2)  # [B, C, 3]
        y = self.conv(y.transpose(-1, -2))               # [B, 1, C]
        y = y.transpose(-1, -2).unsqueeze(-1)            # [B, C, 1, 1]
        return self.sigmoid(y)


class RPReLU(nn.Module):
    """
    Recurrent PReLU: bias0 → PReLU → bias1.
    Giữ âm (learnable slope) + shift để distribution thoải mái hơn cho sign.
    """
    def __init__(self, inplanes):
        super().__init__()
        self.pr_bias0 = LearnableBias(inplanes)
        self.pr_prelu = nn.PReLU(inplanes)
        self.pr_bias1 = LearnableBias(inplanes)

    def forward(self, x):
        return self.pr_bias1(self.pr_prelu(self.pr_bias0(x)))


# ---------------------------------------------------------------------------
# DABCConv2d — block chính (residual, in_c == out_c)
#
# forward(x):
#   move0(x) → DACA scale  (tính scale từ real-valued x)
#   move0(x) → BinaryQuantize_Quad → HardBinaryConv → * scale → RPReLU → + x
# ---------------------------------------------------------------------------

class DABCConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, bias=False):
        super().__init__()
        self.move0       = LearnableBias(in_channels)
        self.binary_conv = HardBinaryConv(in_channels, out_channels,
                                          kernel_size,
                                          padding=kernel_size // 2,
                                          bias=bias)
        self.relu = RPReLU(out_channels)
        self.daca = DACA(out_channels)

    def forward(self, x):
        out   = self.move0(x)
        scale = self.daca(out)                        # scale từ pre-binarize
        out   = BinaryQuantize_Quad.apply(out)        # binarize activation
        out   = self.binary_conv(out)                 # binary conv
        out   = out * scale                           # DACA compensation
        out   = self.relu(out)                        # RPReLU (giữ âm)
        out   = out + x                               # residual
        return out


# ---------------------------------------------------------------------------
# BinaryConv2dSkip1x1 — dùng khi in_c != out_c (channel mismatch)
# Binary path + FP32 1x1 skip
# ---------------------------------------------------------------------------

class BinaryConv2dSkip1x1(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 groups=1, bias=False):
        super().__init__()
        self.move0       = LearnableBias(in_channels)
        self.binary_conv = HardBinaryConv(in_channels, out_channels,
                                          kernel_size,
                                          padding=kernel_size // 2,
                                          bias=bias)
        self.relu      = RPReLU(out_channels)
        self.conv_skip = nn.Conv2d(in_channels, out_channels, 1, 1, 0,
                                   groups=groups)

    def forward(self, x):
        out = self.move0(x)
        out = BinaryQuantize_Quad.apply(out)
        out = self.binary_conv(out)
        out = self.relu(out)
        out = out + self.conv_skip(x)     # FP32 skip bù channel change
        return out


# ---------------------------------------------------------------------------
# BNNDownSample — stride-2 binary conv + AvgPool skip
# ---------------------------------------------------------------------------

class BNNDownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.move0       = LearnableBias(in_channels)
        self.binary_conv = HardBinaryConv(in_channels, out_channels,
                                          kernel_size=3, stride=2, padding=1)
        self.relu    = RPReLU(out_channels)
        self.conv_skip = nn.Conv2d(in_channels, out_channels, 1, 1, 0)
        self.pooling   = nn.AvgPool2d(2)

    def forward(self, x):
        out = self.move0(x)
        out = BinaryQuantize_Quad.apply(out)
        out = self.binary_conv(out)
        out = self.relu(out)
        skip = self.conv_skip(self.pooling(x))
        if skip.shape != out.shape:   # align nếu input lẻ pixel
            skip = F.interpolate(skip, size=out.shape[2:], mode='nearest')
        out = out + skip
        return out


# ---------------------------------------------------------------------------
# BNNSkipUpSample — bilinear upsample + BinaryConv2dSkip1x1 + add skip
# ---------------------------------------------------------------------------

class BNNSkipUpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear',
                                align_corners=False)
        self.conv = BinaryConv2dSkip1x1(in_channels, out_channels,
                                        kernel_size=3)

    def forward(self, x, y):
        up = self.conv(self.up(x))
        if up.shape != y.shape:
            up = F.interpolate(up, size=y.shape[2:], mode='nearest')
        return up + y

# ===========================================================================
# ===  NETWORK COMPONENTS  ==================================================
# ===========================================================================

def make_dabc_layers(n_blocks, channels):
    return nn.Sequential(*[
        DABCConv2d(channels, channels) for _ in range(n_blocks)
    ])


class BNNUnet(nn.Module):
    """
    U-Net thuần BNN — theo BNNUnet trong bnnvd.py.
    Global residual: output = dec1 + input_shortcut.
    """
    def __init__(self, n_feat=(24, 36, 48), n_block=(1, 3, 3)):
        super().__init__()
        f0, f1, f2 = n_feat
        b0, b1, b2 = n_block

        # Encoder
        self.enc1   = make_dabc_layers(b0, f0)
        self.down12 = BNNDownSample(f0, f1)
        self.enc2   = make_dabc_layers(b1, f1)
        self.down23 = BNNDownSample(f1, f2)
        self.enc3   = make_dabc_layers(b2, f2)

        # Decoder
        self.dec3    = make_dabc_layers(b2, f2)
        self.skip_c2 = DABCConv2d(f1, f1)
        self.up32    = BNNSkipUpSample(f2, f1)
        self.dec2    = make_dabc_layers(b1, f1)
        self.skip_c1 = DABCConv2d(f0, f0)
        self.up21    = BNNSkipUpSample(f1, f0)
        self.dec1    = make_dabc_layers(b0, f0)

    def forward(self, x):
        shortcut = x
        e1 = self.enc1(x)
        e2 = self.enc2(self.down12(e1))
        e3 = self.enc3(self.down23(e2))

        d3 = self.dec3(e3)
        d2 = self.dec2(self.up32(d3, self.skip_c2(e2)))
        d1 = self.dec1(self.up21(d2, self.skip_c1(e1)))
        return d1 + shortcut


# ===========================================================================
# ===  DecomNet — FP32 (không binarize)  ====================================
# ===========================================================================

class DecomNet(nn.Module):
    def __init__(self, layer_num=3, channel=64, kernel_size=3):
        super().__init__()
        layers = [nn.Conv2d(4, channel, kernel_size * 3,
                            padding=kernel_size * 3 // 2)]
        for _ in range(layer_num):
            layers += [nn.Conv2d(channel, channel, kernel_size,
                                 padding=kernel_size // 2),
                       nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(channel, 4, kernel_size,
                                padding=kernel_size // 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x_max = x.max(dim=1, keepdim=True).values
        out   = self.net(torch.cat([x_max, x], dim=1))
        R = torch.sigmoid(out[:, 0:3])
        I = torch.sigmoid(out[:, 3:4])
        return R, I


# ===========================================================================
# ===  BinRelightNet — theo BNNVD pattern  ==================================
# ===========================================================================

class BinRelightNet(nn.Module):
    """
    Input: I [B,1,H,W], R [B,3,H,W]
    Output: I_enhanced [B,1,H,W] ∈ (0,1)

    Pipeline (theo BNNVD):
      x * k  →  FP32 entry (Conv + LeakyReLU + 3×DABCConv2d)
             →  stage0 BNNUnet
             →  stage1 BNNUnet  (thay ShiftEncoder — không có temporal)
             →  fusion (FP32 1×1)
             →  stage2 BNNUnet
             →  FP32 output conv  →  residual + I_input  →  sigmoid
      / k  (undo scaling)
    """
    def __init__(self, mid_channels=24,
                 unet_n_feat=(24, 36, 48),
                 unet_n_block=(1, 3, 3)):
        super().__init__()
        C = mid_channels

        # Input scaling — bắt buộc để STE gradient không bằng 0
        self.k = (130.0 * C) / 64.0

        # FP32 entry: LeakyReLU (giữ âm ngay từ đầu)
        self.feat_extract = nn.Sequential(
            nn.Conv2d(4, C, 3, 1, 1, bias=True),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            DABCConv2d(C, C),
            DABCConv2d(C, C),
            DABCConv2d(C, C),
        )

        # 3 stage BNNUnet
        self.stage0 = BNNUnet(unet_n_feat, unet_n_block)
        self.stage1 = BNNUnet(unet_n_feat, unet_n_block)

        # Fusion FP32: feat_in + stage0 + stage1 → C
        self.fusion = nn.Sequential(
            nn.Conv2d(C * 3, C, 1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.stage2 = BNNUnet(unet_n_feat, unet_n_block)

        # FP32 output
        self.conv_out = nn.Conv2d(C, 1, 3, 1, 1, bias=True)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.1,
                                        nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, I, R):
        x = torch.cat([R, I], dim=1)    # [B, 4, H, W]

        # Scale input — đẩy activation ra ngoài [-1,1] để STE có gradient
        xs = x * self.k

        feat_in = self.feat_extract(xs)          # [B, C, H, W]
        s0      = self.stage0(feat_in)
        s1      = self.stage1(s0)

        fused   = self.fusion(torch.cat([feat_in, s0, s1], dim=1))
        s2      = self.stage2(fused)

        # Residual trên I_scaled, rồi undo scaling
        out = (xs[:, 3:4] + self.conv_out(s2)) / self.k
        return torch.sigmoid(out)               # [B, 1, H, W]


# ===========================================================================
# ===  BRLIENet — top-level  ================================================
# ===========================================================================

class BRLIENet(nn.Module):
    def __init__(self, decom_layers=3, channel=64,
                 mid_channels=24,
                 unet_n_feat=(24, 36, 48),
                 unet_n_block=(1, 3, 3)):
        super().__init__()
        self.decom_net   = DecomNet(layer_num=decom_layers, channel=channel)
        self.relight_net = BinRelightNet(
            mid_channels=mid_channels,
            unet_n_feat=unet_n_feat,
            unet_n_block=unet_n_block,
        )

    def forward(self, x_low):
        R, I    = self.decom_net(x_low)
        I_delta = self.relight_net(I, R)
        S       = R * I_delta.expand_as(R)
        return R, I, I_delta, S