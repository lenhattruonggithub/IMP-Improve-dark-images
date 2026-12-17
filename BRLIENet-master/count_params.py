"""
python count_params.py
Đếm parameters của DecomNet và BinRelightNet — bao gồm cả binary params.
"""
import sys
sys.path.insert(0, '/mnt/user-data/outputs')
from model import BRLIENet, DABCConv2d, HardBinaryConv
import torch

def sizeof_mb(params_count, bits=32):
    return params_count * bits / 8 / 1024 / 1024

def count_model(model):
    total       = sum(p.numel() for p in model.parameters())
    trainable   = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Binary weights (HardBinaryConv) — lưu real-valued nhưng inference dùng 1-bit
    bin_w = sum(
        m.weight.numel()
        for m in model.modules()
        if isinstance(m, HardBinaryConv)
    )

    # FP32 weights (tất cả còn lại)
    fp32_w = total - bin_w

    # Kích thước inference (binary weights chỉ cần 1 bit)
    size_train_mb    = sizeof_mb(total, 32)          # lúc train: toàn FP32
    size_infer_mb    = sizeof_mb(fp32_w, 32) + sizeof_mb(bin_w, 1)  # lúc infer

    return {
        'total':         total,
        'trainable':     trainable,
        'binary_w':      bin_w,
        'fp32_w':        fp32_w,
        'size_train_mb': size_train_mb,
        'size_infer_mb': size_infer_mb,
    }

m = BRLIENet(decom_layers=3, channel=64, mid_channels=24)

d_stats = count_model(m.decom_net)
r_stats = count_model(m.relight_net)
t_stats = count_model(m)

def print_stats(name, s):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Total params     : {s['total']:>12,}")
    print(f"  Trainable        : {s['trainable']:>12,}")
    print(f"  Binary weights   : {s['binary_w']:>12,}  (1-bit khi infer)")
    print(f"  FP32 weights     : {s['fp32_w']:>12,}")
    print(f"  Size (training)  : {s['size_train_mb']:>10.2f} MB  (FP32 all)")
    print(f"  Size (inference) : {s['size_infer_mb']:>10.4f} MB  (binary+fp32)")

print_stats("DecomNet (FP32)", d_stats)
print_stats("BinRelightNet (BNN)", r_stats)
print_stats("BRLIENet (total)", t_stats)

print(f"""
{'='*50}
  Ghi chú phần cứng
{'='*50}
  Inference size {t_stats['size_infer_mb']:.2f} MB
  → RAM cần khoảng {t_stats['size_infer_mb']*4:.0f}–{t_stats['size_infer_mb']*6:.0f} MB (buffer + activation)
  → Chạy được trên điện thoại mid-range (≥1GB RAM free)

  Để chạy trên CPU điện thoại thực tế cần export sang:
  - TFLite (Android)  : convert qua ONNX → TFLite
  - CoreML (iOS)      : torch.jit.script → coremltools
  - ONNX Runtime      : torch.onnx.export (universal)
""")
