# export_onnx.py
import os
import time
import numpy as np
import torch
import onnx
import onnxruntime as ort
from PIL import Image
import torchvision.transforms.functional as TF
from model import BRLIENet

CKPT_DECOM   = "./checkpoint/BRLIENet-Decom-best-epoch0100.pth"
CKPT_RELIGHT = "./checkpoint/BRLIENet-Relight-epoch0500.pth"
TEST_IMAGE   = r"D:\Python_cua_toi_2\imp_project\RetinexNet-master\data\test\low\night (47).jpg"   # thư mục hoặc path ảnh cụ thể
OUT_PATH     = "./brlienet.onnx"

# ── Load model ───────────────────────────────────────────────────────────────
model = BRLIENet(decom_layers=3, channel=64, mid_channels=24)

def load_weights(model, path, tag):
    ck = torch.load(path, map_location="cpu")
    # key là 'model' theo checkpoint structure của bạn
    state = ck.get("model", ck.get("model_state_dict", ck))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[{tag}] missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"  Missing keys (first 3): {missing[:3]}")

load_weights(model, CKPT_DECOM,   "Decom")
load_weights(model, CKPT_RELIGHT, "Relight")
model.eval()

# ── Sanity check với ảnh thật ────────────────────────────────────────────────
import glob
test_paths = TEST_IMAGE
if test_paths:
    img = Image.open(test_paths).convert("RGB")
    t = TF.to_tensor(img).unsqueeze(0)
    with torch.no_grad():
        R, I, I_delta, S = model(t)
    print(f"[Sanity] Input: {tuple(t.shape)}")
    print(f"  S range: [{S.min():.4f}, {S.max():.4f}]  ← phải khác [0,0]")
    print(f"  R range: [{R.min():.4f}, {R.max():.4f}]")
    # Save để xem bằng mắt
    TF.to_pil_image(S.squeeze(0).clamp(0,1)).save("sanity_output.png")
    TF.to_pil_image(t.squeeze(0)).save("sanity_input.png")
    print("  Saved: sanity_input.png / sanity_output.png — mở ra kiểm tra!")
else:
    print("[!] Không tìm thấy ảnh test, bỏ qua sanity check")

# ── Export ONNX ──────────────────────────────────────────────────────────────
class ExportWrapper(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        _, _, _, S = self.m(x)
        return S.clamp(0, 1)

wrapper = ExportWrapper(model)
wrapper.eval()

# opset 11 — ổn định nhất, không có version conversion warning
dummy = torch.randn(1, 3, 256, 256)
with torch.no_grad():
    torch.onnx.export(
        wrapper, dummy, OUT_PATH,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input":  {2: "H", 3: "W"},
            "output": {2: "H", 3: "W"},
        },

        do_constant_folding=True,
    )
print(f"\nExported → {OUT_PATH}")
print(f"File size: {os.path.getsize(OUT_PATH)/1024:.1f} KB")

# ── Simplify ─────────────────────────────────────────────────────────────────
try:
    from onnxsim import simplify
    model_onnx = onnx.load(OUT_PATH)
    model_sim, ok = simplify(model_onnx)
    if ok:
        onnx.save(model_sim, OUT_PATH)
        print(f"Simplified → {os.path.getsize(OUT_PATH)/1024:.1f} KB")
    else:
        print("[!] Simplify failed, dùng file gốc")
except Exception as e:
    print(f"[!] onnxsim error: {e}")

# ── Benchmark CPU ─────────────────────────────────────────────────────────────
sess = ort.InferenceSession(OUT_PATH, providers=["CPUExecutionProvider"])

for (h, w, label) in [(256, 256, "256×256"), (400, 600, "400×600")]:
    x = np.random.randn(1, 3, h, w).astype(np.float32) * 0.3
    # warmup
    sess.run(["output"], {"input": x})
    # đo 5 lần lấy trung bình
    times = []
    for _ in range(5):
        t0 = time.time()
        out = sess.run(["output"], {"input": x})[0]
        times.append((time.time() - t0) * 1000)
    avg = sum(times) / len(times)
    print(f"CPU {label}: {avg:.1f} ms  "
          f"(range [{out.min():.3f}, {out.max():.3f}])")