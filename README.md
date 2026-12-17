# BReLieNet — Lý thuyết

## RetinexNet — nguyên lý

### Lý thuyết Retinex

**Retinex** (Retina + Cortex) xuất phát từ quan sát của nhà khoa học Edwin Land năm 1971: mắt người nhìn màu sắc của vật thể **ổn định** dù ánh sáng chiếu vào thay đổi. Chiếc áo đỏ vẫn trông đỏ dù trong phòng tối hay ngoài nắng.

Lý do: não người tách biệt được hai thứ trong ảnh nhìn thấy — **bản thân vật thể** (reflectance) và **ánh sáng chiếu vào** (illumination). Công thức:

```
S = R ⊙ I
```

Trong đó:

- `S` là ảnh quan sát được
- `R` là reflectance (màu sắc, kết cấu thực của vật)
- `I` là illumination (bản đồ ánh sáng)
- `⊙` là phép nhân từng pixel

Với ảnh thiếu sáng: `I` nhỏ → `S` tối. Nếu tách được `R` và `I` ra, chỉ cần tăng `I` lên rồi nhân lại là có ảnh sáng.

### DecomNet làm gì

Bài toán tách `R` và `I` từ `S` là **ill-posed** — vô số cặp `(R, I)` có thể cho ra cùng một `S`. DecomNet giải quyết bằng cách học từ dữ liệu với hai ràng buộc:

**Ràng buộc 1 — Reflectance nhất quán:**  
Ảnh tối và ảnh sáng của cùng một cảnh phải có cùng `R`. Vật thể không đổi, chỉ ánh sáng đổi.

**Ràng buộc 2 — Illumination phải smooth:**  
Ánh sáng trong tự nhiên thay đổi từ từ, không có ranh giới cứng như vật thể.

Không cần ground truth cho `R` và `I` — mạng tự học chỉ từ hai ràng buộc này.

### RelightNet làm gì

Nhận `I` (illumination map tối) và `R`, học cách tạo ra `I_delta` (illumination map sáng hơn). Dùng encoder-decoder để nhìn cả context rộng (global brightness) lẫn chi tiết cục bộ (local contrast).

Kết quả cuối:

```
S_enhanced = R ⊙ I_delta
```

---

## Binary Neural Network — nguyên lý

### Tại sao cần BNN

Model thông thường lưu mỗi weight bằng **32 bit** (số thực float). BNN nén xuống còn **1 bit** — mỗi weight chỉ là `+1` hoặc `-1`.

Kết quả:

- Model nhỏ hơn **32 lần**
- Phép nhân ma trận được thay bằng phép **XOR + đếm bit** — nhanh hơn rất nhiều trên phần cứng đơn giản

### Vấn đề cốt lõi: gradient không chạy qua được

Hàm `sign(x)` có đạo hàm = 0 ở hầu hết mọi nơi (và không xác định tại `x = 0`). Nếu dùng thẳng, gradient không chạy ngược về được để update weight — mạng không học được gì.

**Giải pháp: Straight-Through Estimator (STE)**

Ý tưởng đơn giản nhưng hiệu quả:

- **Forward:** dùng `sign(x)` thật
- **Backward:** *giả vờ* hàm đó là identity (hoặc clip)

```
Forward : y = sign(x)        # +1 hoặc -1
Backward: dy/dx = 1           # nếu |x| ≤ 1, ngược lại = 0
```

Gradient "đi thẳng qua" hàm binarize như thể nó không tồn tại — nên gọi là **Straight-Through**.

### Vấn đề thứ hai: ReLU phá vỡ BNN

Đây là bug quan trọng nhất thường gặp. Luồng dữ liệu:

```
Block 1 output → ReLU → tất cả giá trị ≥ 0
→ sign_ste(x ≥ 0) = +1 cho mọi x
→ activation toàn +1
→ binary conv chỉ là tổng weights
→ mất hoàn toàn thông tin không gian
```

**Giải pháp:** dùng **PReLU** — có learnable slope cho vùng âm, giữ lại giá trị âm. Block tiếp theo nhận input có cả âm lẫn dương, `sign_ste` mới tạo ra mix `+1`/`-1` có ý nghĩa.

### Vấn đề thứ ba: binarize input toàn một phía

Ngay cả với PReLU, nếu input chưa được chuẩn hóa thì phần lớn giá trị vẫn có thể lệch về một phía.

**Giải pháp:** **pre-activation Batch Normalization** — đặt BN *trước* khi binarize activation:

```
x → BN (zero-mean, unit-variance) → sign_ste → ~50% là +1, ~50% là -1
```

Đây là lý do `BinaryConv2d` trong code có BN bên trong, chạy trước `sign_ste`.

### DABC — bù lại information loss

Khi ép 32 bit xuống 1 bit, mất rất nhiều thông tin về magnitude và distribution của activation. **BRVE** đề xuất **Distribution-Aware Binary Convolution (DABC)**:

Sau khi binary conv xong, dùng một nhánh FP32 nhỏ tính mean và std của feature map, học một scale factor để "tiêm" lại thông tin phân phối đó vào output.

```
x (real-valued)
├─→ BN → sign → BinaryConv → output_bin
└─→ mean + std → FC layers → scale ∈ (0,1)
                              ↓
                    output_bin × scale  →  thông tin phân phối được khôi phục
```

---

## Toàn bộ pipeline BRLIENet

Ghép lại, luồng chạy của model như sau:

```
Ảnh tối S_low
        ↓
    DecomNet (FP32)
        ├─→ R  (reflectance, màu sắc thực của cảnh)
        └─→ I  (illumination map, bản đồ ánh sáng hiện tại)
        ↓
    BinRelightNet
        [FP32 conv0]              → encode vào feature space
        [SpatialShift2D]          → mở rộng receptive field
        [DABCBlock × 3 encoder]   → học đặc trưng (1-bit)
        [DABCBlock × 3 decoder + skip] → reconstruct
        [FP32 fusion + refine + Sigmoid] → ra I_delta ∈ (0,1)
        ↓
    I_delta (illumination đã tăng sáng)
        ↓
S_enhanced = R ⊙ I_delta
```

**Tóm tắt vai trò:**

- **DecomNet** hiểu cảnh là gì (tách reflectance và illumination).
- **BinRelightNet** học cách sửa ánh sáng (tạo illumination map sáng hơn).

Hai phần được train tách biệt nên mỗi phần tập trung vào một nhiệm vụ rõ ràng — đây cũng là lý do tại sao kiến trúc này hoạt động tốt hơn một mạng end-to-end đơn giản.
