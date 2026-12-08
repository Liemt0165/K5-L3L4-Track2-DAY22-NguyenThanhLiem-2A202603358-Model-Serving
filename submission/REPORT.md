# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nguyễn Thanh Liêm - 2A202603358 · Máy: Intel Core i5-14400F, 32 GB RAM, NVIDIA GeForce RTX 3060 12 GB VRAM (Windows 11) · Engine + phiên bản: llama.cpp b13070 (CUDA 12.4, llama-server)
Model: Qwen3-8B · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (`llama.cpp b13070`, backend CUDA trên RTX 3060 12 GB) với bản **`Qwen3-8B-Q4_K_M.gguf`**, **`-np 8`**, đặt khối system + 18 tool cố định ở đầu prompt (layout A). Dưới SLO `TTFT p95 ≤ 2 s` và `ITL ≤ 100 ms`, cấu hình `-np 8` đạt knee cao nhất là **3.992** req/s (`-np 1`: 1.597, `-np 2`: 1.996, `-np 4`: 3.193) với goodput tối đa **2.757** req/s. `Qwen3-8B-Q4_K_M` **qua** toàn bộ gate (`mean KLD = 0.0126`, `top-1 = 90.7 %`, tiếng Việt `24/30` ngang `Q8_0`), đồng thời nhẹ VRAM (`4.68 GiB`) nên chứa trọn được 8 slot KV cache trong 12 GB VRAM.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q4_K_M.gguf (qua gate) | `results/quant.json` |
| Số slot (-np) | 8 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3.992 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA/MHA): `bytes/token = 2 (K, V) × layers × kv_heads × head_dim × bytes_per_element` (`2` byte với `f16`, `34/32` byte với `q8_0`). Với 5 config của Qwen3: `0.6B` và `1.7B` tốn **114.688** B/token (`28 × 8 × 128 × 2`, `448.0 MiB` ở `-c 4096`); `4B` và `8B` tốn **147.456** B/token (`36 × 8 × 128 × 2`, `576.0 MiB` ở `-c 4096`); `14B` tốn **163.840** B/token (`40 × 8 × 128 × 2`, `640.0 MiB` ở `-c 4096`).

Đối chiếu `llama-server` với `Qwen3-8B-Q4_K_M.gguf` ở `-c 4096`, `-np 1` (offload 37/37 layer lên `CUDA0`):
- `f16`: tính **576.00 MiB**, server cấp phát **576.0 MiB** (`CUDA0 KV buffer size = 576.00 MiB`), lệch **+0.00 %**.
- `q8_0`: tính **306.00 MiB**, server cấp phát **306.0 MiB**, lệch **+0.00 %**.

Hai số khớp tuyệt đối (lệch 0 %) vì Qwen3 dùng GQA chuẩn ở mọi layer, không có sliding window hay linear attention; hàm tính chủ động từ chối các kiến trúc hybrid (Qwen3.5/Qwen4) và MLA (DeepSeek) để tránh trả số sai.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: B (đặt giờ ở đầu) sẽ chậm hơn A khoảng 10–15 lần vì token giờ thay đổi làm mất toàn bộ prefix cache; kỳ vọng `--cache-reuse 256` sẽ dịch chuyển được các chunk KV phía sau để cứu lại phần lớn cache cho B.

Kết quả đo 20 lượt (`-np 1`, `Qwen3-8B-Q4_K_M`):
- **A (`reuse 0`)**: TTFT trung vị **41** ms (`cache_n = 2990`, `prompt_n = 42`).
- **B (`reuse 0`)**: TTFT trung vị **1623** ms (`cache_n = 14`, `prompt_n = 3018`).
- **B (`reuse 256`)**: TTFT trung vị **1597** ms (`cache_n = 14`, `prompt_n = 3018`).

Thí nghiệm phụ `--trim-demo` (cắt bỏ đoạn ghi chú đầu prompt thay vì đổi token): với `reuse 0`, lượt `new` mất **1760** ms (`cache_n = 3`, `prompt_n = 3000`); với `reuse 256`, lượt `new` giảm còn **121** ms (`cache_n = 3002`, `prompt_n = 1`).

Đối chiếu dự đoán: B chậm hơn A gần **40 lần** (lớn hơn mức 10–15 lần dự đoán), và dự đoán ở nửa sau đã **sai**: `--cache-reuse 256` không cứu được B vì vòng reuse của `llama.cpp` chỉ bỏ qua token dư trong cache chứ không bỏ qua token mới bị đổi ở đầu prompt, nên một token giờ thay đổi chặn toàn bộ khớp phía sau; reuse chỉ có tác dụng khi cắt bớt một đoạn tiền tố như trong `--trim-demo`.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `mean KLD ≤ 0.05`, `same-top ≥ 90 %`, tụt điểm tiếng Việt `≤ 5 điểm %` so với `Q8_0`; lý do: giữ độ lệch phân phối nhỏ so với BF16 và tránh tụt quá 1 câu trên 30 task LogiX để đảm bảo gọi tool và định dạng trả lời chính xác. Base logits được tạo trực tiếp từ `Qwen3-8B-BF16.gguf` (`8` chunk × `512` token của `kld_text.txt`), tốc độ đo bằng `llama-bench` lặp `5` lần trên RTX 3060:

| Bản | GiB | tg128 (tok/s) | pp512 (tok/s) | mean KLD | top-1 (%) | VN (/30) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-8B-Q4_K_M.gguf` | 4.68 | 60.5 ± 0.2 | 2093 ± 24 | 0.0126 | 90.7 | 24/30 (80.0 %) | QUA |
| `Qwen3-8B-Q8_0.gguf` | 8.11 | 37.6 ± 0.1 | 2282 ± 25 | 0.0006 | 96.3 | 24/30 (80.0 %) | QUA |

Quant tăng tốc mạnh pha decode (`Q4_K_M` đạt `60.5` tok/s, nhanh hơn `Q8_0` `37.6` tok/s khoảng **61 %** nhờ giảm băng thông đọc trọng số từ VRAM), nhưng **không** tăng tốc pha prefill (`pp512` của `Q4_K_M` là `2093` tok/s, hơi thấp hơn `2282` tok/s của `Q8_0` vì prefill bị giới hạn bởi tính toán và tốn thêm chi phí giải nén 4-bit). Cả hai bản đều **qua** gate, nên chọn `Q4_K_M` để chạy phục vụ nhiều slot.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop Poisson với `Qwen3-8B-Q4_K_M`, 20 request mỗi mức rate, cùng seed `22`, các slot đều được warm-up sẵn prefix chung (`cache_n = 2986`), cố định 32 token output (`ignore_eos`), `-c = 4096 × -np`. Với SLO `TTFT p95 ≤ 2.0 s` và `ITL ≤ 100 ms`:

- **`-np 1`**: knee **1.597** req/s (`p95 TTFT = 1.64 s`, `goodput max = 1.404 req/s`, `ITL p50 = 17.7 ms`, `ITL p95 = 17.8 ms`). Từ `1.996 req/s`, `p95 TTFT` vọt lên `2.70 s` (> 2 s).
- **`-np 2`**: knee **1.996** req/s (`p95 TTFT = 1.19 s`, `goodput max = 1.725 req/s`, `ITL p50 = 25.3 ms`, `ITL p95 = 27.0 ms`). Tại `2.395 req/s`, `p95 TTFT = 2.06 s`.
- **`-np 4`**: knee **3.193** req/s (`p95 TTFT = 1.71 s`, `goodput max = 2.331 req/s`, `ITL p50 = 24.3 ms`, `ITL p95 = 24.5 ms`). Tại `3.992 req/s`, `p95 TTFT = 2.11 s` và hàng chờ dài ra (`stable = False`).
- **`-np 8`**: knee **3.992** req/s (`p95 TTFT = 0.96 s`, `goodput max = 2.757 req/s`, `ITL p50 = 52.5 ms`, `ITL p95 = 61.9 ms`). Tại `4.790 req/s`, dù `p95 TTFT = 1.69 s < 2 s`, hàng chờ bắt đầu phình (`stable = False`) nên không tính làm knee.

Khác với thiết bị ít nhân tính toán bị nghẽn sớm ở `-np 2`, GPU RTX 3060 vẫn tăng được knee và goodput liên tục từ `-np 1` đến `-np 8` nhờ continuous batching. Đổi lại, khi nhiều slot cùng decode song song, `ITL p50` tăng từ `17.5–17.8 ms` (`-np 1`) lên `19.7–25.5 ms` (`-np 2`), `20.8–39.1 ms` (`-np 4`) và `20.8–57.6 ms` (`-np 8`, `ITL p95` lên tới `68.3 ms`), vẫn nằm trong SLO `100 ms`.

![Knee](../results/sweep.svg)

## Giới hạn

- Phần cứng đo là máy tính để bàn dùng GPU rời **RTX 3060 12 GB** và 32 GB RAM nên tốc độ và knee không đại diện cho laptop chạy CPU/iGPU.
- Mỗi mức rate trong sweep chỉ gửi `20` request (`p95` là giá trị thứ 19 nên dễ dao động theo mẫu nhỏ, ví dụ `ITL p50` ở `-np 4` đạt `39.1 ms` tại `1.996/s` rồi `24.3 ms` tại `3.193/s`), độ dài sinh cố định 32 token và giả định 100 % request dùng chung prefix (`--prefix shared`).
- Tập văn bản KLD nhỏ (`8` chunk × `512` token tự sinh cho LogiX); 30 câu tiếng Việt chỉ đủ phát hiện sai khác lớn; **Cửa 2 (context dài / needle 16k–32k)** chưa đo.
- Trên Windows, `servekit/server.py` cần dùng `proc.terminate()` thay `signal.SIGINT` khi dừng `llama-server`, và hàm `machine()` trong `steps/_common.py` không tự ghi thông tin GPU trên Windows vào JSON.
