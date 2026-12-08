# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Vũ Trọng Quang · Máy: AMD Ryzen 7 7735HS (8C/16T), 27.31 GiB RAM khả dụng (32 GiB, iGPU AMD Radeon 680M) · Engine + phiên bản: LM Studio (`llama.cpp-win-x86_64-vulkan-avx2` 2.14.0)
Model: `google/gemma-4-e2b` (`gemma-4-E2B-it-Q4_K_M`, đối chiếu thêm `gemma-4-E4B-it-UD-Q4_K_XL`) · Ngày đo: 08/12/2026

## Khuyến nghị

Không khuyến nghị đưa ngay bản `gemma-4-E2B-it-Q4_K_M` vào vận hành vì **trượt Cửa 3** (chỉ đạt 20/30 = 66,7% trên task tiếng Việt LogiX, tụt 20,0 điểm % so với mốc 86,7% của `gemma-4-E4B-it-UD-Q4_K_XL`) và cả hai bản đều **không qua đủ gate** do thiếu Cửa 1 (KLD). Nếu cần ưu tiên chất lượng tiếng Việt, nên chọn **`gemma-4-E4B-it-UD-Q4_K_XL`** (qua Cửa 3 với 26/30 = 86,7%, decode `14.9` t/s) kết hợp **1 slot (`-np 1`)** và bố cục prompt **A** (prefix cố định ở đầu), đồng thời bổ sung `llama-perplexity` để hoàn tất Cửa 1 KLD trước khi deploy. Nếu bắt buộc dùng `gemma-4-E2B-it-Q4_K_M` (`29.3` t/s) vì giới hạn tốc độ trên iGPU, ở mức SLO nghiêm ngặt (`TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`) thì ngay cả tại tải thấp nhất đã đo (`0.12` req/s) `p95 TTFT` đã là `4.52 s` (knee `< 0.12` req/s, `goodput` đỉnh `0.119` req/s tại `0.20` req/s với `-np 1`), nên cần nới SLO hoặc giảm độ dài prompt/dùng GPU rời.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `gemma-4-E4B-it-UD-Q4_K_XL` (qua Cửa 3; không qua đủ gate vì thiếu Cửa 1 KLD; `gemma-4-E2B-it-Q4_K_M` trượt Cửa 3) | `results/quant.json` |
| Số slot (-np) | `1` (trên `gemma-4-E2B-it-Q4_K_M`: `-np 1` vượt trội `-np 2` về p95 TTFT và goodput) | `results/sweep.json` |
| Knee dưới SLO (req/s) | Chưa đạt dưới `0.12` req/s (`knee_rate = null`; `goodput` đỉnh `0.119` req/s tại `0.20` req/s ở `-np 1`) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức chuẩn cho mô hình full-attention đồng nhất (như Qwen3) là `bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_element` (với `f16` = 2 byte/phần tử):

- `Qwen3-0.6B.json` (28 layers, 8 kv_heads, head_dim 128): **114.688 B/token** (`448.0 MiB` tại `-c 4096`).
- `Qwen3-1.7B.json` (28 layers, 8 kv_heads, head_dim 128): **114.688 B/token** (`448.0 MiB` tại `-c 4096`).
- `Qwen3-4B.json` / `Qwen3-8B.json` (36 layers, 8 kv_heads, head_dim 128): **147.456 B/token** (`576.0 MiB` tại `-c 4096`).
- `Qwen3-14B.json` (40 layers, 8 kv_heads, head_dim 128): **163.840 B/token** (`640.0 MiB` tại `-c 4096`).

Với **`gemma-4-E2B-it-Q4_K_M`**, hàm chuẩn `servekit.kv.attention_shape` từ chối vì đây là kiến trúc **hybrid ISWA + shared KV** (35 block, 20 `shared_kv_layers`, chỉ cấp phát KV thật cho 3 layer full-attention `head_dim=512` và 12 layer SWA `head_dim=256, window=512`, `kv_heads=1`, kiểu KV `q4_0` = `18/32` byte/phần tử). Khi tính riêng theo từng buffer và đối chiếu trực tiếp với log `llama_kv_cache` của LM Studio:

- Tại `-c 8192`, `--parallel 1`: tính toán `13.50 MiB` (full) + `3.38 MiB` (SWA, 1024 cells) = **16.88 MiB**; server báo **16.88 MiB** (lệch **+0.03%** do làm tròn 2 chữ số thập phân ở MiB).
- Tại `-c 131072`, `--parallel 4`: tính toán `216.00 MiB` (full) + `8.44 MiB` (SWA, 2560 cells) = **224.44 MiB**; server báo **224.44 MiB** (lệch **+0.00%**).

## 2 · Thứ tự prompt

- **Dự đoán trước khi đo:** Layout **A** (đặt ~3.100 token system + 18 tool schema cố định ở đầu, giờ và câu hỏi ở cuối) sẽ tận dụng prefix cache và giữ `TTFT` quanh ~1 s, còn Layout **B** (đặt chuỗi giờ thay đổi lên đầu) sẽ làm hỏng toàn bộ prefix match từ token đầu tiên khiến mọi lượt phải prefill lại cả ~3.156 token (~20–24 s/lượt).
- **Kết quả thực đo (20 lượt + 1 warm-up, `-c 8192`, `--parallel 1`):**
  - **Layout A (`A·LMStudio`):** TTFT trung vị **1137 ms** (`1.14 s`), trung bình `1145 ms`, `prompt_n` trung vị **56**, `cache_n` trung vị **3101**.
  - **Layout B (`B·LMStudio`):** TTFT trung vị **23816 ms** (`23.82 s`), trung bình `23501 ms`, `prompt_n` trung vị **3157**, `cache_n` trung vị **0**.
- **Nhận xét:** Kết quả khớp hoàn toàn dự đoán: đặt 1 dòng thời gian lên đầu làm TTFT chậm gấp **20,9×** (`23816 ms` so với `1137 ms`) vì `cache_n` rơi từ `3101` xuống `0`. Log của LM Studio (`llama.cpp` 2.14.0) cũng cho thấy ở Layout A, dù Gemma 4 có SWA (`n_swa = 512`), cơ chế context checkpoint giúp giữ lại phần prefix cố định và chỉ tính lại 48–64 token cuối.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng gate (đã ghi trong `submission/gate.json` vào `2026-12-08T16:04:51`, trước khi đo): `max_mean_kld = 0.05`, `min_same_top_pct = 90`, `max_vi_drop_pts = 5`; lý do: *giữ phân phối token gần bản gốc (KLD ≤ 0.05, trùng top-1 ≥ 90%) và không giảm quá 5 điểm % (~1–2/30 câu) trên tác vụ vận hành tiếng Việt LogiX*.

| Model (GGUF) | GiB | tg128 (t/s) | pp~512 (t/s) | KLD / same-top | VN (30 task) | Gate |
|---|---:|---:|---:|---|---:|---|
| `gemma-4-E2B-it-Q4_K_M` | 3.19 | `29.3 ± 1.6` | `179.7 ± 20.7` | N/A | `20/30` (66.7%) | **Trượt Cửa 3** (tụt `20.0` điểm % > 5) · thiếu KLD |
| `gemma-4-E4B-it-UD-Q4_K_XL` | 4.75 | `14.9 ± 0.3` | `94.3 ± 7.3` | N/A | `26/30` (86.7%) | **Qua Cửa 3** (mốc tham chiếu) · thiếu KLD (chưa qua đủ gate) |

- Khi chuyển từ `E4B` (`4.75 GiB`) xuống `E2B` (`3.19 GiB`), cả pha decode (`tg128`: `14.9 → 29.3 t/s`, nhanh gấp **1,97×**) lẫn pha prefill (`pp~512`: `94.3 → 179.7 t/s`, nhanh gấp **1,91×**) đều tăng tốc gần gấp đôi vì số tham số thực thi giảm ~2× (lưu ý đây là so sánh 2 cỡ model `E2B` vs `E4B` cùng lượng tử hóa ~4-bit trên LM Studio, không phải cùng 1 cỡ model ở 2 mức bit `Q4_K_M` vs `Q8_0` — với cùng 1 model, quant hóa chủ yếu tăng tốc pha decode vốn bị memory-bandwidth bound, còn pha prefill vốn compute-bound ít cải thiện hoặc giảm nhẹ do dequantize).
- **Cửa 3 (tiếng Việt):** `E2B` sai nhiều câu tính tổng khối lượng, quá tải và trích xuất quy tắc (`20/30`), tụt 20 điểm % nên không đạt gate chất lượng nếu lấy `E4B` làm chuẩn. **Cửa 1 (KLD):** chưa đo được vì máy chỉ có LM Studio API, không có `llama-perplexity` và file base logits 16-bit.

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO đã ghi trước khi đo: **TTFT p95 ≤ 2.0 s**, **ITL ≤ 100 ms**; tải open-loop Poisson (`seed = 22`, `n = 16` request/mức, `n_predict = 32`, `shared prefix`, `ctx = 4096 × -np`) trên `gemma-4-E2B-it-Q4_K_M`:

- **`-np 1` (`-c 4096`):** 1 request một mình có `TTFT = 1.17 s`, `e2e = 2.20 s`.
  - `0.12 req/s`: `p50 TTFT = 1.14 s`, `p95 TTFT = 4.52 s`, `ITL p50 = 32.8 ms`, `goodput = 0.089 req/s` (ổn định, 0 lỗi).
  - `0.20 req/s`: `p50 TTFT = 1.70 s`, `p95 TTFT = 4.87 s`, `ITL p50 = 34.2 ms`, `goodput = 0.119 req/s` (đỉnh goodput).
  - `0.32 req/s`: `p50 TTFT = 5.90 s`, `p95 TTFT = 11.66 s`, `ITL p50 = 35.3 ms`, `goodput = 0.019 req/s`.
  - `0.48 req/s`: `p50 TTFT = 6.16 s`, `p95 TTFT = 8.73 s`, `ITL p50 = 33.1 ms`, `goodput = 0.050 req/s`.
- **`-np 2` (`-c 8192`):** 1 request một mình có `TTFT = 1.82 s`, `e2e = 2.24 s`.
  - `0.12 req/s`: `p50 TTFT = 10.65 s`, `p95 TTFT = 21.00 s`, `ITL p50 = 28.6 ms`, `goodput = 0.044 req/s`.
  - `0.20 req/s`: `p50 TTFT = 10.48 s`, `p95 TTFT = 28.09 s`, `ITL p50 = 22.6 ms`, `goodput = 0.000 req/s` (8 lỗi timeout > 30 s, hàng chờ vỡ).
  - `0.32 req/s`: `p50 TTFT = 16.20 s`, `p95 TTFT = 22.53 s`, `ITL p50 = 71.8 ms`, `goodput = 0.000 req/s` (9 lỗi timeout).
  - `0.48 req/s`: `p50 TTFT = 22.67 s`, `p95 TTFT = 25.29 s`, `ITL p50 = 48.3 ms`, `goodput = 0.000 req/s` (1 lỗi timeout).
- **Nhận xét & Đánh đổi:** Trên cả `-np 1` và `-np 2`, `knee_rate = null` vì ở ngay tải `0.12 req/s`, các đợt dồn ngẫu nhiên của Poisson khiến `p95 TTFT` vượt `2.0 s`. Tuy nhiên `-np 1` giữ `p50 TTFT` dưới `1.70 s` tới `0.20 req/s` (`goodput` cao nhất `0.119 req/s`), trong khi **`-np 2` làm p95 TTFT tệ hơn gấp 4–5×** (`21.00 s` ngay ở `0.12 req/s`) do tranh chấp compute trên iGPU và miss cache SWA giữa 2 slot khiến nhiều request phải prefill lại từ đầu (~20 s), đồng thời khi tăng tải lên `0.32 req/s`, `ITL p50` ở `-np 2` cũng tăng vọt lên `71.8 ms` (so với `35.3 ms` ở `-np 1`).

![Knee](../results/sweep.svg)

## Giới hạn

1. **Khác biệt engine & công cụ:** Máy không cài bộ binary `llama.cpp` CLI (`llama-server`, `llama-bench`, `llama-perplexity`, `llama-quantize`), nên toàn bộ thực nghiệm chạy qua HTTP API và `lms` CLI của LM Studio (`llama.cpp` Vulkan AVX2 backend). Do đó **Cửa 1 (KLD)** chưa đo được (để `null`) và phần so sánh Task 3 so sánh hai cỡ model sẵn có trên máy (`E2B Q4_K_M` vs `E4B UD-Q4_K_XL`) thay vì hai mức quant của cùng một model.
2. **Tràn KV pool khi `-np 4` ở `-c 8192`:** Ở lần thử ban đầu với `-np 4` và `-c 8192`, LM Studio báo lỗi `decode: failed to find a memory slot` / `Context size has been exceeded` vì unified KV pool chia tổng `8192` token cho các slot, không đủ chứa đồng thời `4 × 3.156 = 12.624` token khi warm-up. Việc cấp `ctx = 4096 × -np` là bắt buộc, và trong phạm vi sweep cuối cùng chỉ đo `-np 1` và `-np 2` (do `-np 2` đã bão hòa và vỡ hàng chờ sớm trên iGPU).
3. **Cỡ mẫu & độ dài sinh:** Task 4 dùng `n = 16` request/mức và `n_predict = 32` token nên độ nhạy p95 có sai số mẫu nhỏ; Task 3 chỉ có 30 câu tiếng Việt LogiX và không chạy Cửa 2 (needle-in-a-haystack context dài). Ngoài ra, máy chạy Windows cùng các tiến trình nền bình thường trên iGPU chia sẻ RAM hệ thống nên tốc độ có dao động nhiệt/băng thông.
