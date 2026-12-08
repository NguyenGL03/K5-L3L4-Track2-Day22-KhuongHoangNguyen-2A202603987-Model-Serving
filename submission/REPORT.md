# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Máy chạy lab dùng Windows 11 x64, Intel Core i7-11800H, RAM 24 GiB và NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GiB VRAM). Các phép đo ngày 08/12/2026 dùng llama.cpp b12977. Bản Windows x64 CPU chạy các phép đo chuẩn ở phần 1–3 và đối chứng ở phần 4. Bản Vulkan chạy phép kiểm tra lại gate Q8_0 và sweep GPU. [Bản phát hành b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

Phần 1 đối chiếu với Qwen3-8B Q4_K_M. Phần 2–4 dùng tier smoke Qwen3-0.6B vì workspace thiếu tệp KLD của Qwen3-8B. Tệp Qwen3-0.6B BF16 của Unsloth đã được kiểm SHA-256 và dùng để tạo cả Q4_K_M lẫn Q8_0 bằng `llama-quantize` cùng phiên bản. [Kho model GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF)

## Khuyến nghị

Trong phạm vi lab, chọn `llama-server` b12977 trên Vulkan (RTX 3050 Ti), Qwen3-0.6B Q8_0, một slot và prompt đặt khối cố định ở đầu. Q8_0 qua gate. Tại knee 3,506 req/s, cấu hình một slot cho goodput 2,670 req/s, TTFT p95 1,499 s và ITL trung vị 9,3 ms. Hai slot đạt cùng knee nhưng goodput thấp hơn và ITL cao hơn.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-Q8_0.gguf` | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3,506 | `results/sweep.json` |
| Goodput tại knee (req/s) | 2,670 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Với attention chuẩn, mỗi token lưu một vector K và một vector V cho mỗi KV head ở mỗi layer. Công thức là `byte/token = 2 × num_hidden_layers × num_key_value_heads × head_dim × byte/phần tử`. Để đổi sang MiB, nhân với số ô KV rồi chia cho `2^20`.

| Cấu hình | Layer | KV head | Head dim | Byte/token (`f16`) | MiB ở 4.096 ô | MiB ở 32.768 ô |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448 | 3.584 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448 | 3.584 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576 | 4.608 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576 | 4.608 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 | 5.120 |

`f16` dùng 2 byte/phần tử. `q8_0` dùng 34 byte cho mỗi khối 32 phần tử, gồm 32 giá trị int8 và một hệ số `f16`. Với Qwen3-8B, `q8_0` tốn 78.336 byte/token, tương đương 306 MiB ở 4.096 ô.

Hàm trong `servekit/kv.py` đọc các trường cấu hình của attention và từ chối cấu hình hybrid, MLA hoặc sliding-window có dấu hiệu tương ứng. Kết quả tính được lưu tại [results/kv.json](../results/kv.json).

Đối chiếu với llama-server b12977 trên CPU, dùng `Qwen3-8B-Q4_K_M.gguf`, `-c 4096`, `-np 1` và `-v`. Cả hai lượt dùng cùng kiểu dữ liệu cho K và V. Lượt `q8_0` bật Flash Attention (`-fa on`). Số đo lấy từ lần cấp phát thật sau lượt thử `fit`.

| Kiểu KV | Tính (MiB) | Server (MiB) | Sai lệch |
|---|---:|---:|---:|
| `f16` | 576,00 | 576,00 | 0,00% |
| `q8_0` | 306,00 | 306,00 | 0,00% |

Server cấp đúng 4.096 ô qua 36 layer ở cả hai lượt. K và V cùng kích thước, mỗi vùng chiếm 288 MiB với `f16` và 153 MiB với `q8_0`. Cả hai phép đối chiếu đạt ngưỡng sai lệch ≤ 2%. KV `q8_0` giảm 270 MiB, tương đương 46,875% so với `f16`.

## 2 · Thứ tự prompt

Dự đoán ghi trước khi đo phần 2. Biến thể A sẽ có TTFT trung vị thấp hơn B ít nhất 10 lần vì đặt system và tool schema ở đầu để các lượt dùng chung KV. Với B, mốc giờ đổi gần đầu prompt nên `--cache-reuse 256` khó khôi phục được phần lớn prefix. Dự đoán trung vị TTFT của hai lượt B sẽ nằm trong khoảng ±20% của nhau.

Phép đo dùng `Qwen3-0.6B-Q4_K_M.gguf`, `-c 8192`, `-np 1` và sinh tối đa 8 token. Mỗi biến thể chạy trên một tiến trình server riêng, với một lượt làm nóng và 20 lượt tính vào kết quả. Cả ba biến thể dùng cùng chuỗi câu hỏi.

| Biến thể | TTFT trung vị (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|
| A · `reuse 0` | 1191 | 42,5 | 2990 |
| B · `reuse 0` | 17655 | 3018,5 | 14 |
| B · `reuse 256` | 17111 | 3018,5 | 14 |

B với `reuse 0` chậm hơn A 14,8 lần. B với `reuse 256` giảm 3,1% TTFT so với B với `reuse 0`, trong khi số token lấy từ cache giữ nguyên. Hai kết quả khớp dự đoán. Trong b12977, vòng tìm đoạn KV có thể tiến con trỏ cache khi gặp token khác nhau, còn con trỏ của prompt mới đứng ở token giờ đã đổi. Vì vậy khối system và tool ở sau token giờ vẫn phải prefill lại. [Mã nguồn vòng reuse](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/server-context.cpp#L3778-L3824)

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng ghi trước khi đo trong `submission/gate.json` gồm mean KLD ≤ 0,05, trùng top-1 ≥ 90% và tụt điểm tiếng Việt ≤ 5 điểm phần trăm so với Q8_0. Hai ngưỡng đầu giữ phân phối và lựa chọn token gần BF16. Ngưỡng tiếng Việt cho phép hụt tối đa một câu trong 30 câu.

`llama-bench` đo prefill `pp512` và decode `tg128`, mỗi phép lặp 3 lần. Cả hai bản dùng chung logits tham chiếu từ Qwen3-0.6B BF16 trên `data/logix/kld_text.txt`, với 8 chunk × 512 token. Cửa tiếng Việt dùng cùng 30 câu LogiX và lấy Q8_0 làm mốc.

| Bản | GiB | `tg128` (token/s, mean ± SD) | `pp512` (token/s, mean ± SD) | Mean KLD | Trùng top-1 | PPL / BF16 | Tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0,369 | 26,6 ± 5,5 | 311,7 ± 29,0 | 0,060216 | 85,588% | 1,044056 | 17/30 (56,7%) | Trượt cửa 1 và 3 |
| Qwen3-0.6B-Q8_0 | 0,596 | 24,5 ± 2,2 | 179,7 ± 3,1 | 0,001330 | 97,598% | 0,999873 | 22/30 (73,3%) | Qua cửa 1 và 3 |

Q4_K_M nhẹ hơn 38,0%, có trung bình decode cao hơn 8,3% và prefill cao hơn 73,5% trên CPU này. Chênh lệch decode nhỏ so với độ dao động giữa ba lượt. Prefill cho thấy mức chênh rõ hơn trong lần đo này. Q4_K_M mất 5 câu so với Q8_0, tương đương 16,7 điểm phần trăm, nên bản được đưa vào sweep là Q8_0. Cửa context dài là phần tùy chọn của lab.

Kiểm tra lại Q8_0 trên Vulkan với cùng logits BF16 và bộ câu hỏi cho KLD 0,000833, trùng top-1 97,500%, PPL/BF16 0,998978 và 23/30 câu đúng (76,7%). Kết quả đạt ngưỡng KLD và tiếng Việt đã định, với điểm tiếng Việt cao hơn mốc Q8_0 trên CPU một câu. Chi tiết từng câu được lưu trong `vulkan_q8_validation`. [Kết quả quant](../results/quant.json)

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO ghi trước khi đo gồm TTFT p95 ≤ 2 s và ITL trung bình mỗi request ≤ 100 ms. Goodput đếm các request đạt cả hai ngưỡng.

Sweep dùng `-np 1, 2, 4`, `-c = 4096 × -np`, prefix chung, 20 request mỗi mức và 32 token đầu ra với `ignore_eos`. Hai đợt warm-up lấp cache trước khi bắt đầu. Mọi mức dùng cùng chuỗi đến open-loop Poisson (seed 22) được co giãn theo rate. Knee TTFT là mức cao nhất trước lần vỡ SLO đầu tiên, với điều kiện hàng chờ ổn định và không có request lỗi.

### Đối chứng CPU

| Rate (req/s) | p95 TTFT, `-np 1` (s) | p95 TTFT, `-np 2` (s) | p95 TTFT, `-np 4` (s) |
|---:|---:|---:|---:|
| 0,123 | 6,85 | 7,03 | 3,32 |
| 0,185 | 9,52 | 12,18 | 3,49 |
| 0,247 | 23,64 | 15,82 | 3,05 |
| 0,309 | 23,91 | 23,35 | — |

Ở 0,123 req/s, ITL trung vị lần lượt là 89, 161 và 152 ms. Cả ba cấu hình đã vượt SLO TTFT ở mức tải thấp nhất thử trên CPU. Số trong bảng lấy từ console của các mức đã chạy xong. Lượt bốn slot được dừng ở mức cuối theo yêu cầu tạm dừng. Log gốc nằm cục bộ tại `results/logs/sweep-cpu-np{1,2,4}.log`.

### Sweep Vulkan

Sweep đặt `LLAMA_BIN_DIR` tới `models/llama-b12977-win-vulkan-x64`, `LLAMA_ARG_DEVICE=Vulkan0` (RTX 3050 Ti) và `LLAMA_ARG_N_GPU_LAYERS=all`. Các mức tải dùng chung cho ba cấu hình, lấy từ thời gian phục vụ một request trên một slot sau warm-up.

| Rate (req/s) | p95 TTFT, `-np 1` (s) | p95 TTFT, `-np 2` (s) | p95 TTFT, `-np 4` (s) |
|---:|---:|---:|---:|
| 1,169 | 0,762 | 1,896 | 0,892 |
| 1,753 | 0,517 | 1,623 | 0,805 |
| 2,338 | 0,557 | 0,673 | 2,092 |
| 2,922 | 0,790 | 1,455 | 2,589 |
| 3,506 | 1,499 | 1,715 | 3,092 |
| 4,675 | 1,768 | 3,201 | — |
| 5,844 | 2,358 | 5,247 | — |

| `-np` | Knee (req/s) | Goodput tại knee (req/s) | ITL p50 / p95 tại knee (ms) |
|---:|---:|---:|---:|
| 1 | 3,506 | 2,670 | 9,3 / 12,1 |
| 2 | 3,506 | 2,533 | 18,6 / 21,8 |
| 4 | 1,753 | 1,640 | 20,2 / 24,8 |

Với một slot ở 4,675 req/s, TTFT p95 vẫn là 1,768 s nhưng hàng chờ đã tăng và server chỉ hoàn tất 3,080 req/s. Mức đó nằm ngoài knee. Bốn slot vượt ngưỡng TTFT ngay ở 2,338 req/s. Tại cùng mức 3,506 req/s, ITL trung vị tăng từ 9,3 lên 18,6 rồi 22,6 ms khi tăng từ một lên hai rồi bốn slot. Dấu `—` đánh dấu các mức bỏ qua khi đường tải đã quá tải.

![Knee](../results/sweep.svg)

## Giới hạn

Phần 2–4 dùng Qwen3-0.6B. Các số throughput, độ trễ và gate chỉ áp dụng cho cấu hình đã đo. Benchmark chạy trên một laptop, với ba lần lặp tốc độ và một seed tải. Khi đủ 20 request thành công, p95 là giá trị lớn thứ hai nên nhạy với các đợt request đến sát nhau. Prefix được làm nóng và đầu ra cố định 32 token trong sweep. Tải có prefix riêng hoặc câu trả lời dài hơn sẽ cần đo lại.

Gate dùng tám chunk văn bản và 30 câu LogiX. Q8_0 đạt 22/30 trên CPU và 23/30 trên Vulkan. Kết quả xác nhận ngưỡng tương đối của lab trên tập này. Chất lượng trên yêu cầu vận hành thực tế và context dài cần đánh giá riêng.
