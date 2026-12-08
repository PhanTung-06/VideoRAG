# VideoRAG web demo

Người dùng nhập một câu hỏi, demo tìm video liên quan nhất trong corpus rồi trả lời dựa trên video đó.

- **Pipeline:** giống paper VideoRAG (arXiv 2501.05874), dùng đúng các thành phần của thực nghiệm trong [`../experiments/`](../experiments/README.md).
  - Feature của video được trích bằng cùng các hàm.
  - Prompt được dựng bằng cùng code (`experiments/gen_vllm.py`).
- **Không phải thực nghiệm:** demo không chấm điểm và không dùng dataset làm tập test.

```
Query ──► InternVideo2 text encoder ──► score = α·sim(q, Text) + (1−α)·sim(q, Visual) ──► top-1 video
                                                                                            │
                         32 frame uniform (1 fps) [+ transcript] + query ──► Qwen2.5-VL 3B ──► Câu trả lời
```

## Thành phần

| Process | Env | Port | File | Mở ra ngoài? |
|---|---|---|---|---|
| Query encoder (InternVideo2-Stage2 1B) | `videorag_iv2` | 8601 | `encoder_server.py` | Không, chỉ 127.0.0.1 |
| LVLM (Qwen2.5-VL 3B qua `vllm serve`) | `vllm` | 8602 | `run_demo.sh` | Không, chỉ 127.0.0.1 |
| Web app (FastAPI + HTML) | `vllm` | 7860 | `app.py`, `static/index.html` | Theo `HOST` |
| Gradio + link public (tuỳ chọn) | `gradio_demo` | 7861 | `gradio_app.py` | Theo `HOST`, và link `*.gradio.live` |

Đường dẫn các env được khai báo trong `experiments/env.sh`, và có thể ghi đè bằng `experiments/env.local.sh` (xem [`../experiments/README.md`](../experiments/README.md#môi-trường)). Env `gradio_demo` chỉ cần `gradio` và `requests`.

```
webdemo/
├── README.md
├── build_index.py     tạo index video (chạy một lần) → index/corpus.npz, index/meta.json
├── encoder_server.py  HTTP server nhỏ: câu hỏi → vector InternVideo2 (POST /encode)
├── app.py             backend FastAPI: retrieval, gọi vLLM, stream câu trả lời (SSE), phục vụ video/frame
├── static/index.html  giao diện HTML/JS, không cần build
├── gradio_app.py      giao diện Gradio, gọi lại API của app.py, có link public
├── run_demo.sh        bật/tắt toàn bộ demo
├── index/             (output của build_index.py)
└── logs/              encoder.log, vllm.log, app.log, gradio.log
```

**Corpus và index:**
- **Corpus:** 957 video đã tải trong `datasets/videos/`, gồm video HowTo100M của Synthetic QA, WikiHowQA test và WikiHowQA train.
- **Index** (`index/corpus.npz`) giữ hai feature cho mỗi video, giống retrieval của thực nghiệm:
  - Visual: 4 frame, encode bằng InternVideo2.
  - Text: transcript chia thành các đoạn khoảng 38 token, encode từng đoạn rồi lấy trung bình.
- `build_index.py` dùng lại feature đã trích trong thực nghiệm, và chỉ trích thêm cho video chưa có.

**Method chọn được trên giao diện:**
- VideoRAG-VT: frame và transcript (mặc định).
- VideoRAG-V: chỉ frame.
- Naïve: không retrieval.
- Có tuỳ chọn chạy Naïve song song để so sánh hai câu trả lời.

**Cấu hình sinh:**
- Prompt giống `generation/utils/prompt.py`.
- Greedy decoding, tối đa 1024 token.
- Frame lấy đều (uniform), giống cấu hình chính của thực nghiệm. Demo không dùng frame selection.

## Chạy

### Bước 1: tạo index (một lần)

```bash
source experiments/env.sh
$IV2_PY webdemo/build_index.py
```

### Bước 2: bật demo

Lệnh dưới bật cả encoder, vLLM và web app. vLLM thường mất 2–6 phút để khởi động, lâu hơn khi máy đang bận.

```bash
webdemo/run_demo.sh
```

Mặc định web chỉ nghe ở `localhost:7860`, mở http://localhost:7860 trên chính máy chạy demo. Có ba cách để người khác dùng được:

- **Từ máy cá nhân, qua SSH tunnel.** Mở tunnel rồi vào http://localhost:7860:
  ```bash
  ssh -L 7860:127.0.0.1:7860 <user>@<server>
  ```
- **Cho máy khác trong mạng nội bộ.** Bind vào mọi địa chỉ, rồi vào `http://<IP-của-server>:7860`. Cũng có thể thay `0.0.0.0` bằng đúng IP của server. Demo không có đăng nhập.
  ```bash
  HOST=0.0.0.0 webdemo/run_demo.sh
  ```
- **Link internet qua Gradio.** Bật thêm giao diện Gradio ở cổng 7861 và một link public:
  ```bash
  GRADIO=1 webdemo/run_demo.sh
  ```
  - Script in link `https://….gradio.live` ra màn hình.
  - Link đổi sau mỗi lần khởi động lại và hết hạn sau tối đa 1 tuần.
  - Ai có link cũng dùng được, và lưu lượng đi qua server tunnel của Gradio.
  - Muốn Gradio chỉ chạy trong mạng nội bộ, không tạo link public, thì thêm `GRADIO_SHARE=0`.

### Biến môi trường của `run_demo.sh`

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `HOST` | `localhost` | Địa chỉ web app (và Gradio) lắng nghe. Dùng `0.0.0.0` để mở cho máy khác |
| `PORT` | `7860` | Cổng web app |
| `ENC_PORT` | `8601` | Cổng query encoder |
| `VLLM_PORT` | `8602` | Cổng vLLM |
| `GPU_MEM` | `0.3` | Tỉ lệ GPU cấp cho vLLM, khoảng 24 GB trên A100 80GB |
| `VLLM_MODEL` | `Qwen/Qwen2.5-VL-3B-Instruct` | Model sinh câu trả lời |
| `GRADIO` | `0` | Đặt `1` để bật giao diện Gradio |
| `GRADIO_PORT` | `7861` | Cổng Gradio |
| `GRADIO_SHARE` | `1` | Đặt `0` để không tạo link public |
| `WAIT_SECS` | `900` | Thời gian chờ tối đa để mỗi thành phần khởi động xong. vLLM thường cần 2–6 phút, lâu hơn khi máy đang bận |

### Tắt demo

- Nếu chạy ở foreground: bấm Ctrl+C. Script tắt mọi tiến trình nó đã bật.
- Nếu chạy nền:
  ```bash
  pkill -f webdemo/run_demo.sh
  ```

### Kiểm tra demo còn sống

Lệnh dưới trả về trạng thái của encoder và vLLM, cùng số video trong index:

```bash
/usr/bin/curl -s http://localhost:7860/api/info
```

## Lưu ý khi demo

- **Câu hỏi nên bằng tiếng Anh và thuộc dạng how-to**, vì corpus là video HowTo100M. Giao diện có sẵn vài câu ví dụ, mỗi câu đều retrieve đúng video.
- **Tiền tố "How to" được bỏ trước khi retrieval.** Lý do: WikiHowQA dùng query dạng HowTo100M (ví dụ "Make Vegan Pancakes") để retrieval. Câu đưa cho LVLM vẫn là câu gốc.
- **Câu hỏi ngoài chủ đề của corpus:** video top-1 sẽ lạc đề, và LVLM thường trả lời rằng video không có thông tin cần thiết. Đây cũng là một ví dụ tốt để minh hoạ vai trò của retrieval.
- **Bấm vào video khác trong bảng top-5** chỉ để xem. LVLM luôn chỉ dùng video top-1.
- **Lần hỏi đầu tiên chậm hơn**, vì vLLM còn warm-up và video dài decode lâu. Những lần sau, retrieval mất khoảng 0.05 giây và generation mất 2–6 giây. Qua link Gradio public thì mất khoảng 7 giây.
- **GPU dùng chung.** Nếu vLLM báo thiếu bộ nhớ vì GPU đang bận, chỉnh `GPU_MEM` cho vừa phần còn trống.

## API của `app.py`

- **`POST /api/ask`**
  - Body: `{"query", "method": "VideoRAG-VT" | "VideoRAG-V" | "Naive", "alpha": 0..1, "compare_naive": bool}`.
  - Kết quả trả về là stream SSE. Mỗi dòng có dạng `data: {...}`, gồm các event:
    - `retrieval`: top-5 video kèm score tổng, sim Text và sim Visual.
    - `start`: kèm prompt. Event này và hai event dưới có trường `target` là `main` hoặc `naive`.
    - `token`: một đoạn câu trả lời.
    - `done`: kèm số giây đã chạy.
    - `error`: thông báo lỗi.
    - `end`: kết thúc stream.
- **`GET /api/frames/{id}`:** 32 frame đưa vào LVLM, dạng thumbnail JPEG, kèm thời điểm của từng frame.
- **`GET /api/transcript/{id}`:** transcript của video.
- **`GET /video/{id}.mp4`:** file video, hỗ trợ tua (Range request).
- **`GET /api/info`:** số video, tên model, câu hỏi ví dụ, trạng thái encoder và vLLM.

Ví dụ gọi API từ dòng lệnh:

```bash
/usr/bin/curl -sN http://localhost:7860/api/ask -H 'Content-Type: application/json' -d '{"query": "How to make vegan pancakes", "method": "VideoRAG-VT", "compare_naive": false}'
```

## Sự cố đã gặp

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| `curl: error setting certificate file` | `curl` của anaconda trỏ sai thư mục CA. Dùng `/usr/bin/curl` |
| Gradio báo `PermissionError` ở `/tmp/gradio` | Thư mục đó thuộc user khác trên server. `gradio_app.py` đã chuyển cache sang `webdemo/.gradio_tmp/` |
| Không tạo được link share | Cần `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`. `run_demo.sh` đã đặt sẵn |
| Gradio trả lời rất chậm | Mỗi token Gradio lại xử lý lại 32 ảnh và video. Đã sửa: các output nặng chỉ gửi một lần (`gr.skip()`), và stream token được gom lại mỗi 0.1 giây |
| Thư mục tên `demo/` làm InternVideo2 lỗi import | Trùng tên với package `demo` của InternVideo2, nên thư mục demo được đặt tên là `webdemo/` |
