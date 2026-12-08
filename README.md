# 📽️ VideoRAG: Retrieval-Augmented Generation over Video Corpus

[![Paper](https://img.shields.io/badge/arXiv-2501.05874-b31b1b)](https://arxiv.org/abs/2501.05874)
[![Python](https://img.shields.io/badge/Python-3.8%2B-orange)](https://www.python.org/downloads/release/python-380/)

> Repo này dựa trên code gốc của nhóm tác giả paper [**VideoRAG: Retrieval-Augmented Generation over Video Corpus**](https://arxiv.org/abs/2501.05874) ([starsuzi/VideoRAG](https://github.com/starsuzi/VideoRAG)), và bổ sung một bản tái hiện quy mô nhỏ (Qwen2.5-VL-3B, InternVL2.5-8B, tự cài lại frame selection) cùng một web demo. Cách cài đặt, training, chạy thực nghiệm và demo: xem [Get Started](#-get-started). Kết quả: [`experiments/RESULTS.md`](experiments/RESULTS.md).

## 🔍 What is VideoRAG?

![VideoRAG](./assets/figure.png)

VideoRAG is a Retrieval-Augmented Generation (RAG) framework designed to bring video retrieval into the generative AI landscape. While most RAG systems focus on text retrieval, VideoRAG dynamically retrieves videos based on relevance and incorporates both visual and textual information into response generation.

Our VideoRAG implementation includes the following key features:
* ✅ **Dynamic Video Retrieval:** Selects relevant videos based on query relevance.
* ✅ **Multimodal Representation:** Uses both visual and textual information for retrieval and response generation.
* ⏳ **Frame Selection Mechanism:** Efficiently selects key frames from (long) videos.
* ⏳ **Textual Information Extraction:** Leverages textual cues when subtitles are missing.
* ✅ **State-of-the-Art Performance:** Outperforms existing baselines on multiple benchmarks.

## 📖 Abstract

Retrieval-Augmented Generation (RAG) is a powerful strategy for improving the factual accuracy of models by retrieving external knowledge relevant to queries and incorporating it into the generation process. However, existing approaches primarily focus on text, with some recent advancements considering images, and they largely overlook videos, a rich source of multimodal knowledge capable of representing contextual details more effectively than any other modality. While very recent studies explore the use of videos in response generation, they either predefine query-associated videos without retrieval or convert videos into textual descriptions losing multimodal richness. To tackle these, we introduce VideoRAG, a framework that not only dynamically retrieves videos based on their relevance with queries but also utilizes both visual and textual information. The operation of VideoRAG is powered by recent Large Video Language Models (LVLMs), which enable the direct processing of video content to represent it for retrieval and the seamless integration of retrieved videos jointly with queries for response generation. Also, inspired by that the context size of LVLMs may not be sufficient to process all frames in extremely long videos and not all frames are equally important, we introduce a video frame selection mechanism to extract the most informative subset of frames, along with a strategy to extract textual information from videos (as it can aid the understanding of video content) when their subtitles are not available. We experimentally validate the effectiveness of VideoRAG, showcasing that it is superior to relevant baselines.

## 📌 Get Started

> Phần này hướng dẫn chạy những gì fork này bổ sung: **bản tái hiện quy mô nhỏ** của paper (`experiments/`), gồm cả phần **training** bộ chọn frame, và **web demo** (`webdemo/`).
>
> - Chi tiết thực nghiệm: [`experiments/README.md`](experiments/README.md).
> - Chi tiết demo: [`webdemo/README.md`](webdemo/README.md).
> - Kết quả so với paper: [`experiments/RESULTS.md`](experiments/RESULTS.md).

### 1. Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `retrieval/`, `generation/` | Code gốc của tác giả: InternVideo2 retrieval, prompt, model LVLM và metric (`generation/evaluation.py`) |
| `datasets/qa/` | WikiHowQA và Synthetic QA, mỗi bộ 534 câu |
| `datasets/scripts/` | Transcript có sẵn (subtitle gốc hoặc ASR), nên không cần chạy Whisper |
| `experiments/` | Tái hiện quy mô nhỏ: retrieval, generation 6 method, ablation, training bộ chọn frame (`experiments/fs/`), chấm điểm |
| `webdemo/` | Demo: nhập câu hỏi → retrieve video → LVLM trả lời, có giao diện web và Gradio |

Pipeline của cả thực nghiệm và demo:

```
Query ──► InternVideo2 ──► score = α·sim(q, Text) + (1−α)·sim(q, Visual)  (α = 0.5) ──► top-1 video
                                                                                         │
                32 frame (1 fps, ≤224²) [+ transcript] + query ──► Qwen2.5-VL-3B ──► câu trả lời
```

### 2. Cài đặt

**Yêu cầu:**
- Linux, GPU NVIDIA. Đã chạy trên một A100 80GB dùng chung; vLLM chỉ cần khoảng 0.3–0.42 bộ nhớ GPU.
- Khoảng 15 GB ổ đĩa cho video.
- `node` (yt-dlp cần để tải YouTube) và `ffmpeg`.

**Môi trường Python.** Cần bốn env, mỗi env cho một nhóm việc, vì các thư viện không tương thích nhau (InternVideo2 cần transformers 4.28, vLLM cần bản mới).

| Env | Dùng cho |
|---|---|
| `videorag` | Chấm điểm, tải video, training bộ chọn frame |
| `videorag_iv2` | InternVideo2: trích feature retrieval, encoder câu hỏi của demo |
| `vllm` | Sinh câu trả lời (thực nghiệm), server LVLM và backend của demo |
| `gradio_demo` | Giao diện Gradio và link public (tuỳ chọn) |

Phiên bản trong các lệnh dưới là những bản đã chạy được.

```bash
conda create -n videorag python=3.10 -y
conda run -n videorag pip install torch==2.6.0 transformers==4.51.3 accelerate rouge-score nltk bert-score scikit-learn opencv-python yt-dlp
```

```bash
conda create -n videorag_iv2 python=3.10 -y
conda run -n videorag_iv2 pip install torch==2.6.0 torchvision==0.21.0 transformers==4.28.1 timm==0.5.4 einops fvcore open_clip_torch opencv-python scipy pandas psutil termcolor pyyaml tqdm
```

```bash
conda create -n vllm python=3.12 -y
conda run -n vllm pip install vllm==0.19.1 fastapi uvicorn openai httpx opencv-python-headless
```

```bash
conda create -n gradio_demo python=3.12 -y
conda run -n gradio_demo pip install gradio requests pillow
```

Lưu ý về các env:
- **`videorag_iv2`:** không cần `flash_attn`, `apex` hay `deepspeed` của InternVideo2. Code tự thay `flash_attn` bằng module giả, vì cấu hình stage-2 không dùng tới. Nếu thiếu gói nào khi import, cài thêm theo [`retrieval/models/InternVideo2/requirements.txt`](retrieval/models/InternVideo2/requirements.txt).
- **InternVL2.5-8B** (tuỳ chọn) cần sentencepiece 0.2.0, vì bản 0.2.2 không đọc được tokenizer của InternLM2. Cài vào một thư mục riêng:
  ```bash
  pip install --target ~/spm020 sentencepiece==0.2.0
  ```
- **Đường dẫn env.** Mặc định, script tìm các env theo tên trong thư mục `envs` của conda. Nếu đặt env ở chỗ khác, hoặc cần khai báo thư mục sentencepiece ở trên (`SPM020_PATH`), chép file mẫu rồi sửa:
  ```bash
  cp experiments/env.local.sh.example experiments/env.local.sh
  ```

**Checkpoint InternVideo2.** File [`InternVideo2-stage2_1b-224p-f4.pt`](https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4) là checkpoint gated. Cần đăng nhập Hugging Face và bấm chấp nhận license trên trang model, rồi tải về `checkpoints/`:

```bash
conda run -n videorag huggingface-cli download OpenGVLab/InternVideo2-Stage2_1B-224p-f4 InternVideo2-stage2_1b-224p-f4.pt --local-dir checkpoints
```

Qwen2.5-VL-3B-Instruct, InternVL2.5-8B và CLIP ViT-B/32 tự tải từ Hugging Face khi chạy lần đầu.

### 3. Chuẩn bị dữ liệu

Câu hỏi và transcript đã có trong repo. Chỉ cần tạo tập con và tải video. Mọi lệnh chạy từ thư mục gốc repo.

```bash
experiments/run_all.sh data download
```

- **`data`:** lấy ngẫu nhiên 150 câu WikiHowQA làm tập test (seed 0). 384 câu còn lại dùng để training bộ chọn frame. Bước này cũng ghi danh sách video cần tải.
- **`download`:** tải khoảng 1,000 video HowTo100M (≤360p, chỉ hình) vào `datasets/videos/`. Lần chạy của nhóm tải được 957 video.
  - Mỗi video mất khoảng 5–10 giây.
  - Video đã bị xoá khỏi YouTube thì báo `FAIL` và bị bỏ qua. Lần chạy của nhóm còn dùng được 513/534 câu Synthetic và 142/150 câu WikiHowQA.

### 4. Training (bộ chọn frame)

InternVideo2 và các LVLM đều dùng bản pretrained, không fine-tune. Phần duy nhất cần training là hai bộ chọn frame của paper (mục 2.3, Phụ lục A.3). Tác giả không phát hành code cho phần này, nên `experiments/fs/` tự cài lại theo mô tả của paper.

- **Bộ chọn cho retrieval:** chọn 4 trong 8 frame ứng viên để encode video.
- **Bộ chọn cho generation:** chọn 32 trong 64 frame ứng viên để đưa vào LVLM.

Cả hai là MLP 3 lớp trên đặc trưng CLIP, được training trên 361 câu WikiHowQA ngoài tập test.

Bước `fs` chạy toàn bộ quy trình, kể cả đánh giá. Cần chạy `retrieval` trước, vì bước `fs` dùng file retrieval của nó:

```bash
experiments/run_all.sh retrieval fs
```

Hoặc chạy từng bước:

```bash
source experiments/env.sh
```

```bash
# 1. Frame ứng viên: 1 fps → CLIP → k-means (8 và 64 ứng viên mỗi video) → experiments/fs/cands/
$VIDEORAG_PY experiments/fs/candidates.py experiments/data/videos_all.txt experiments/data/videos_wikihow_train.txt
```

```bash
# 2a. Nhãn cho bộ chọn retrieval: độ giống InternVideo2 của cả 70 tổ hợp 4 frame
$IV2_PY experiments/fs/retrieval_fs.py label
```

```bash
# 2b. Nhãn cho bộ chọn generation: Qwen2.5-VL-3B trả lời với 12 tổ hợp 32 frame mỗi câu
$VLLM_PY experiments/fs/gen_labels.py
```

```bash
# 3. Training hai bộ chọn (CPU là đủ) và chọn frame cho tập test
CUDA_VISIBLE_DEVICES="" $VIDEORAG_PY experiments/fs/train_selectors.py retrieval
CUDA_VISIBLE_DEVICES="" $VIDEORAG_PY experiments/fs/train_selectors.py generation
```

Output của bước 3:
- Trọng số: `experiments/fs/ret_selector.pt`, `gen_selector.pt`.
- Frame đã chọn: `sel_retrieval.json`, `sel_generation.json`.
- Độ chính xác trên tập kiểm định được in ra màn hình. Lần chạy của nhóm: bộ chọn retrieval đạt 0.80; bộ chọn generation chỉ khoảng 0.51, tức không học được.

Các tham số `--epochs`, `--lr`, `--hidden` của `train_selectors.py` có thể chỉnh. Để trống thì dùng giá trị mặc định đã chọn sẵn.

### 5. Chạy thực nghiệm

Mỗi bước (stage) chỉ cần output của các bước trước nó. Có thể chạy từng bước:

```bash
experiments/run_all.sh retrieval gen internvl random fs eval
```

Hoặc chạy toàn bộ, kể cả chuẩn bị dữ liệu:

```bash
experiments/run_all.sh all
```

| Stage | Việc |
|---|---|
| `retrieval` | Trích feature InternVideo2, tính R@1/5/10, quét α từ 0 đến 1 |
| `gen` | Qwen2.5-VL-3B × 6 method (Naive, TextVideoRAG, VideoRAG-V/VT, Oracle-V/VT) × 2 dataset, chạy batch bằng vLLM |
| `internvl` | Giống `gen`, với InternVL2.5-8B |
| `random` | Ablation: thay video retrieve được bằng một video ngẫu nhiên (paper Table 7) |
| `fs` | Training và đánh giá bộ chọn frame (mục 4) |
| `eval` | ROUGE-L / BLEU-4 / BERTScore cạnh số của paper, và khoảng tin cậy bootstrap → `experiments/results/generation/table.md` |

Lưu ý khi chạy:
- **Log:** nằm ở `experiments/logs/<stage>.log`.
- **Kết quả:** nằm ở `experiments/results/`. Kết quả của lần chạy gốc đã có sẵn trong repo, nên có thể chạy riêng bước `eval` mà không cần GPU.
- **Không ghi đè:** generation bỏ qua mọi file kết quả đã tồn tại. Muốn chạy lại một method thì xoá file của nó.
- **Chạy thử nhanh:** chỉ lấy vài câu.
  ```bash
  source experiments/env.sh
  ```
  ```bash
  $VLLM_PY experiments/gen_vllm.py --dataset wikihow --methods VideoRAG-V --limit 4
  ```

### 6. Chạy demo

Demo gồm ba tiến trình: encoder câu hỏi InternVideo2, server vLLM chạy Qwen2.5-VL-3B, và web app FastAPI. Gradio là tuỳ chọn thêm. Tất cả được bật và tắt cùng nhau bằng `webdemo/run_demo.sh`.

**Bước 1: tạo index video (một lần).** Bước này cần video đã tải ở mục 3. Nếu đã chạy stage `retrieval` thì feature được dùng lại; video nào chưa có feature thì được trích thêm.

```bash
source experiments/env.sh
```

```bash
$IV2_PY webdemo/build_index.py
```

**Bước 2: bật demo trên máy.** vLLM cần khoảng 2–6 phút để khởi động. Khi script in `Demo running`, mở http://localhost:7860.

```bash
webdemo/run_demo.sh
```

Trên giao diện có thể:
- Nhập câu hỏi tiếng Anh dạng how-to, hoặc bấm một câu ví dụ.
- Chọn method VideoRAG-VT, VideoRAG-V hoặc Naïve, và chỉnh α.
- Xem video được retrieve, 32 frame đưa vào LVLM, transcript, top-5 video và câu trả lời stream theo thời gian thực.
- So sánh với câu trả lời Naïve.

**Bước 3 (tuỳ chọn): mở cho người khác dùng.**

- **Trong mạng nội bộ:** người khác vào `http://<IP-server>:7860`. Demo không có đăng nhập.
  ```bash
  HOST=0.0.0.0 webdemo/run_demo.sh
  ```
- **Từ máy cá nhân qua SSH tunnel:** mở tunnel rồi vào http://localhost:7860.
  ```bash
  ssh -L 7860:localhost:7860 <user>@<server>
  ```

### 7. Web demo qua internet (Gradio)

Lệnh dưới bật thêm giao diện Gradio ở http://localhost:7861 và tạo một link public:

```bash
GRADIO=1 webdemo/run_demo.sh
```

- Script in ra link `https://<id>.gradio.live`. Ai có link cũng dùng được từ bất kỳ đâu.
- Link đổi sau mỗi lần khởi động lại và hết hạn sau tối đa 1 tuần.
- Lưu lượng đi qua server tunnel của Gradio.
- Gradio không nạp thêm model: nó gọi lại web app ở cổng 7860.
- Thêm `GRADIO_SHARE=0` nếu chỉ muốn Gradio chạy trên máy, không tạo link public.

**Tắt demo:** nhấn Ctrl+C trong terminal đang chạy `run_demo.sh`; script tắt mọi tiến trình nó đã bật. Nếu demo chạy nền thì dùng lệnh:

```bash
pkill -f webdemo/run_demo.sh
```

**Gọi demo bằng API**, không cần giao diện. Kết quả trả về dạng stream (Server-Sent Events):

```bash
curl -sN http://localhost:7860/api/ask -H 'Content-Type: application/json' -d '{"query": "How to make vegan pancakes", "method": "VideoRAG-VT", "compare_naive": false}'
```

Các biến môi trường của `run_demo.sh`:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `HOST` | `localhost` | Địa chỉ lắng nghe |
| `PORT` | `7860` | Cổng web app |
| `GPU_MEM` | `0.3` | Tỉ lệ GPU cấp cho vLLM |
| `GRADIO` | `0` | Đặt `1` để bật Gradio |
| `GRADIO_SHARE` | `1` | Đặt `0` để không tạo link public |
| `WAIT_SECS` | `900` | Thời gian chờ tối đa để mỗi thành phần khởi động |

Danh sách đầy đủ biến môi trường, API và các lỗi thường gặp xem [`webdemo/README.md`](webdemo/README.md).

## 📜 Citation

If you find this work useful, please cite our paper:

```bibtex
@article{jeong2025videorag,
  title={VideoRAG: Retrieval-Augmented Generation over Video Corpus},
  author={Jeong, Soyeong and Kim, Kangsan and Baek, Jinheon and Hwang, Sung Ju},
  journal={arXiv preprint arXiv:2501.05874},
  year={2025}
}
```
