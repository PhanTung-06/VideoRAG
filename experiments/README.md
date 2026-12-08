# Thực nghiệm VideoRAG quy mô nhỏ

Thư mục này tái hiện paper *VideoRAG: Retrieval-Augmented Generation over Video Corpus* (arXiv 2501.05874) ở quy mô nhỏ. Thực nghiệm dùng lại code của repo (`retrieval/`, `generation/`) ở những chỗ có thể, và bổ sung những phần repo còn thiếu.

- **Kết quả và nhận xét:** [`RESULTS.md`](RESULTS.md).
- **Bản tổng hợp để làm slide** (khác paper ở đâu, kết quả ra sao, giải thích từng con số): [`slides/ket_qua_thuc_nghiem.md`](slides/ket_qua_thuc_nghiem.md).
- **Web demo** dùng cùng pipeline: [`../webdemo/README.md`](../webdemo/README.md).

## Pipeline

```
Query ──► InternVideo2 ──► score = α·sim(q, Text) + (1−α)·sim(q, Visual)  (α = 0.5) ──► top-1 video
                                                                                         │
             32 frame (1 fps, ≤224²) [+ transcript] + query ──► Qwen2.5-VL-3B / InternVL2.5-8B ──► câu trả lời
                                                                                         │
                                                        ROUGE-L / BLEU-4 / BERTScore (generation/evaluation.py)
```

Có 6 method. Prompt của 5 method lấy nguyên từ `generation/utils/prompt.py`.

| Method | Đưa vào LVLM |
|---|---|
| Naive | Chỉ câu hỏi |
| TextVideoRAG | Transcript của video retrieve được. Repo chưa có method này nên thực nghiệm tự thêm, prompt `"{scripts}\nExplain {query}."` |
| VideoRAG-V | Frame của video retrieve được |
| VideoRAG-VT | Frame và transcript của video retrieve được |
| Oracle-V / Oracle-VT | Như trên, nhưng dùng gold video (`videos[0]`) thay cho video retrieve được |

## Khác paper ở đâu (tóm tắt)

| | Paper | Thực nghiệm này |
|---|---|---|
| Câu hỏi | WikiHowQA 534 câu, Synthetic QA 534 câu | WikiHowQA: 150 câu chọn ngẫu nhiên (seed 0), còn 142 câu tải được gold video. Synthetic: 513/534 câu |
| Corpus retrieval | Khoảng 8.6k video HowTo100M | Synthetic: 171 video. WikiHowQA: 425 video (3 video liên quan đầu tiên của mỗi câu) |
| Feature text | Không nói rõ | Transcript chia thành cửa sổ ~38 token rồi lấy trung bình, vì text encoder cắt ở 40 token |
| LVLM | Nhiều model | Qwen2.5-VL-3B (chính) và InternVL2.5-8B. Cả hai đều có trong Table 1 của paper |
| Chạy generation | HF, từng mẫu | vLLM chạy batch, cùng cấu hình frame/pixel/greedy |
| Frame selection | Có, nhưng không phát hành code | Tự cài lại theo mô tả của paper (`fs/`), xem bên dưới |
| Metric | R-L, B-4, BERTScore, G-Eval | R-L, B-4, BERTScore. Không dùng G-Eval |

## Cấu trúc thư mục

```
experiments/
├── README.md                 (file này)
├── RESULTS.md                bảng kết quả và nhận xét
├── env.sh                    đường dẫn các Python env (sourced bởi mọi script .sh)
├── env.local.sh.example      mẫu cấu hình riêng cho từng máy; chép thành env.local.sh (không commit)
├── run_all.sh                chạy lại toàn bộ, chia thành từng bước (stage)
│
├── make_subsets.py           tạo tập câu hỏi con và danh sách video cần tải → data/
├── download_videos.sh        tải video YouTube (yt-dlp) → datasets/videos/
├── retrieval_iv2.py          InternVideo2: trích feature, R@k, quét α, query2videos_*.json
├── gen_vllm.py               sinh câu trả lời cho 6 method (Qwen2.5-VL / InternVL2.5, vLLM)
├── make_random_retrieval.py  ablation: thay video retrieve được bằng một video ngẫu nhiên
├── evaluate_all.py           tính ROUGE-L / BLEU-4 / BERTScore, in bảng cạnh số của paper
├── bootstrap_ci.py           khoảng tin cậy 95% (paired bootstrap) cho hiệu ROUGE-L giữa 2 run
│
├── fs/                       frame selection có huấn luyện (paper mục 2.3, Phụ lục A.3)
│   ├── candidates.py         frame 1 fps → CLIP → k-means: 8 và 64 frame ứng viên mỗi video
│   ├── retrieval_fs.py       nhãn cho bộ chọn retrieval; trích lại feature với frame đã chọn
│   ├── gen_labels.py         nhãn cho bộ chọn generation (Qwen2.5-VL-3B trả lời 12 tổ hợp frame)
│   ├── train_selectors.py    huấn luyện 2 bộ chọn MLP, rồi chọn frame cho tập test
│   └── cands/, labels_*.json, sel_*.json, *_selector.pt   (output)
│
├── data/                     tập câu hỏi con và danh sách video
├── results/
│   ├── retrieval/<dataset>/  features.pkl, report*.json, query2videos_*.json
│   └── generation/<dataset>/<run>/<method>.json, scores.json, table.md
├── logs/                     log của từng lần chạy; dl_err_<id>.txt = video tải lỗi
└── slides/                   tài liệu và script dựng slide báo cáo (không thuộc pipeline)
```

## Môi trường

Có ba conda env, cùng một env tuỳ chọn cho Gradio. Mặc định, [`env.sh`](env.sh) tìm các env theo tên trong thư mục `envs` của conda.

Nếu env nằm chỗ khác hoặc mang tên khác, chép `env.local.sh.example` thành `env.local.sh` rồi sửa đường dẫn. File này đã nằm trong `.gitignore`. Cũng có thể đặt các biến này trực tiếp trên shell.

| Env | Dùng cho | Ghi chú |
|---|---|---|
| `videorag` | `evaluate_all.py`, `bootstrap_ci.py`, `fs/candidates.py`, `fs/train_selectors.py`, yt-dlp | transformers 4.51, CLIP, rouge-score, bert-score |
| `videorag_iv2` | `retrieval_iv2.py`, `fs/retrieval_fs.py` | InternVideo2, transformers 4.28. Không có flash-attn, nên code đăng ký module giả (`stub_flash_attn`) |
| `vllm` (biến `VLLM_ENV`) | `gen_vllm.py`, `fs/gen_labels.py` | vLLM 0.19.1. Cần `LD_LIBRARY_PATH=$ENV/lib`, đã đặt sẵn trong `env.sh` |

Các file khác cần có:
- **Checkpoint retrieval:** `checkpoints/InternVideo2-stage2_1b-224p-f4.pt`. Đây là checkpoint gated trên Hugging Face, cần token và phải bấm chấp nhận license.
- **Model sinh:** Qwen2.5-VL-3B-Instruct và InternVL2.5-8B, tự tải từ Hugging Face khi chạy lần đầu.
- **InternVL2.5:** cần sentencepiece 0.2.0, vì bản 0.2.2 báo lỗi "piece must not include null character". Cài bản 0.2.0 vào một thư mục riêng bằng `pip install --target <thư mục> sentencepiece==0.2.0`, rồi khai báo thư mục đó trong biến `SPM020_PATH` (đặt trong `env.local.sh`). Bước `internvl` sẽ tự thêm nó vào `PYTHONPATH`.
- **Transcript:** đã có sẵn trong `datasets/scripts/{original,asr}/`, không cần chạy Whisper.

## Chạy lại

Mọi lệnh chạy từ thư mục gốc của repo. Có thể chạy một bước, nhiều bước, hoặc tất cả:

```bash
experiments/run_all.sh data download retrieval gen internvl random fs eval
```

```bash
experiments/run_all.sh all
```

Log của mỗi bước nằm ở `experiments/logs/<stage>.log`.

| Stage | Làm gì | Output |
|---|---|---|
| `data` | Lấy 150 câu WikiHowQA làm tập test (seed 0); 384 câu còn lại dùng để train frame selection. Ghi danh sách video cần tải | `data/*.json`, `data/videos_*.txt` |
| `download` | Tải video ≤360p, chỉ hình, không tiếng. Khoảng 5–10 giây mỗi video. Video đã bị xoá khỏi YouTube thì báo FAIL và bỏ qua | `datasets/videos/<id>.mp4` (957 video, ~14 GB) |
| `retrieval` | Trích feature (`extract`, `extract_chunks`), tính R@1/5/10, quét α từ 0 đến 1 | `results/retrieval/<ds>/` |
| `gen` | Chạy Qwen2.5-VL-3B cho 6 method × 2 dataset | `results/generation/<ds>/Qwen2.5-VL-3B-Instruct/` |
| `internvl` | Chạy InternVL2.5-8B cho 6 method × 2 dataset | `results/generation/<ds>/InternVL2_5-8B/` |
| `random` | Ablation tương ứng Table 7 của paper: thay video retrieve được bằng một video ngẫu nhiên | `…/Qwen2.5-VL-3B-Instruct_random/` |
| `fs` | Frame selection: tạo ứng viên, gán nhãn, huấn luyện, chọn frame, chạy retrieval và generation | `fs/`, `…_fs/`, `…_fsret/`, `…_uniformnp/` |
| `eval` | Tính bảng metric và CI bootstrap | `results/generation/table.md` |

**Lưu ý khi chạy:**
- **Không ghi đè kết quả cũ.** `gen_vllm.py` bỏ qua mọi `<method>.json` đã tồn tại. Muốn chạy lại một method thì xoá file đó trước.
- **Chạy thử nhanh:** dùng `--limit N`, output ghi ra `<method>.limitN.json` để không lẫn với kết quả thật.
- **Cache metric:** `evaluate_all.py` lưu điểm vào `scores.json`, khoá theo đường dẫn và thời điểm sửa file. Vì vậy lần chạy sau chỉ chấm những file mới hoặc đã thay đổi. BERTScore chạy trên CPU cũng được.
- **GPU dùng chung:** mức GPU cấp cho vLLM được chỉnh bằng `--gpu_mem` (mặc định 0.35). Bước `internvl` dùng 0.42, bước `random` dùng 0.2.

Một vài lệnh lẻ hay dùng:

```bash
source experiments/env.sh
```

```bash
$VLLM_PY experiments/gen_vllm.py --dataset wikihow --methods VideoRAG-V --limit 4        # thử nhanh 4 câu
```

```bash
$IV2_PY experiments/retrieval_iv2.py eval --dataset synthetic --text_key script_chunk --alpha 0.7
```

```bash
$VIDEORAG_PY experiments/bootstrap_ci.py Qwen2.5-VL-3B-Instruct Qwen2.5-VL-3B-Instruct_random
```

## Định dạng file

- **`data/wikihow_sub150.json`, `data/wikihow_train384.json`:** cùng định dạng với `datasets/qa/wikihow.json`, gồm `qid`, `wikihow_query_text` (câu hỏi đưa vào LVLM), `howto100m_query_text` (câu dùng để retrieval), `answer_text` và `videos` (gold video là `videos[0]`).
- **`results/retrieval/<ds>/features.pkl`:**
  - `query`: `{qid: vector 512}`.
  - `video`, `script`, `script_chunk`: `{video_id: vector 512}`.
  - `video_fs`: feature trích từ frame do bộ chọn retrieval chọn.
- **`results/retrieval/<ds>/query2videos_<loại><hậu tố>.json`:** `{qid: [top-50 video_id]}`.
  - `<loại>` là `visual` (α = 0), `textual` (α = 1) hoặc `ensemble` (α = 0.5).
  - `<hậu tố>` là `_script_chunk` (dùng transcript chia đoạn), `_video_fs` (dùng frame đã chọn), hoặc rỗng (transcript nguyên, frame đều).
  - Generation dùng `query2videos_ensemble_script_chunk.json`.
- **`results/generation/<ds>/<run>/<method>.json`:** `{qid: {question, gt, pred, videos, n_prompt_tokens}}`. Tên `<run>` gồm tên model và một hậu tố:

  | Hậu tố | Nghĩa |
  |---|---|
  | (không có) | Run chính |
  | `_random` | Dùng video ngẫu nhiên thay cho video retrieve được |
  | `_fs` | Frame do bộ chọn generation chọn; VideoRAG-* còn dùng thêm retrieval với frame đã chọn |
  | `_fsret` | Chỉ retrieval dùng frame đã chọn; generation vẫn dùng frame đều |
  | `_uniformnp` | Frame đều nhưng đưa vào model thủ công. Đây là lượt đối chứng cho đường nạp frame |

## Frame selection (`fs/`)

Paper chỉ mô tả cách làm (mục 2.3, Phụ lục A.3) mà không phát hành code, nên thực nghiệm tự cài lại như sau:

1. **Ứng viên** (`candidates.py`): với mỗi video, lấy frame ở 1 fps, tính đặc trưng CLIP ViT-B/32, chạy k-means++ rồi giữ frame gần tâm cụm nhất. Mỗi video có 8 ứng viên cho bộ chọn retrieval và 64 ứng viên cho bộ chọn generation.
2. **Nhãn**, tạo trên 361 câu WikiHowQA nằm ngoài tập test:
   - Retrieval (`retrieval_fs.py label`): xét đủ C(8,4) = 70 tổ hợp 4 frame. Tổ hợp có độ giống InternVideo2 với câu hỏi thuộc top-3 thì gán True, bottom-3 thì gán False.
   - Generation (`gen_labels.py`): lấy 12 tổ hợp ngẫu nhiên, mỗi tổ hợp 32 trong 64 frame, cho Qwen2.5-VL-3B trả lời với từng tổ hợp. Tổ hợp có ROUGE-L thuộc top-3 thì gán True, bottom-3 thì gán False. Tổng cộng 4,332 lượt sinh. Paper dùng LLaVA-Video-7B và 40 tổ hợp.
3. **Huấn luyện** (`train_selectors.py`):
   - Hai bộ chọn đều là MLP 3 lớp trên đặc trưng CLIP.
   - Loss là cross-entropy theo cặp (tổ hợp tốt so với tổ hợp kém trong cùng một câu), không phải BCE trên từng tổ hợp như paper mô tả. Với BCE từng tổ hợp, độ chính xác đứng ở 0.50, vì các tổ hợp của cùng một câu gần như trùng nhau.
   - Kết quả trên tập kiểm định: bộ chọn retrieval đạt độ chính xác theo cặp 0.80; bộ chọn generation chỉ đạt khoảng 0.51, tức là không học được.
4. **Dùng:**
   - Bộ chọn retrieval chọn 4 frame cho mỗi video trong corpus. `retrieval_fs.py extract` trích lại feature với các frame đó, rồi `retrieval_iv2.py eval --video_key video_fs` tính R@k.
   - Bộ chọn generation chọn 32 frame cho mỗi cặp (câu hỏi, video). Sau đó chạy `gen_vllm.py --frames fs`.

Kết quả và phân tích nằm ở mục 4 của `RESULTS.md`.

## Một số chi tiết dễ vấp

- **Text encoder cắt ở 40 token.** Nếu encode nguyên transcript thì feature chỉ thấy phần đầu (R@1 textual trên Synthetic là 0.363). Vì vậy phải dùng `extract_chunks` và `--text_key script_chunk` (R@1 lên 0.515).
- **Frame đưa vào Qwen.** vLLM tự đọc file mp4 và lấy `min(32, ⌊thời lượng × 1 fps⌋)` frame chia đều. `gen_vllm.py --frames uniform` tái tạo đúng các frame này, dùng cùng cách decode tuần tự grab/retrieve. Lượt đối chứng `_uniformnp` cho số token đầu vào khớp 100%.
- **InternVL.** Model này không có video token trong vLLM, nên mỗi video được đưa vào dưới dạng 32 ảnh 448×448 kèm prefix `Frame{i}: <image>`, giống `generation/models/InternVL.py`.
- **Đường dẫn.** Phần lớn script dùng đường dẫn tương đối tính từ thư mục gốc repo, nên luôn chạy từ thư mục gốc. `run_all.sh` và `download_videos.sh` tự `cd` về đó.
