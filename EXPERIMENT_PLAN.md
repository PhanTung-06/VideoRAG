# Kế hoạch thực nghiệm VideoRAG (arXiv 2501.05874), quy mô nhỏ

Mục tiêu: có bảng kết quả so sánh được với Table 1/Table 2 của paper trước tối 03/12.

## 1. Hiện trạng (đã kiểm tra 02/12)

| Hạng mục | Tình trạng |
|---|---|
| GPU | 1× A100 80GB dùng chung, đang còn trống ~38GB (có tiến trình vLLM khác chiếm 26GB) |
| QA data | `datasets/qa/wikihow.json` 534 câu (mỗi câu ~16 video HowTo100M, gold = `videos[0]`); `synthetic.json` 534 câu trên **chỉ 178 video** |
| Transcript | Có sẵn cho toàn bộ video cần dùng (`scripts/original` + `scripts/asr`), nên **không cần chạy Whisper** |
| Video | Chưa có. Tải YouTube bằng yt-dlp chạy được khi thêm `--js-runtimes node` (~5–10 giây/video ở 360p) |
| Model sinh | Đã có sẵn Qwen2.5-VL-7B trong `MLLM/hf_cache`. Paper dùng **Qwen2.5-VL-3B** (tải ~7GB, HF truy cập được) |
| Retriever | Checkpoint InternVideo2-Stage2_1B-224p-f4 là **gated**, cần HF token và bấm chấp nhận license |
| Env | `videorag` (transformers 4.51, qwen-vl-utils, metric) và `videorag_iv2` (InternVideo2). Không có flash-attn, nên phải đổi sang `sdpa`. `tfttcl-vllm` có vLLM 0.19 |

## 2. Phương án khuyến nghị

**Chạy đầy đủ Synthetic QA và lấy tập con WikiHowQA, sinh bằng Qwen2.5-VL-3B.**

1. **Synthetic QA, chạy đủ (534 câu, 178 video).** Corpus nhỏ sẵn nên chạy hết được, retrieval cũng chạy trên toàn corpus. Đây là bảng sát paper nhất.
2. **WikiHowQA, lấy tập con 150 câu (seed 0).** Corpus gồm 3 video liên quan đầu tiên của mỗi câu, khoảng 450 video (gold là `videos[0]`, các video còn lại là distractor khó). Câu nào gold video đã bị xoá khỏi YouTube thì bỏ.
3. **LVLM: Qwen2.5-VL-3B.** Paper có báo cáo model này nên so được số trực tiếp, và nó nhanh nhất. Chỉ dùng model này, không chạy thêm model khác.
4. **Sinh bằng vLLM (env `tfttcl-vllm`, batch, `gpu_memory_utilization≈0.35`).** Code HF gốc chạy từng mẫu với `max_new_tokens=1024`, ước tính mất khoảng 10 giây/mẫu. Với 6 method trên khoảng 680 câu, tổng cộng khoảng 4000 lượt sinh, tức hơn 11 giờ trên GPU dùng chung, quá sát deadline. vLLM chạy batch thì xong trong khoảng 1 giờ. Nếu vLLM lỗi thì quay về HF với `sdpa` và chạy batch.

### Method sẽ chạy (theo độ ưu tiên)

| Ưu tiên | Method | Ghi chú |
|---|---|---|
| P0 | Naive, VideoRAG-V, VideoRAG-VT, Oracle-V, Oracle-VT | Repo đã có prompt. k=1 video, 32 frame, 1 fps, 224² |
| P0 | TextVideoRAG (chỉ transcript, không có frame) | Repo chưa có. Chỉ cần thêm 1 prompt. Đây là baseline quan trọng để chứng minh visual giúp ích |
| P1 | Retrieval Visual / Textual / Ensemble, R@1/5/10, quét α ∈ {0…1} | Tái hiện Table 2 và Figure 4. Rẻ vì chỉ tính lại sau khi đã trích feature. Repo hiện chỉ có visual, cần thêm feature text của transcript |
| Bỏ | G-Eval | Đã bỏ khỏi phạm vi. Chỉ đánh giá bằng ROUGE-L / BLEU-4 / BERTScore |
| Bỏ | TextRAG BM25/DPR, TextImageRAG | Cần dựng index Wikipedia/ảnh, tốn công mà không phải đóng góp chính |
| Bỏ | Frame selection học được (MLP + k-means) | Repo chưa release, phải tự train scorer. Chỉ làm nếu dư thời gian |

## 3. Lịch chạy

| Thời gian | Việc |
|---|---|
| 02/12 chiều (khoảng 3 giờ) | Tải video ở background (178 + khoảng 450, 8 luồng). Tải Qwen2.5-VL-3B, InternVideo2, bert-large. Sửa code (sdpa, đường dẫn, TextVideoRAG, retrieval ensemble, runner vLLM). Smoke test 5 mẫu |
| 02/12 tối, chạy qua đêm | Trích feature InternVideo2 (4 frame/video, khoảng 1 giây/video). Chạy retrieval. Chạy sinh cho 2 dataset × 6 method |
| 03/12 sáng | Chấm ROUGE-L / BLEU-4 / BERTScore. Quét α |
| 03/12 chiều | Dự phòng, viết bảng so sánh với paper |

## 4. Kết quả mong đợi để đối chiếu (Qwen2.5-VL-3B, paper Table 1; ROUGE-L / BLEU-4 / BERTScore)

| Method | WikiHowQA | Synthetic |
|---|---|---|
| Naive | 17.96 / 2.077 / 84.97 | 15.05 / 2.729 / 86.13 |
| TextVideoRAG | 22.18 / 4.180 / 86.56 | 24.29 / 5.722 / 88.37 |
| VideoRAG-V | 23.24 / 3.963 / 87.13 | 26.28 / 5.998 / 88.97 |
| VideoRAG-VT | 23.22 / 4.531 / 87.00 | 27.54 / 7.279 / 89.11 |
| Oracle-VT | 24.37 / 4.811 / 87.43 | 29.76 / 7.721 / 89.56 |

Retrieval (Table 2, R@1/5/10): Visual 0.054/0.193/0.288, Textual 0.088/0.302/0.388, Ensemble 0.103/0.311/0.442.
Corpus của mình nhỏ hơn nên recall tuyệt đối sẽ cao hơn paper. Thứ cần kiểm chứng là thứ tự Ensemble > Textual > Visual.

## 5. Rủi ro

- **Video HowTo100M bị xoá hoặc private** (thường 15–30%): bỏ các câu đó và báo cáo số câu thực tế đã dùng.
- **YouTube chặn bot hoặc giới hạn tốc độ**: giảm số luồng, thêm `--sleep-interval`. Nếu cần thì dùng cookies của trình duyệt.
- **GPU dùng chung, VRAM dao động**: giới hạn bộ nhớ vLLM và chạy lần lượt từng job.
- **Không có HF token cho InternVideo2**: thay bằng retriever SigLIP/CLIP (frame) kết hợp text embedding (transcript). Khi đó ghi rõ là lệch so với paper.
