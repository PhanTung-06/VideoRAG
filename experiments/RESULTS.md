# VideoRAG, tái hiện quy mô nhỏ: kết quả (02/12/2026)

Paper: *VideoRAG: Retrieval-Augmented Generation over Video Corpus* (arXiv 2501.05874v3).
LVLM: **Qwen2.5-VL-3B-Instruct** và **InternVL2.5-8B**. Cả hai model đều có trong Table 1 của paper, nên so số trực tiếp được.

## 1. Thiết lập

| | Synthetic QA | WikiHowQA |
|---|---|---|
| Số câu hỏi | 513 / 534 (bỏ 21 câu có video gold không tải được) | 142 / 150. Tập con 150 câu lấy ngẫu nhiên với seed 0, trên tổng 534 câu |
| Corpus retrieval | 171 video (toàn bộ corpus synthetic, tải được 171/178) | 425 video: 3 video HowTo100M liên quan đầu tiên của mỗi câu, tải được 425/446 |
| Gold video | `videos[0]` | `videos[0]` |

- **Retrieval:** dùng InternVideo2-Stage2_1B-224p-f4 (checkpoint chính chủ).
  - Feature visual: 4 frame ở giữa 4 đoạn, giống `retrieval/interface.py`.
  - Feature textual: transcript được chia thành các cửa sổ khoảng 38 token, mã hoá từng cửa sổ bằng text encoder của InternVideo2 rồi lấy trung bình (tối đa 32 cửa sổ).
  - Điểm ensemble: `α·text + (1−α)·visual`, với **α = 0.5 cố định trước**, nằm trong khoảng 0.5–0.7 mà paper khuyến nghị.
- **Generation:** k = 1 video, greedy decoding, `max_new_tokens=1024`.
  - Prompt giống hệt `generation/utils/prompt.py`.
  - TextVideoRAG dùng prompt `"{scripts}\nExplain {query}."`.
  - Chạy bằng vLLM 0.19.1.
  - Qwen2.5-VL-3B: tối đa 32 frame ở 1 fps, ≤224² pixel mỗi frame (khoảng 900 token video).
  - InternVL2.5-8B: giống `generation/models/InternVL.py`. Lấy 32 frame chia đều theo thời lượng, mỗi frame 448×448 (1 tile, 256 token, tổng khoảng 8.2k token video), prompt `Frame{i}: <image>`, template `internvl2_5`.
- **Retrieval dùng chung cho cả hai model:** ensemble InternVideo2 với transcript chia đoạn.
- **Metric:** ROUGE-L, BLEU-4 và BERTScore (roberta-large), tính bằng `generation/evaluation.py`. Bảng nhân 100 để cùng đơn vị với paper.

## 2. Kết quả sinh câu trả lời (ROUGE-L / BLEU-4 / BERTScore)

### Qwen2.5-VL-3B, Synthetic QA (n = 513)

| Method | Ours R-L | Ours B-4 | Ours BS | Paper R-L / B-4 / BS |
|---|---|---|---|---|
| Naive | 16.41 | 3.197 | 86.35 | 15.05 / 2.729 / 86.13 |
| TextVideoRAG | 23.46 | 5.415 | 88.19 | 24.29 / 5.722 / 88.37 |
| VideoRAG-V | 28.49 | 7.677 | 89.17 | 26.28 / 5.998 / 88.97 |
| **VideoRAG-VT** | **30.07** | **8.268** | **89.53** | 27.54 / 7.279 / 89.11 |
| Oracle-V | 29.19 | 8.165 | 89.34 | 26.82 / 6.683 / 88.96 |
| Oracle-VT | 31.38 | 8.806 | 89.76 | 29.76 / 7.721 / 89.56 |

### Qwen2.5-VL-3B, WikiHowQA tập con (n = 142)

| Method | Ours R-L | Ours B-4 | Ours BS | Paper R-L / B-4 / BS |
|---|---|---|---|---|
| Naive | 16.32 | 1.694 | 84.11 | 17.96 / 2.077 / 84.97 |
| TextVideoRAG | 21.44 | 4.067 | 86.19 | 22.18 / 4.180 / 86.56 |
| **VideoRAG-V** | **23.13** | 4.003 | **87.32** | 23.24 / 3.963 / 87.13 |
| VideoRAG-VT | 22.15 | **4.281** | 86.62 | 23.22 / 4.531 / 87.00 |
| Oracle-V | 24.81 | 4.429 | 87.91 | 21.53 / 3.156 / 86.05 |
| Oracle-VT | 24.15 | 4.617 | 87.29 | 24.37 / 4.811 / 87.43 |

### InternVL2.5-8B, Synthetic QA (n = 513)

| Method | Ours R-L | Ours B-4 | Ours BS | Paper R-L / B-4 / BS |
|---|---|---|---|---|
| Naive | 11.77 | 2.288 | 84.95 | 12.60 / 2.381 / 85.12 |
| TextVideoRAG | 27.90 | 7.313 | 89.12 | 26.36 / 6.542 / 88.68 |
| **VideoRAG-V** | **34.23** | **9.999** | **90.40** | 33.68 / 9.454 / 90.29 |
| VideoRAG-VT | 32.32 | 9.649 | 89.82 | 32.90 / 9.572 / 90.14 |
| Oracle-V | 35.19 | 10.289 | 90.68 | 35.21 / 10.57 / 90.70 |
| Oracle-VT | 33.29 | 10.034 | 90.18 | 34.99 / 10.69 / 90.68 |

### InternVL2.5-8B, WikiHowQA tập con (n = 142)

| Method | Ours R-L | Ours B-4 | Ours BS | Paper R-L / B-4 / BS |
|---|---|---|---|---|
| Naive | 16.67 | 1.866 | 84.47 | 16.54 / 1.859 / 84.30 |
| TextVideoRAG | 20.88 | 3.486 | 86.00 | 19.88 / 3.199 / 85.81 |
| **VideoRAG-V** | **22.72** | **3.978** | **86.80** | 25.11 / 4.243 / 88.15 |
| VideoRAG-VT | 20.74 | 3.669 | 85.95 | 23.75 / 4.271 / 87.42 |
| Oracle-V | 24.07 | 4.568 | 87.34 | 25.59 / 4.318 / 88.29 |
| Oracle-VT | 22.25 | 3.988 | 86.53 | 24.60 / 4.421 / 87.70 |

## 3. Kết quả retrieval (R@1 / R@5 / R@10)

| Feature | Synthetic (171 video) | WikiHowQA (425 video) | Paper, Table 2 (corpus đầy đủ) |
|---|---|---|---|
| Visual | 0.483 / 0.789 / 0.848 | 0.289 / 0.620 / 0.690 | 0.054 / 0.193 / 0.288 |
| Textual (transcript chia đoạn) | 0.515 / 0.776 / 0.862 | 0.268 / 0.732 / 0.810 | 0.088 / 0.302 / 0.388 |
| **Ensemble (α = 0.5)** | **0.602 / 0.865 / 0.916** | **0.331 / 0.718 / 0.789** | 0.103 / 0.311 / 0.442 |
| *Textual, chỉ 40 token đầu* | *0.363 / 0.559 / 0.635* | *0.282 / 0.514 / 0.599* | |

Quét α trên R@1 (từ α = 0 đến 1):
- Synthetic: đỉnh ở α = 0.5 (0.602).
- WikiHowQA: đường khá phẳng trong khoảng 0.2–0.8, khoảng 0.33.

Điều này khớp với nhận xét của paper rằng α tối ưu nằm quanh 0.5–0.7.

Ở WikiHowQA, top-1 truy xuất đúng gold video ở 47/142 câu. Tuy vậy, 107/142 câu lấy được một trong 3 video liên quan đầu tiên của câu đó. Vì vậy VideoRAG-V vẫn gần với Oracle.

## 4. Chọn frame thích ứng (paper mục 2.3, Phụ lục A.3)

Các kết quả ở mục 2 và 3 dùng frame lấy đều. Paper đề xuất bộ chọn frame có huấn luyện, nhưng repo chưa có code phần này, nên mình tự cài lại theo mô tả của paper. Code nằm trong `experiments/fs/`. Phần này chỉ chạy với Qwen2.5-VL-3B.

### Cách làm

- **Dữ liệu huấn luyện:**
  - 384 câu WikiHowQA nằm ngoài tập test 150 câu, tải được gold video của 361 câu.
  - Synthetic không có tập train riêng, nên dùng luôn bộ chọn huấn luyện trên WikiHowQA.
- **Frame ứng viên** (`candidates.py`):
  - Lấy frame ở 1 fps, tính đặc trưng CLIP ViT-B/32.
  - Gom cụm bằng k-means++ và lấy frame gần tâm cụm nhất: 8 ứng viên cho bộ chọn truy hồi, 64 ứng viên cho bộ chọn sinh.
- **Bộ chọn truy hồi:**
  - Mô hình: MLP 3 lớp trên đặc trưng CLIP của 4 frame ghép lại. Bộ chọn này không dùng câu hỏi.
  - Nhãn: với mỗi cặp (câu hỏi, gold video), duyệt đủ C(8,4) = 70 tổ hợp 4 frame. Tổ hợp nào có độ giống InternVideo2 với câu hỏi nằm top-3 thì gán True, bottom-3 thì gán False.
  - Khi chạy thật: chọn tổ hợp có điểm cao nhất trong 70 tổ hợp, rồi trích lại đặc trưng video bằng InternVideo2.
- **Bộ chọn sinh:**
  - Mô hình: điểm = tích vô hướng giữa trung bình MLP_v(CLIP frame) và MLP_q(CLIP câu hỏi), mỗi MLP 3 lớp.
  - Nhãn: lấy ngẫu nhiên 12 tổ hợp 32/64 frame, cho **Qwen2.5-VL-3B** trả lời với từng tổ hợp. Tổ hợp có ROUGE-L thuộc top-3 thì gán True, bottom-3 thì gán False, tổng cộng 4,332 lượt sinh. Paper dùng LLaVA-Video-7B và 40 tổ hợp.
  - Khi chạy thật: chọn tổ hợp tốt nhất trong 40 tổ hợp ngẫu nhiên. Video ≤ 32 giây thì dùng toàn bộ frame.
- **Loss:**
  - Dùng cross-entropy theo cặp (tổ hợp tốt so với tổ hợp kém trong cùng một câu).
  - Không dùng BCE trên từng tổ hợp như paper mô tả, vì cách đó không học được: độ chính xác đúng 0.50. Lý do là các tổ hợp trong cùng một câu gần như trùng nhau, và mỗi câu có đúng 3 nhãn dương, 3 nhãn âm.
- **Kiểm tra cách đưa frame vào model:** chạy lại Oracle-V với đúng các frame đều như lần chạy chính, nhưng đưa frame vào thủ công thay vì để vLLM tự đọc file.
  - Số token đầu vào khớp 100%.
  - ROUGE-L lệch −0.07 [−0.57, +0.40] trên Synthetic và −0.19 [−0.64, +0.19] trên WikiHowQA.
  - Đây là mức nhiễu do vLLM xử lý theo batch.

### Độ chính xác của bộ chọn trên tập kiểm định (36 câu train để riêng)

| Bộ chọn | Độ chính xác theo cặp | Ghi chú |
|---|---|---|
| Truy hồi | **0.80** | Độ giống của tổ hợp được chọn cao hơn trung bình +0.0115 (tối đa có thể +0.0247) |
| Sinh | 0.45, khoảng 0.51 khi kiểm định chéo 5-fold | **Không học được.** Các tổ hợp của cùng một câu chênh nhau trung bình 12 điểm ROUGE-L, nhưng phần chênh này không đoán được từ đặc trưng CLIP |

### Kết quả truy hồi (R@1 / R@5 / R@10)

| Feature | Synthetic, frame đều | Synthetic, **chọn frame** | WikiHowQA, frame đều | WikiHowQA, **chọn frame** |
|---|---|---|---|---|
| Visual | .483 / .789 / .848 | **.561 / .836 / .899** | .289 / .620 / .690 | **.296 / .697 / .789** |
| Ensemble (α = 0.5) | .602 / .865 / .916 | **.641 / .867 / .926** | .331 / .718 / .789 | **.338 / .768 / .838** |

- Chiều tăng khớp Table 8 của paper: Visual R@1 từ .099 lên .118 khi dùng gom cụm cộng bộ chọn.
- Trên Synthetic, Visual R@1 tăng 7.8 điểm.
- Trên WikiHowQA, R@1 gần như giữ nguyên nhưng R@5 và R@10 tăng 5–10 điểm.

### Kết quả sinh câu trả lời, Qwen2.5-VL-3B (ROUGE-L / BLEU-4 / BERTScore)

| Method | Frame đều (mục 2) | Chỉ truy hồi có chọn frame | Truy hồi + sinh đều có chọn frame |
|---|---|---|---|
| **Synthetic** | | | |
| VideoRAG-V | 28.49 / 7.677 / 89.17 | 28.54 / 7.635 / 89.22 | 28.60 / 7.636 / 89.14 |
| VideoRAG-VT | 30.07 / 8.268 / 89.53 | 30.21 / 8.372 / 89.50 | 30.18 / 8.281 / 89.54 |
| Oracle-V | 29.19 / 8.165 / 89.34 | – | 28.71 / 7.864 / 89.20 |
| Oracle-VT | 31.38 / 8.806 / 89.76 | – | 31.72 / 9.019 / 89.85 |
| **WikiHowQA** | | | |
| VideoRAG-V | 23.13 / 4.003 / 87.32 | 22.68 / 3.767 / 87.21 | 23.11 / 3.922 / 87.27 |
| VideoRAG-VT | 22.15 / 4.281 / 86.62 | 22.17 / 4.175 / 86.65 | 21.85 / 4.047 / 86.57 |
| Oracle-V | 24.81 / 4.429 / 87.91 | – | 24.98 / 4.368 / 87.91 |
| Oracle-VT | 24.15 / 4.617 / 87.29 | – | 23.98 / 4.627 / 87.33 |

- So với frame đều, hiệu ROUGE-L nằm trong khoảng −0.48 đến +0.34 điểm. Mọi khoảng tin cậy 95% (paired bootstrap) đều chứa 0, và độ lớn tương đương mức nhiễu của lượt đối chứng.
- Truy hồi tốt hơn chỉ đổi video top-1 ở 23% số câu (Synthetic) và 43% (WikiHowQA). Tỉ lệ top-1 trúng gold chỉ tăng từ .602 lên .641 và từ .331 lên .338. Hơn nữa Oracle-V cũng chỉ cao hơn VideoRAG-V khoảng 0.7–1.7 ROUGE-L. Vì vậy cải thiện ở bước truy hồi gần như không còn thấy ở câu trả lời.

**Kết luận:**
- Phần chọn frame cho truy hồi tái hiện được: cải thiện rõ R@k, đúng chiều với paper.
- Phần chọn frame cho sinh không tái hiện được ở quy mô này, với Qwen-3B tạo nhãn và 361 câu train, nên không cải thiện câu trả lời.
- So với paper, cấu hình VideoRAG dùng frame đều ở mục 2 thiếu bộ chọn này, nhưng theo kết quả trên thì điều đó gần như không ảnh hưởng đến các con số sinh câu trả lời.

### Video ngẫu nhiên thay cho video truy hồi (paper Table 7)

Thay video top-1 bằng một video ngẫu nhiên trong corpus (seed 0, không bao giờ là gold video), frame đều, Qwen2.5-VL-3B. Retrieval file: `experiments/results/retrieval/<ds>/query2videos_random.json`, chạy bằng `experiments/run_all.sh random`, CI tính bằng `experiments/bootstrap_ci.py`.

| Method | Synthetic: truy hồi → ngẫu nhiên (ROUGE-L) | Hiệu [CI 95%] | WikiHowQA: truy hồi → ngẫu nhiên | Hiệu [CI 95%] |
|---|---|---|---|---|
| VideoRAG-V | 28.49 → 24.72 | −3.77 [−4.85, −2.72] | 23.13 → 13.30 | −9.83 [−11.37, −8.32] |
| VideoRAG-VT | 30.07 → 24.63 | −5.44 [−6.62, −4.28] | 22.15 → 13.05 | −9.10 [−10.52, −7.70] |

- Paper (Table 7, không ghi model): Retrieved 25.42 → Random 24.29, chỉ giảm khoảng 1 điểm. Ở đây giảm nhiều hơn hẳn, và CI không chứa 0.
- Với video ngẫu nhiên, Qwen thường trả lời rằng video không có thông tin cần thiết. Đếm theo mẫu câu: khoảng 46% câu Synthetic và 82% câu WikiHowQA, so với 8% và 13% khi dùng video truy hồi. Đây là số gần đúng.
- BLEU-4 / BERTScore khi dùng video ngẫu nhiên: Synthetic V 5.963 / 88.23, VT 5.926 / 88.06; WikiHowQA V 1.121 / 84.31, VT 1.113 / 83.64.

## 5. Nhận xét

1. **Các kết luận chính của paper tái hiện được.**
   - Ở cả hai dataset: VideoRAG > TextVideoRAG > Naive.
   - Video (frame) giúp nhiều hơn chỉ dùng transcript: +5.0 ROUGE-L trên Synthetic, +1.7 trên WikiHowQA.
   - Retrieval ensemble tốt hơn từng modality riêng lẻ.
2. **Số tuyệt đối sát paper**, thường lệch khoảng ±1–3 ROUGE-L.
   - Trên Synthetic, VideoRAG của mình cao hơn paper. Lý do có thể là corpus nhỏ (171 video) nên retrieval dễ hơn: R@1 đạt 0.60.
   - Oracle-V trên WikiHowQA cao hơn paper (24.8 so với 21.5). Điểm này có thể do khác tập con.
3. **VT so với V trên WikiHowQA:** thêm transcript làm BLEU tăng nhưng ROUGE-L và BERTScore giảm nhẹ. Paper (3B) có hiện tượng tương tự: VideoRAG-VT ≈ VideoRAG-V.
4. **InternVL2.5-8B tái hiện rất sát trên Synthetic.**
   - ROUGE-L lệch paper không quá 1.7 điểm ở mọi method.
   - Lặp lại đúng xu hướng riêng của model này trong paper: V > VT, nghĩa là thêm transcript làm điểm giảm nhẹ. Qwen-3B thì ngược lại, VT ≥ V.
   - Trên WikiHowQA, VideoRAG-V thấp hơn paper khoảng 2.4 ROUGE-L. Tuy vậy, thứ tự Naive < TextVideoRAG < VideoRAG-V < Oracle-V vẫn giữ nguyên.
   - Một lý do có thể: retrieval top-1 chỉ trúng gold ở 33% số câu. Ngoài ra n = 142 nên sai số khá lớn.
5. **Textual feature phải chia đoạn.** Text encoder của InternVideo2 cắt ở 40 token, nên nếu chỉ dùng phần đầu transcript thì textual retrieval yếu hơn visual. Đây là chi tiết paper không nêu rõ.
6. **Chọn frame:**
   - Chọn frame cho truy hồi giúp R@k tăng rõ, ví dụ Visual R@1 trên Synthetic tăng thêm 7.8 điểm.
   - Chọn frame cho sinh không học được ở quy mô này.
   - Kết quả sinh câu trả lời không đổi, chênh lệch nằm trong mức nhiễu. Xem mục 4.

## 6. Khác biệt so với paper và giới hạn

- Metric: chỉ dùng ROUGE-L, BLEU-4 và BERTScore. **Không dùng G-Eval** (đã bỏ khỏi phạm vi thực nghiệm).
- Quy mô nhỏ: WikiHowQA chỉ có 142 câu, nên mỗi số có sai số thống kê khoảng ±1 ROUGE-L. Corpus retrieval cũng nhỏ hơn nhiều, nên R@k **không so trực tiếp** được với Table 2.
- Model: không chạy thêm LLaVA-Video-7B (ngoài phạm vi; Qwen2.5-VL-3B là model chính).
- Chưa làm:
  - Baseline TextRAG (BM25/DPR) và TextImageRAG.
- InternVL2.5-8B cần sentencepiece 0.2.0. Bản 0.2.2 báo lỗi "piece must not include null character" với tokenizer InternLM2. Bản 0.2.0 được cài vào một thư mục riêng (biến `SPM020_PATH`) và nạp qua `PYTHONPATH` trong bước `internvl` của `experiments/run_all.sh`.
- Chọn cách chia đoạn transcript là quyết định sau khi đã thấy kết quả retrieval. α thì được giữ cố định ở 0.5 từ trước.

## 7. Chạy lại

Xem `experiments/README.md`. Toàn bộ các bước nằm trong `experiments/run_all.sh`, ví dụ:

```bash
experiments/run_all.sh data download retrieval gen internvl random fs eval   # hoặc: experiments/run_all.sh all
```

Slide báo cáo: `experiments/slides/VideoRAG_bao_cao_15phut.pptx` (slide 12–16 dựng lại bằng `experiments/slides/build.py`).

Output nằm trong `experiments/results/`, gồm `generation/<dataset>/<model>/<method>.json`, `retrieval/<dataset>/report*.json` và `generation/table.md`.
