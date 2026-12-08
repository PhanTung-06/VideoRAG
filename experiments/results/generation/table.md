
### synthetic — InternVL2_5-8B

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| Naive | 513 | 11.77 | 2.288 | 84.95 | 12.60 / 2.381 / 85.12 |
| TextVideoRAG | 513 | 27.90 | 7.313 | 89.12 | 26.36 / 6.542 / 88.68 |
| VideoRAG-V | 513 | 34.23 | 9.999 | 90.40 | 33.68 / 9.454 / 90.29 |
| VideoRAG-VT | 513 | 32.32 | 9.649 | 89.82 | 32.90 / 9.572 / 90.14 |
| Oracle-V | 513 | 35.19 | 10.289 | 90.68 | 35.21 / 10.570 / 90.70 |
| Oracle-VT | 513 | 33.29 | 10.034 | 90.18 | 34.99 / 10.690 / 90.68 |

### synthetic — Qwen2.5-VL-3B-Instruct

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| Naive | 513 | 16.41 | 3.197 | 86.35 | 15.05 / 2.729 / 86.13 |
| TextVideoRAG | 513 | 23.46 | 5.415 | 88.19 | 24.29 / 5.722 / 88.37 |
| VideoRAG-V | 513 | 28.49 | 7.677 | 89.17 | 26.28 / 5.998 / 88.97 |
| VideoRAG-VT | 513 | 30.07 | 8.268 | 89.53 | 27.54 / 7.279 / 89.11 |
| Oracle-V | 513 | 29.19 | 8.165 | 89.34 | 26.82 / 6.683 / 88.96 |
| Oracle-VT | 513 | 31.38 | 8.806 | 89.76 | 29.76 / 7.721 / 89.56 |

### synthetic — Qwen2.5-VL-3B-Instruct_fs

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| VideoRAG-V | 513 | 28.60 | 7.636 | 89.14 | - |
| VideoRAG-VT | 513 | 30.18 | 8.281 | 89.54 | - |
| Oracle-V | 513 | 28.71 | 7.864 | 89.20 | - |
| Oracle-VT | 513 | 31.72 | 9.019 | 89.85 | - |

### synthetic — Qwen2.5-VL-3B-Instruct_fsret

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| VideoRAG-V | 513 | 28.54 | 7.635 | 89.22 | - |
| VideoRAG-VT | 513 | 30.21 | 8.372 | 89.50 | - |

### synthetic — Qwen2.5-VL-3B-Instruct_random

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| VideoRAG-V | 513 | 24.72 | 5.963 | 88.23 | - |
| VideoRAG-VT | 513 | 24.63 | 5.926 | 88.06 | - |

### synthetic — Qwen2.5-VL-3B-Instruct_uniformnp

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| Oracle-V | 513 | 29.11 | 8.072 | 89.35 | - |

### wikihow — InternVL2_5-8B

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| Naive | 142 | 16.67 | 1.866 | 84.47 | 16.54 / 1.859 / 84.30 |
| TextVideoRAG | 142 | 20.88 | 3.486 | 86.00 | 19.88 / 3.199 / 85.81 |
| VideoRAG-V | 142 | 22.72 | 3.978 | 86.80 | 25.11 / 4.243 / 88.15 |
| VideoRAG-VT | 142 | 20.74 | 3.669 | 85.95 | 23.75 / 4.271 / 87.42 |
| Oracle-V | 142 | 24.07 | 4.568 | 87.34 | 25.59 / 4.318 / 88.29 |
| Oracle-VT | 142 | 22.25 | 3.988 | 86.53 | 24.60 / 4.421 / 87.70 |

### wikihow — Qwen2.5-VL-3B-Instruct

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| Naive | 142 | 16.32 | 1.694 | 84.11 | 17.96 / 2.077 / 84.97 |
| TextVideoRAG | 142 | 21.44 | 4.067 | 86.19 | 22.18 / 4.180 / 86.56 |
| VideoRAG-V | 142 | 23.13 | 4.003 | 87.32 | 23.24 / 3.963 / 87.13 |
| VideoRAG-VT | 142 | 22.15 | 4.281 | 86.62 | 23.22 / 4.531 / 87.00 |
| Oracle-V | 142 | 24.81 | 4.429 | 87.91 | 21.53 / 3.156 / 86.05 |
| Oracle-VT | 142 | 24.15 | 4.617 | 87.29 | 24.37 / 4.811 / 87.43 |

### wikihow — Qwen2.5-VL-3B-Instruct_fs

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| VideoRAG-V | 142 | 23.11 | 3.922 | 87.27 | - |
| VideoRAG-VT | 142 | 21.85 | 4.047 | 86.57 | - |
| Oracle-V | 142 | 24.98 | 4.368 | 87.91 | - |
| Oracle-VT | 142 | 23.98 | 4.627 | 87.33 | - |

### wikihow — Qwen2.5-VL-3B-Instruct_fsret

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| VideoRAG-V | 142 | 22.68 | 3.767 | 87.21 | - |
| VideoRAG-VT | 142 | 22.17 | 4.175 | 86.65 | - |

### wikihow — Qwen2.5-VL-3B-Instruct_random

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| VideoRAG-V | 142 | 13.30 | 1.121 | 84.31 | - |
| VideoRAG-VT | 142 | 13.05 | 1.113 | 83.64 | - |

### wikihow — Qwen2.5-VL-3B-Instruct_uniformnp

| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |
|---|---|---|---|---|---|
| Oracle-V | 142 | 24.62 | 4.465 | 87.85 | - |
