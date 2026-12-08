"""Score every generation result and print markdown tables next to the paper's numbers.

For each experiments/results/generation/<dataset>/<run>/<method>.json, compute ROUGE-L,
BLEU-4 and BERTScore with the repo's generation/evaluation.py (the paper's metric code),
x100 to match the paper's units. Scores are cached in scores.json, keyed by file path and
modification time, so only new or changed result files are re-scored (BERTScore is slow).
Writes the tables to experiments/results/generation/table.md.

Run inside the videorag env from the repo root (CPU is enough):
  CUDA_VISIBLE_DEVICES="" python experiments/evaluate_all.py
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'generation'))
from evaluation import evaluate  # noqa: E402

ORDER = ['Naive', 'TextVideoRAG', 'VideoRAG-V', 'VideoRAG-VT', 'Oracle-V', 'Oracle-VT']

# Paper Table 1 (ROUGE-L / BLEU-4 / BERTScore), keyed by result directory name.
# Runs with a suffix (_fs, _random, ...) have no paper column.
PAPER = {
    'Qwen2.5-VL-3B-Instruct': {
        'wikihow': {
            'Naive': (17.96, 2.077, 84.97), 'TextVideoRAG': (22.18, 4.180, 86.56),
            'VideoRAG-V': (23.24, 3.963, 87.13), 'VideoRAG-VT': (23.22, 4.531, 87.00),
            'Oracle-V': (21.53, 3.156, 86.05), 'Oracle-VT': (24.37, 4.811, 87.43),
        },
        'synthetic': {
            'Naive': (15.05, 2.729, 86.13), 'TextVideoRAG': (24.29, 5.722, 88.37),
            'VideoRAG-V': (26.28, 5.998, 88.97), 'VideoRAG-VT': (27.54, 7.279, 89.11),
            'Oracle-V': (26.82, 6.683, 88.96), 'Oracle-VT': (29.76, 7.721, 89.56),
        },
    },
    'InternVL2_5-8B': {
        'wikihow': {
            'Naive': (16.54, 1.859, 84.30), 'TextVideoRAG': (19.88, 3.199, 85.81),
            'VideoRAG-V': (25.11, 4.243, 88.15), 'VideoRAG-VT': (23.75, 4.271, 87.42),
            'Oracle-V': (25.59, 4.318, 88.29), 'Oracle-VT': (24.60, 4.421, 87.70),
        },
        'synthetic': {
            'Naive': (12.60, 2.381, 85.12), 'TextVideoRAG': (26.36, 6.542, 88.68),
            'VideoRAG-V': (33.68, 9.454, 90.29), 'VideoRAG-VT': (32.90, 9.572, 90.14),
            'Oracle-V': (35.21, 10.57, 90.70), 'Oracle-VT': (34.99, 10.69, 90.68),
        },
    },
}


def main(root='experiments/results/generation'):
    cache_path = f'{root}/scores.json'
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    lines = []
    for ds in ['synthetic', 'wikihow']:
        for run_dir in sorted(glob.glob(f'{root}/{ds}/*')):
            run = os.path.basename(run_dir)
            lines += [f'\n### {ds} — {run}\n',
                      '| Method | n | ROUGE-L | BLEU-4 | BERTScore | Paper R-L / B-4 / BS |',
                      '|---|---|---|---|---|---|']
            for m in ORDER:
                f = f'{run_dir}/{m}.json'
                if not os.path.exists(f):
                    continue
                key = f'{f}:{os.path.getmtime(f)}'
                if key not in cache:
                    res = json.load(open(f))
                    sc = evaluate(res)  # {'ROUGE-L', 'BLEU-4', 'BERTScore'} in [0, 1]
                    sc['n'] = len(res)
                    cache[key] = sc
                    json.dump(cache, open(cache_path, 'w'), indent=2)  # save after each file
                sc = cache[key]
                p = PAPER.get(run, {}).get(ds, {}).get(m)
                paper = f'{p[0]:.2f} / {p[1]:.3f} / {p[2]:.2f}' if p else '-'
                lines.append(f"| {m} | {sc['n']} | {100*sc['ROUGE-L']:.2f} | {100*sc['BLEU-4']:.3f} | "
                             f"{100*sc['BERTScore']:.2f} | {paper} |")
    text = '\n'.join(lines)
    print(text)
    open(f'{root}/table.md', 'w').write(text + '\n')


if __name__ == '__main__':
    main()
