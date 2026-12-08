"""Paired bootstrap of the ROUGE-L difference between two generation runs.

Both runs answer the same queries, so the per-query difference (B - A) is resampled
(10,000 resamples, numpy seed 0) and the 2.5 / 97.5 percentiles give the 95% CI.
Used for the ablations in RESULTS.md: random vs retrieved video, frame selection vs
uniform frames, and the explicit-frames control run.

Run inside the videorag env from the repo root, e.g.
  python experiments/bootstrap_ci.py Qwen2.5-VL-3B-Instruct Qwen2.5-VL-3B-Instruct_random
  python experiments/bootstrap_ci.py Qwen2.5-VL-3B-Instruct Qwen2.5-VL-3B-Instruct_fs \
      --methods VideoRAG-V VideoRAG-VT Oracle-V Oracle-VT
"""
import argparse
import json
import os

import numpy as np
from rouge_score import rouge_scorer

ROOT = 'experiments/results/generation'


def rouge_l(res, keys, scorer):
    return np.array([scorer.score(res[k]['gt'], res[k]['pred'])['rougeL'].fmeasure for k in keys]) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a', help='result directory name (baseline), e.g. Qwen2.5-VL-3B-Instruct')
    ap.add_argument('run_b', help='result directory name (compared run)')
    ap.add_argument('--methods', nargs='+', default=['VideoRAG-V', 'VideoRAG-VT'])
    ap.add_argument('--datasets', nargs='+', default=['synthetic', 'wikihow'])
    ap.add_argument('--n_boot', type=int, default=10000)
    args = ap.parse_args()
    sc = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    for ds in args.datasets:
        for m in args.methods:
            fa, fb = f'{ROOT}/{ds}/{args.run_a}/{m}.json', f'{ROOT}/{ds}/{args.run_b}/{m}.json'
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            a, b = json.load(open(fa)), json.load(open(fb))
            ks = sorted(set(a) & set(b))
            ra, rb = rouge_l(a, ks, sc), rouge_l(b, ks, sc)
            d = rb - ra
            rng = np.random.default_rng(0)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(args.n_boot)]
            print(f'{ds:9s} {m:11s} n={len(ks)}  A {ra.mean():.2f}  B {rb.mean():.2f}  B-A {d.mean():+.2f} '
                  f'CI95 [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]')


if __name__ == '__main__':
    main()
