"""Ablation "random video instead of retrieved" (paper Table 7).

For every query, replace the retrieved video with one drawn uniformly from the same
retrieval corpus, never the gold video (random.Random(0), queries in sorted qid order).
Writes experiments/results/retrieval/<dataset>/query2videos_random.json, used by
  gen_vllm.py --methods VideoRAG-V VideoRAG-VT --tag_suffix _random --retrieval <that file>

Run from the repo root (any env with Python 3):
  python experiments/make_random_retrieval.py
"""
import argparse
import ast
import json
import random

QA = {'synthetic': 'datasets/qa/synthetic.json', 'wikihow': 'experiments/data/wikihow_sub150.json'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', default='experiments/results/retrieval')
    args = ap.parse_args()
    for ds, qa in QA.items():
        q2v = json.load(open(f'experiments/results/retrieval/{ds}/query2videos_ensemble_script_chunk.json'))
        corpus = sorted({v for vs in q2v.values() for v in vs})
        gold = {}
        for s in json.load(open(qa)):
            vids = s['videos'] if not isinstance(s['videos'], str) else ast.literal_eval(s['videos'])
            gold[str(s['qid'])] = vids[0]['video_id']
        rng = random.Random(0)
        out = {qid: [rng.choice([v for v in corpus if v != gold[qid]])] for qid in sorted(q2v)}
        json.dump(out, open(f'{args.out_dir}/{ds}/query2videos_random.json', 'w'))
        same = sum(out[k][0] == q2v[k][0] for k in q2v)
        print(f'{ds}: {len(out)} queries, random video == retrieved top-1 for {same}')


if __name__ == '__main__':
    main()
