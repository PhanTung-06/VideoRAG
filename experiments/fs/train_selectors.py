"""Train the two frame selectors (paper Sec. 2.3 / App. A.3) and select frames.

retrieval  : f(4 frames) = 3-layer MLP over the concatenated CLIP features of the
             4 frames (query-agnostic). Labels: top-3 / bottom-3 of the 70
             combinations by InternVideo2 query similarity (labels_retrieval.json).
             Selection: best of the C(8,4) combinations of the 8 k-means candidates
             -> experiments/fs/sel_retrieval.json {video_id: [4 frame indices]}.
generation : f(frames, q) = mean_i MLP_v(CLIP(frame_i)) . MLP_q(CLIP(q)), both 3-layer.
             Labels: top-3 / bottom-3 of the K sampled 32-frame subsets by the
             ROUGE-L of Qwen2.5-VL-3B's answer (labels_generation.json).
             Selection: best of 40 random 32-subsets of the 64 candidates
             -> experiments/fs/sel_generation.json {"qid|video_id": [frame indices]}.
Both use pairwise cross-entropy (top vs bottom within a query, see fit()); 10% of training
queries are held out for validation.

Run inside the videorag env from the repo root:
  python experiments/fs/train_selectors.py retrieval
  python experiments/fs/train_selectors.py generation
"""
import argparse
import ast
import itertools
import json
import os
import pickle
import zlib

import numpy as np
import torch
import torch.nn as nn

FS = 'experiments/fs'
torch.manual_seed(0)


def cand(vid):
    """Candidate file of a video (candidates.py), or None."""
    p = f'{FS}/cands/{vid}.npz'
    return np.load(p) if os.path.exists(p) else None


def mlp(d_in, d_out, h=512):
    """3-layer MLP."""
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d_out))


def top_bottom(scores, n=3):
    """Indices of the n highest (label True) and n lowest (label False) scores."""
    order = np.argsort(scores)
    return list(order[::-1][:n]), list(order[:n])


def split(keys, frac=0.1):
    """Deterministic train / validation split of query ids (by CRC32 of the id)."""
    keys = sorted(keys, key=lambda k: zlib.crc32(k.encode()))
    n_val = max(1, int(len(keys) * frac))
    return keys[n_val:], keys[:n_val]


def fit(model, score, train, val, epochs, lr=1e-3):
    """Pairwise cross-entropy within a query: each example is (positive input, negative input),
    loss = BCE(sigmoid(f(pos) - f(neg)), 1). Per-example BCE (the paper's wording) cannot learn
    here: subsets of one query overlap heavily and every query has 3 positives and 3 negatives,
    so a constant prediction is already optimal (we observed 50% accuracy)."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    diff = lambda d: score([x[0] for x in d]) - score([x[1] for x in d])
    for ep in range(epochs):
        model.train()
        perm = np.random.default_rng(ep).permutation(len(train))
        for b in range(0, len(perm), 64):
            d = diff([train[i] for i in perm[b:b + 64]])
            loss = lossf(d, torch.ones_like(d))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        acc = lambda d: float((diff(d) > 0).float().mean()) if d else float('nan')
        return acc(train), acc(val)


# ------------------------------------------------------------------ retrieval
class RetSel(nn.Module):
    """Score of a 4-frame combination from its concatenated CLIP features (no query input)."""

    def __init__(self, h=512):
        super().__init__()
        self.f = mlp(4 * 512, 1, h)

    def forward(self, x):  # x: B,4,512
        return self.f(x.flatten(1)).squeeze(-1)


def retrieval(args):
    lab = json.load(open(f'{FS}/labels_retrieval.json'))
    tr_keys, va_keys = split(lab)

    def examples(keys):
        out = []
        for k in keys:
            c = cand(lab[k]['video'])
            F = c['feat'][c['c8']].astype(np.float32)
            top, bot = top_bottom(np.array(lab[k]['sim']))
            for i in top:
                for j in bot:
                    out.append((F[list(lab[k]['combos'][i])], F[list(lab[k]['combos'][j])]))
        return out

    tr, va = examples(tr_keys), examples(va_keys)
    model = RetSel(h=args.hidden or 512)
    score = lambda xs: model(torch.tensor(np.stack(xs)))
    acc_tr, acc_va = fit(model, score, tr, va, epochs=args.epochs or 30, lr=args.lr or 1e-3)
    print(f'retrieval selector: {len(tr_keys)} train / {len(va_keys)} val queries, acc train {acc_tr:.3f} val {acc_va:.3f}')

    # Held-out check: InternVideo2 query similarity of the selected combination vs. the average one.
    gain = []
    with torch.no_grad():
        for k in va_keys:
            c = cand(lab[k]['video'])
            F = c['feat'][c['c8']].astype(np.float32)
            s = model(torch.tensor(np.stack([F[list(cb)] for cb in lab[k]['combos']]))).numpy()
            sims = np.array(lab[k]['sim'])
            gain.append((sims[int(np.argmax(s))] - sims.mean(), sims.max() - sims.mean()))
    gain = np.array(gain)
    print(f'val: selected - mean sim {gain[:, 0].mean():+.4f} (oracle {gain[:, 1].mean():+.4f})')

    vids = set()
    for f in ['experiments/data/videos_all.txt']:
        vids |= {v.strip() for v in open(f) if v.strip()}
    sel = {}
    with torch.no_grad():
        for v in sorted(vids):
            c = cand(v)
            if c is None:
                continue
            idx = c['idx'][c['c8']]
            if len(idx) < 4:
                sel[v] = sorted((list(idx) * 4)[:4])
                continue
            F = c['feat'][c['c8']].astype(np.float32)
            combos = list(itertools.combinations(range(len(idx)), 4))
            s = model(torch.tensor(np.stack([F[list(cb)] for cb in combos]))).numpy()
            sel[v] = [int(idx[i]) for i in combos[int(np.argmax(s))]]
    json.dump(sel, open(f'{FS}/sel_retrieval.json', 'w'))
    torch.save(model.state_dict(), f'{FS}/ret_selector.pt')
    print('selected frames for', len(sel), 'videos')


# ------------------------------------------------------------------ generation
class GenSel(nn.Module):
    """Score of a frame subset for a query: mean of per-frame embeddings . query embedding."""

    def __init__(self, h=128):
        super().__init__()
        self.v, self.q = mlp(512, 512, h), mlp(512, 512, h)

    def forward(self, frames, q):  # frames: B,32,512 ; q: B,512
        return (self.v(frames).mean(1) * self.q(q)).sum(-1)


def rouge_l(gt, preds):
    """ROUGE-L F1 of each prediction against the reference answer."""
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return np.array([sc.score(gt, p)['rougeL'].fmeasure for p in preds])


def generation(args):
    lab = json.load(open(f'{FS}/labels_generation.json'))
    qfeat = pickle.load(open(f'{FS}/clip_text.pkl', 'rb'))
    for k in lab:
        lab[k]['rouge'] = rouge_l(lab[k]['gt'], lab[k]['preds'])
    tr_keys, va_keys = split(lab)

    def frame_feats(c, sub):
        pos = {int(i): p for p, i in enumerate(c['idx'])}
        return c['feat'][[pos[i] for i in sub]].astype(np.float32)

    def examples(keys):
        out = []
        for k in keys:
            c = cand(lab[k]['video'])
            q = qfeat[lab[k]['question']]
            top, bot = top_bottom(lab[k]['rouge'])
            for i in top:
                for j in bot:
                    out.append(((frame_feats(c, lab[k]['subsets'][i]), q), (frame_feats(c, lab[k]['subsets'][j]), q)))
        return out

    tr, va = examples(tr_keys), examples(va_keys)
    model = GenSel(h=args.hidden or 128)
    score = lambda xs: model(torch.tensor(np.stack([x[0] for x in xs])), torch.tensor(np.stack([x[1] for x in xs])))
    acc_tr, acc_va = fit(model, score, tr, va, epochs=args.epochs or 10, lr=args.lr or 1e-4)
    print(f'generation selector: {len(tr_keys)} train / {len(va_keys)} val queries, acc train {acc_tr:.3f} val {acc_va:.3f}')

    gain, spread = [], []
    with torch.no_grad():
        for k in va_keys:
            c = cand(lab[k]['video'])
            q = torch.tensor(qfeat[lab[k]['question']])[None]
            s = [float(model(torch.tensor(frame_feats(c, sub))[None], q)) for sub in lab[k]['subsets']]
            r = lab[k]['rouge']
            gain.append((r[int(np.argmax(s))] - r.mean(), r.max() - r.mean()))
            spread.append(r.max() - r.min())
    gain = np.array(gain)
    print(f'val ROUGE-L: selected - mean {100 * gain[:, 0].mean():+.2f} (oracle {100 * gain[:, 1].mean():+.2f}); '
          f'mean max-min spread over subsets {100 * np.mean(spread):.2f}')

    # Select frames for every (query, video) pair used at test time.
    pairs = set()
    for ds, qa in [('synthetic', 'datasets/qa/synthetic.json'), ('wikihow', 'experiments/data/wikihow_sub150.json')]:
        data = json.load(open(qa))
        q2v = {}
        for r in ['query2videos_ensemble_script_chunk.json', 'query2videos_ensemble_script_chunk_video_fs.json']:
            p = f'experiments/results/retrieval/{ds}/{r}'
            if os.path.exists(p):
                for q, v in json.load(open(p)).items():
                    q2v.setdefault(q, set()).add(v[0])
        for s in data:
            vids = s['videos'] if not isinstance(s['videos'], str) else ast.literal_eval(s['videos'])
            for v in {vids[0]['video_id']} | q2v.get(str(s['qid']), set()):
                pairs.add((str(s['qid']), v, s['wikihow_query_text']))
    sel = {}
    with torch.no_grad():
        for qid, v, qtext in sorted(pairs):
            c = cand(v)
            if c is None or len(c['idx']) <= 32:
                continue  # short video: all frames are used, nothing to select
            cidx = c['idx'][c['c64']]
            rng = np.random.default_rng(zlib.crc32(f'{qid}|{v}'.encode()))
            subs = [sorted(rng.choice(cidx, size=32, replace=False).tolist()) for _ in range(40)]
            F = torch.tensor(np.stack([frame_feats(c, sub) for sub in subs]))
            q = torch.tensor(qfeat[qtext])[None].expand(len(subs), -1)
            sel[f'{qid}|{v}'] = [int(i) for i in subs[int(torch.argmax(model(F, q)))]]
    json.dump(sel, open(f'{FS}/sel_generation.json', 'w'))
    torch.save(model.state_dict(), f'{FS}/gen_selector.pt')
    print('selected frames for', len(sel), 'query-video pairs (others are short videos)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['retrieval', 'generation'])
    # Defaults (None): retrieval 30 epochs / lr 1e-3 / hidden 512; generation 10 / 1e-4 / 128
    # (generation chosen by 5-fold CV; every setting stayed at ~0.51 pairwise accuracy).
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--hidden', type=int, default=None)
    args = ap.parse_args()
    {'retrieval': retrieval, 'generation': generation}[args.which](args)
