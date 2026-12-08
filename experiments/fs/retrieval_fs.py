"""Frame selection for retrieval, InternVideo2 parts (run inside the videorag_iv2 env).

Step `label` (App. A.3): for each training (query, gold video) pair, embed every
4-frame combination of the 8 k-means candidates (C(8,4) = 70) with InternVideo2 and
store its similarity to the query. train_selectors.py labels the top-3 combinations
True and the bottom-3 False.

Step `extract`: re-encode each corpus video with the 4 frames chosen by the trained
selector (experiments/fs/sel_retrieval.json) and store them in features.pkl as
`video_fs`; then `retrieval_iv2.py eval --video_key video_fs` scores retrieval.

Run from the repo root:
  python experiments/fs/retrieval_fs.py label
  python experiments/fs/retrieval_fs.py extract --dataset synthetic   # after train_selectors.py retrieval

Output of `label`: experiments/fs/labels_retrieval.json
  {qid: {video, combos: [70 tuples of candidate positions], sim: [70 similarities]}}
"""
import argparse
import itertools
import json
import os
import pickle
import sys

import cv2
import numpy as np
import torch
from tqdm import tqdm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'experiments'))
from retrieval_iv2 import load_model  # noqa: E402

CANDS = os.path.join(REPO, 'experiments/fs/cands')


def read_bgr(path, indices):
    """Seek to each index (only 4-8 frames per video; decoding whole long videos
    sequentially took ~10 s per video)."""
    cap = cv2.VideoCapture(path)
    got = {}
    for i in sorted(set(int(i) for i in indices)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            got[i] = f
    cap.release()
    return got


def to_tensor(frames, normalize):
    """BGR frames -> normalised RGB tensor (T, C, 224, 224), as frames2tensor without the batch dim."""
    x = [normalize(cv2.resize(f[:, :, ::-1], (224, 224))) for f in frames]
    return torch.from_numpy(np.stack(x).transpose(0, 3, 1, 2)).float()  # T,C,H,W


@torch.no_grad()
def label(args):
    model = load_model(args.model_path)
    from demo.utils import normalize
    data = json.load(open(os.path.join(REPO, 'experiments/data/wikihow_train384.json')))
    out = {}
    for s in tqdm(data, desc='label'):
        vid = s['videos'][0]['video_id']
        cpath = f'{CANDS}/{vid}.npz'
        if not os.path.exists(cpath):
            continue
        c = np.load(cpath)
        cand = c['idx'][c['c8']]
        if len(cand) < 4:
            continue
        frames = read_bgr(os.path.join(REPO, f'datasets/videos/{vid}.mp4'), cand)
        if len(frames) < len(cand):
            continue
        # Retrieval query = howto100m_query_text, as in retrieval_iv2.py.
        q = model.get_txt_feat(s['howto100m_query_text'])
        combos = list(itertools.combinations(range(len(cand)), 4))
        T = {p: to_tensor([frames[cand[p]]], normalize)[0] for p in range(len(cand))}
        sims = []
        for b in range(0, len(combos), 35):
            batch = torch.stack([torch.stack([T[p] for p in cb]) for cb in combos[b:b + 35]]).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):  # fp32 took ~12 s per query on the shared GPU
                v = model.get_vid_feat(batch).squeeze(1).float()
            sims += (v @ q.T).squeeze(-1).float().cpu().tolist()
        out[str(s['qid'])] = {'video': vid, 'combos': combos, 'sim': sims}
    json.dump(out, open(os.path.join(REPO, 'experiments/fs/labels_retrieval.json'), 'w'))
    print('labelled', len(out))


@torch.no_grad()
def extract(args):
    model = load_model(args.model_path)
    from demo.utils import normalize
    sel = json.load(open(os.path.join(REPO, 'experiments/fs/sel_retrieval.json')))
    fpath = os.path.join(REPO, f'experiments/results/retrieval/{args.dataset}/features.pkl')
    feats = pickle.load(open(fpath, 'rb'))
    vf = {}
    for vid in tqdm(sorted(feats['video']), desc='video_fs'):
        idx = sel[vid]
        frames = read_bgr(os.path.join(REPO, f'datasets/videos/{vid}.mp4'), idx)
        fr = [frames[i] for i in idx if i in frames]
        if len(fr) < 4:  # very short video: repeat frames; unreadable: keep the uniform feature
            fr = (fr * 4)[:4] if fr else None
        if fr is None:
            vf[vid] = feats['video'][vid]
            continue
        x = to_tensor(fr, normalize).unsqueeze(0).cuda()
        vf[vid] = model.get_vid_feat(x).cpu().numpy().squeeze()
    feats['video_fs'] = vf
    pickle.dump(feats, open(fpath, 'wb'))
    print('saved video_fs', len(vf))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['label', 'extract'])
    ap.add_argument('--dataset', choices=['synthetic', 'wikihow'])
    ap.add_argument('--model_path', default=os.path.join(REPO, 'checkpoints/InternVideo2-stage2_1b-224p-f4.pt'))
    args = ap.parse_args()
    {'label': label, 'extract': extract}[args.step](args)
