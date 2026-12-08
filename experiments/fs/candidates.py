"""Frame-selection step 1 (paper Sec. 2.3 / App. A.3): candidate frames per video.

For every video: sample frames at 1 fps, embed them with CLIP (ViT-B/32), and run
k-means++ to get representative candidates (the frame nearest each centroid):
  * 8 candidates  -> retrieval selector picks 4  (C(8,4) = 70 combinations)
  * 64 candidates -> generation selector picks 32
Videos with fewer 1-fps frames than k keep all of them as candidates.

Output: experiments/fs/cands/<video_id>.npz with
  idx   native frame indices of the 1-fps frames
  feat  L2-normalised CLIP image features of those frames (float16)
  c8, c64  positions (into idx) of the candidates, in temporal order
  fps, total, duration  video metadata (as read by OpenCV)
Also writes experiments/fs/clip_text.pkl: CLIP text features of every query.

Run inside the videorag env from the repo root (videos that already have an .npz are skipped;
--shard/--nshards split the work over parallel processes, shard 0 also does the text features):
  python experiments/fs/candidates.py experiments/data/videos_all.txt experiments/data/videos_wikihow_train.txt
"""
import argparse
import json
import os
import pickle

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans
from transformers import CLIPModel, CLIPProcessor

CLIP = 'openai/clip-vit-base-patch32'
OUT = 'experiments/fs/cands'
QA_FILES = ['datasets/qa/synthetic.json', 'experiments/data/wikihow_sub150.json',
            'experiments/data/wikihow_train384.json']


def video_meta(cap):
    """(number of frames, fps, duration in seconds) as OpenCV reads them."""
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    return total, fps, (total / fps if fps > 0 else 0.0)


def read_indices(path, indices):
    """Sequential grab/retrieve like vLLM's OpenCV loader, so frames are identical."""
    cap = cv2.VideoCapture(path)
    want = set(int(i) for i in indices)
    last = max(want)
    got = {}
    for i in range(last + 1):
        if not cap.grab():
            continue
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                got[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    cap.release()
    return got


def one_fps_indices(total, fps, duration):
    """One native frame index per second of video (the middle of each second)."""
    n = max(1, int(np.floor(duration)))
    return sorted({min(total - 1, int(round((t + 0.5) * fps))) for t in range(n)})


def kmeans_reps(feat, k, seed=0):
    """Positions of k representative frames: k-means++ on the CLIP features, then the frame
    closest to each centroid. Returned sorted, i.e. in temporal order."""
    if len(feat) <= k:
        return np.arange(len(feat))
    km = KMeans(n_clusters=k, init='k-means++', n_init=1, random_state=seed).fit(feat)
    reps = set()
    for c in range(k):
        members = np.where(km.labels_ == c)[0]
        d = np.linalg.norm(feat[members] - km.cluster_centers_[c], axis=1)
        reps.add(int(members[np.argmin(d)]))
    return np.array(sorted(reps))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('lists', nargs='+')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    model = CLIPModel.from_pretrained(CLIP, torch_dtype=torch.float16).cuda().eval()
    proc = CLIPProcessor.from_pretrained(CLIP, use_fast=True)

    # Query text features (wikihow_query_text, the question the LVLM answers); used by the
    # generation selector. Only shard 0 computes them, so parallel shards never race on the file.
    tpath = 'experiments/fs/clip_text.pkl'
    tfeat = pickle.load(open(tpath, 'rb')) if (args.shard == 0 and os.path.exists(tpath)) else {}
    for f in (QA_FILES if args.shard == 0 else []):
        for s in json.load(open(f)):
            key = s['wikihow_query_text']
            if key in tfeat:
                continue
            t = proc(text=[key], return_tensors='pt', truncation=True, max_length=77, padding=True).to('cuda')
            e = model.get_text_features(**t).float()
            tfeat[key] = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()[0]
    if args.shard == 0:
        pickle.dump(tfeat, open(tpath, 'wb'))
    print('text features', len(tfeat), flush=True)

    vids = []
    for lst in args.lists:
        vids += [v.strip() for v in open(lst) if v.strip()]
    vids = sorted(set(v for v in vids if os.path.exists(f'datasets/videos/{v}.mp4')))
    todo = [v for v in vids if not os.path.exists(f'{OUT}/{v}.npz')][args.shard::args.nshards]
    print(f'{len(vids)} videos, {len(todo)} to process', flush=True)
    for n, v in enumerate(todo):
        path = f'datasets/videos/{v}.mp4'
        cap = cv2.VideoCapture(path)
        total, fps, duration = video_meta(cap)
        cap.release()
        if total <= 0 or fps <= 0:
            print('[WARN] unreadable', v, flush=True)
            continue
        idx = one_fps_indices(total, fps, duration)
        frames = read_indices(path, idx)
        idx = [i for i in idx if i in frames]
        feats = []
        for b in range(0, len(idx), 128):
            px = proc(images=[frames[i] for i in idx[b:b + 128]], return_tensors='pt')['pixel_values']
            e = model.get_image_features(pixel_values=px.cuda().half()).float()
            feats.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
        feat = np.concatenate(feats)
        # c8 / c64 are positions into idx (and rows of feat), not native frame indices.
        np.savez(f'{OUT}/{v}.npz', idx=np.array(idx), feat=feat.astype(np.float16),
                 c8=kmeans_reps(feat, 8), c64=kmeans_reps(feat, 64),
                 fps=fps, total=total, duration=duration)
        if n % 50 == 0:
            print(f'[{n}/{len(todo)}] {v}: {len(idx)} frames', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
