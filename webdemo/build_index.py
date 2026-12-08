"""Build the video index of the web demo (run once, before run_demo.sh).

Index = every downloaded video in datasets/videos/ (Synthetic QA, WikiHowQA test and
train videos: 957). Each video keeps the two InternVideo2 features of the paper's
retrieval (Sec. 3.2), computed exactly as in the experiments (experiments/retrieval_iv2.py):
  - visual: 4 frames, middle of 4 equal segments          -> retrieval_iv2.video_feature
  - text:   transcript, mean of ~38-token chunk embeddings -> retrieval_iv2.transcript_feature
Features already extracted for the experiments (results/retrieval/*/features.pkl) are
reused; the model is only loaded if some video is missing.

Run inside the videorag_iv2 env from the repo root:
  python webdemo/build_index.py
Output:
  webdemo/index/corpus.npz  ids (N,), visual (N, 512), text (N, 512), float32, L2-normalised
  webdemo/index/meta.json   {video_id: {title, duration, has_transcript}}
"""
import ast
import json
import os
import pickle
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(REPO, 'experiments'))
import retrieval_iv2 as R  # noqa: E402

OUT = os.path.join(REPO, 'webdemo/index')
QA_FILES = ['datasets/qa/synthetic.json', 'experiments/data/wikihow_sub150.json',
            'experiments/data/wikihow_train384.json']


def video_titles():
    """Human-readable label per video: the HowTo100M query it was collected for."""
    titles = {}
    for f in QA_FILES:
        for s in json.load(open(os.path.join(REPO, f))):
            vids = s['videos'] if not isinstance(s['videos'], str) else ast.literal_eval(s['videos'])
            for v in vids:
                titles.setdefault(v['video_id'], s['howto100m_query_text'])
    return titles


def duration(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(n / fps) if fps > 0 else 0.0


def main():
    vids = sorted(f[:-4] for f in os.listdir(os.path.join(REPO, 'datasets/videos')) if f.endswith('.mp4'))

    # 1) Reuse the features of the experiments.
    visual, text = {}, {}
    for ds in ['synthetic', 'wikihow']:
        p = os.path.join(REPO, f'experiments/results/retrieval/{ds}/features.pkl')
        if os.path.exists(p):
            feats = pickle.load(open(p, 'rb'))
            visual.update(feats['video'])
            text.update(feats['script_chunk'])
    missing = [v for v in vids if v not in visual or v not in text]
    print(f'{len(vids)} videos, {len(vids) - len(missing)} with cached features, {len(missing)} to extract', flush=True)

    # 2) Extract the rest with the same functions.
    if missing:
        from tqdm import tqdm
        model = R.load_model()
        for v in tqdm(missing, desc='extract'):
            f = R.video_feature(model, os.path.join(REPO, f'datasets/videos/{v}.mp4'))
            if f is None:
                print('[WARN] unreadable', v)
                continue
            visual[v] = f
            text[v] = R.transcript_feature(model, R.read_script(v))

    # 3) Save the matrices and the metadata shown in the UI.
    ids = [v for v in vids if v in visual and v in text]
    titles = video_titles()
    meta = {v: {'title': titles.get(v, ''),
                'duration': round(duration(os.path.join(REPO, f'datasets/videos/{v}.mp4')), 1),
                'has_transcript': bool(R.read_script(v).strip())}
            for v in ids}
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, 'corpus.npz'), ids=np.array(ids),
             visual=np.stack([visual[v] for v in ids]).astype(np.float32),
             text=np.stack([text[v] for v in ids]).astype(np.float32))
    json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
    print(f'saved index: {len(ids)} videos -> {OUT}')


if __name__ == '__main__':
    main()
