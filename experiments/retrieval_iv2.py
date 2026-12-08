"""Video retrieval with InternVideo2 (paper Sec. 3.2, Table 2, Figure 4).

Every corpus video gets two features from InternVideo2-Stage2 1B (224p, 4 frames):
  * visual: 4 frames, one from the middle of each of 4 equal segments
            (same sampling as retrieval/models/InternVideo2/interface.py);
  * textual: the video transcript, embedded with InternVideo2's text encoder.
A query q is scored against video v as

    score(q, v) = alpha * sim(q, text_v) + (1 - alpha) * sim(q, visual_v)

and videos are ranked by that score (alpha = 0.5, fixed before looking at results).

Steps (run inside the videorag_iv2 env from the repo root):
  extract         query features (howto100m_query_text, as retrieval/models/InternVideo2/interface.py),
                  visual features and whole-transcript features   -> features.pkl
  extract_chunks  transcript feature = mean over ~38-token windows -> features.pkl['script_chunk']
                  The text encoder truncates at 40 tokens, so 'script' only sees the start
                  of the transcript; 'script_chunk' covers all of it (R@1 0.363 -> 0.515).
  eval            R@1/5/10 for visual, textual and ensemble, sweep alpha in 0..1,
                  write query2videos_<name><suffix>.json (ranked top-50) and report<suffix>.json.

Example:
  python experiments/retrieval_iv2.py extract        --dataset synthetic
  python experiments/retrieval_iv2.py extract_chunks --dataset synthetic
  python experiments/retrieval_iv2.py eval           --dataset synthetic --text_key script_chunk

Outputs go to experiments/results/retrieval/<dataset>/. webdemo/ reuses load_model(),
read_frames(), read_script(), video_feature() and transcript_feature() from this file.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
IV2 = os.path.join(REPO, 'retrieval/models/InternVideo2')
DEFAULT_CKPT = os.path.join(REPO, 'checkpoints/InternVideo2-stage2_1b-224p-f4.pt')

# dataset -> (QA file, list of corpus video ids). The corpus is what retrieval ranks.
DATASETS = {
    'synthetic': ('datasets/qa/synthetic.json', 'experiments/data/videos_synthetic.txt'),
    'wikihow': ('experiments/data/wikihow_sub150.json', 'experiments/data/videos_wikihow.txt'),
}

CHUNK_TOKENS = 38  # < max_txt_l = 40 of the text encoder, leaving room for special tokens
MAX_CHUNKS = 32    # long transcripts: keep 32 windows spread evenly over the whole text


# ----------------------------------------------------------------------------- data

def load(dataset):
    """QA samples and the corpus video ids whose mp4 was downloaded."""
    qa_path, vid_list = DATASETS[dataset]
    data = json.load(open(os.path.join(REPO, qa_path)))
    vids = [v.strip() for v in open(os.path.join(REPO, vid_list)) if v.strip()]
    vids = [v for v in vids if os.path.exists(os.path.join(REPO, f'datasets/videos/{v}.mp4'))]
    return data, vids


def read_script(vid):
    """Transcript of a video as one line: the original subtitles if any, else ASR."""
    for d in ['original', 'asr']:
        p = os.path.join(REPO, f'datasets/scripts/{d}/{vid}.txt')
        if os.path.exists(p):
            return ' '.join(x.strip() for x in open(p))
    return ''


def read_frames(path, fn=4):
    """fn BGR frames, each from the middle of one of fn equal segments of the video.
    Returns None if the video cannot be read; an unreadable frame repeats the previous one."""
    import cv2
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return None
    seg = max(total // fn, 1)
    idx = [min(i * seg + seg // 2, total - 1) for i in range(fn)]
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            if not frames:
                return None
            f = frames[-1]
        frames.append(f)  # BGR; frames2tensor converts to RGB
    cap.release()
    return frames


# ----------------------------------------------------------------------------- model

def stub_flash_attn():
    """InternVideo2 imports flash_attn at module level even though the stage-2 config
    disables it (use_flash_attn=False, fused ops off). flash_attn is not installed here,
    so register placeholder modules that only fail if actually called."""
    import types
    try:
        import flash_attn  # noqa: F401
        return
    except ImportError:
        pass

    def _unavailable(*a, **k):
        raise RuntimeError('flash_attn is stubbed; keep use_flash_attn/fused_* disabled')

    mods = {
        'flash_attn': {},
        'flash_attn.flash_attn_interface': {'flash_attn_varlen_qkvpacked_func': _unavailable},
        'flash_attn.bert_padding': {'unpad_input': _unavailable, 'pad_input': _unavailable},
        'flash_attn.modules': {},
        'flash_attn.modules.mlp': {'FusedMLP': _unavailable},
        'flash_attn.ops': {},
        'flash_attn.ops.rms_norm': {'DropoutAddRMSNorm': _unavailable},
    }
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m


def load_model(model_path=DEFAULT_CKPT):
    """InternVideo2-Stage2 1B on CUDA. Also puts InternVideo2's `demo` package on sys.path
    (callers import demo.utils.frames2tensor / normalize after this)."""
    os.chdir(REPO)  # InternVideo2 config paths are relative to the repo root
    sys.path.insert(0, IV2)
    stub_flash_attn()
    from demo.config import Config, eval_dict_leaf
    from demo.utils import setup_internvideo2

    config = eval_dict_leaf(Config.from_file(os.path.join(IV2, 'demo/internvideo2_stage2_config.py')))
    config.model.vision_encoder.pretrained = model_path
    config['pretrained_path'] = model_path
    model, _ = setup_internvideo2(config)
    return model.to('cuda')


def video_feature(model, path):
    """Visual feature of one video (4 frames), or None if it cannot be read."""
    import torch
    from demo.utils import frames2tensor
    frames = read_frames(path)
    if frames is None:
        return None
    with torch.no_grad():
        x = frames2tensor(frames, fnum=4, target_size=(224, 224), device='cuda')
        return model.get_vid_feat(x).cpu().numpy().squeeze()


def transcript_feature(model, text, chunk_tokens=CHUNK_TOKENS, max_chunks=MAX_CHUNKS):
    """Chunked transcript feature: split into consecutive ~38-token windows, embed each
    with the text encoder, average and L2-normalise."""
    import torch
    tok = model.tokenizer
    ids = tok(text, add_special_tokens=False)['input_ids']
    pieces = [tok.decode(ids[i:i + chunk_tokens]) for i in range(0, max(len(ids), 1), chunk_tokens)]
    if len(pieces) > max_chunks:  # spread the windows over the whole transcript
        pieces = [pieces[int(i)] for i in np.linspace(0, len(pieces) - 1, max_chunks)]
    with torch.no_grad():
        f = torch.cat([model.get_txt_feat(t) for t in pieces], 0).mean(0)
    return (f / f.norm()).cpu().numpy()


# ----------------------------------------------------------------------------- steps

def out_dir(dataset):
    d = os.path.join(REPO, f'experiments/results/retrieval/{dataset}')
    os.makedirs(d, exist_ok=True)
    return d


def extract(args):
    """features.pkl = {'query': {qid: f}, 'script': {vid: f}, 'video': {vid: f}}."""
    from tqdm import tqdm
    model = load_model(args.model_path)
    data, vids = load(args.dataset)
    qfeat = {s['qid']: model.get_txt_feat(s['howto100m_query_text']).cpu().numpy().squeeze()
             for s in tqdm(data, desc='query')}
    tfeat = {v: model.get_txt_feat(read_script(v)).cpu().numpy().squeeze() for v in tqdm(vids, desc='script')}
    vfeat = {}
    for v in tqdm(vids, desc='video'):
        f = video_feature(model, os.path.join(REPO, f'datasets/videos/{v}.mp4'))
        if f is None:
            print('[WARN] unreadable', v)
            continue
        vfeat[v] = f
    path = os.path.join(out_dir(args.dataset), 'features.pkl')
    pickle.dump({'query': qfeat, 'script': tfeat, 'video': vfeat}, open(path, 'wb'))
    print('saved', len(qfeat), len(tfeat), len(vfeat))


def extract_chunks(args):
    """Add features.pkl['script_chunk'] for every video that has a visual feature."""
    from tqdm import tqdm
    model = load_model(args.model_path)
    path = os.path.join(out_dir(args.dataset), 'features.pkl')
    feats = pickle.load(open(path, 'rb'))
    feats['script_chunk'] = {v: transcript_feature(model, read_script(v))
                             for v in tqdm(sorted(feats['video']), desc='script chunks')}
    pickle.dump(feats, open(path, 'wb'))
    print('saved script_chunk', len(feats['script_chunk']))


def recall_at(rank_ids, gold, ks=(1, 5, 10)):
    """Fraction of queries whose gold video is in the top-k of its ranking."""
    return {f'R@{k}': float(np.mean([g in r[:k] for r, g in zip(rank_ids, gold)])) for k in ks}


def evaluate(args):
    """Rank the corpus for every query whose gold video (videos[0]) is in the corpus.

    alpha = 0 -> 'visual', alpha = 1 -> 'textual', alpha = --alpha -> 'ensemble'; each
    writes query2videos_<name><suffix>.json {qid: [top-50 video ids]}. The suffix names
    the features used: '' (whole transcript, uniform frames), '_script_chunk', and
    '_video_fs' when --video_key video_fs (frames from the retrieval frame selector).
    """
    data, _ = load(args.dataset)
    d = out_dir(args.dataset)
    feats = pickle.load(open(os.path.join(d, 'features.pkl'), 'rb'))
    vk, tk = args.video_key, args.text_key
    vids = sorted(set(feats[vk]) & set(feats[tk]))
    data = [s for s in data if s['videos'][0]['video_id'] in feats[vk]]
    Q = np.stack([feats['query'][s['qid']] for s in data])
    V = np.stack([feats[vk][v] for v in vids])
    T = np.stack([feats[tk][v] for v in vids])
    gold = [s['videos'][0]['video_id'] for s in data]
    sv, st = Q @ V.T, Q @ T.T  # features are L2-normalised: dot product = cosine similarity

    suffix = ('' if tk == 'script' else '_' + tk) + ('' if vk == 'video' else '_' + vk)
    report = {'text_key': tk, 'n_queries': len(data), 'n_corpus': len(vids), 'alpha_sweep': {}}
    for a in np.round(np.arange(0, 1.01, 0.1), 1):
        score = a * st + (1 - a) * sv
        ranks = [[vids[i] for i in row] for row in np.argsort(-score, axis=1)[:, :50]]
        report['alpha_sweep'][str(a)] = recall_at(ranks, gold)
        name = {0.0: 'visual', 1.0: 'textual'}.get(float(a), 'ensemble' if float(a) == args.alpha else None)
        if name:
            report[name] = recall_at(ranks, gold)
            json.dump({s['qid']: r for s, r in zip(data, ranks)}, open(f'{d}/query2videos_{name}{suffix}.json', 'w'))
    report['ensemble_alpha'] = args.alpha
    json.dump(report, open(f'{d}/report{suffix}.json', 'w'), indent=2)
    print(json.dumps({k: report[k] for k in ['n_queries', 'n_corpus', 'visual', 'textual', 'ensemble']}, indent=2))
    print('alpha sweep R@1:', {a: r['R@1'] for a, r in report['alpha_sweep'].items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['extract', 'extract_chunks', 'eval'])
    ap.add_argument('--dataset', choices=list(DATASETS), required=True)
    ap.add_argument('--model_path', default=DEFAULT_CKPT)
    ap.add_argument('--alpha', type=float, default=0.5, help='weight of the textual score in the ensemble')
    ap.add_argument('--text_key', default='script', choices=['script', 'script_chunk'])
    ap.add_argument('--video_key', default='video', choices=['video', 'video_fs'],
                    help="'video': uniform 4 frames; 'video_fs': frames chosen by the retrieval "
                         "frame selector (experiments/fs/retrieval_fs.py extract)")
    args = ap.parse_args()
    {'extract': extract, 'extract_chunks': extract_chunks, 'eval': evaluate}[args.step](args)
