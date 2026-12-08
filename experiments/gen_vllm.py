"""Answer generation for every VideoRAG method, batched with vLLM (paper Sec. 3, Table 1).

Same setting as the repo's generation/inference.py:
  * prompts from generation/utils/prompt.py; the query is wikihow_query_text, NFKC-normalised
    and lower-cased; k = 1 video per query; greedy decoding, max 1024 new tokens;
  * Qwen2.5-VL: <= 32 frames sampled uniformly at 1 fps, <= 224*224 pixels per frame;
  * InternVL2.5: 32 frames at 448x448 passed as images (see build_internvl_input).
The difference is speed: all queries of one method run as a single vLLM batch.

Methods (which video / transcript goes into the prompt):
  Naive         no video, no transcript
  TextVideoRAG  transcript of the retrieved video only (added here; not in the repo)
  VideoRAG-V    frames of the retrieved video
  VideoRAG-VT   frames + transcript of the retrieved video
  Oracle-V/VT   same, with the gold video (videos[0]) instead of the retrieved one

Frame input for Qwen (--frames):
  auto     vLLM reads the mp4 itself (main runs)
  uniform  the same frame indices vLLM would pick, decoded here and passed explicitly
           (control run: checks that passing frames by hand changes nothing)
  fs       frame indices from the generation frame selector (--frame_sel, experiments/fs/)

Output: <out_dir>/<dataset>/<model><tag_suffix>/<method>.json
        {qid: {question, gt, pred, videos, n_prompt_tokens}}; existing files are skipped.

Run inside the vLLM env (VLLM_ENV in experiments/env.sh) from the repo root (LD_LIBRARY_PATH=$ENV/lib), e.g.
  python experiments/gen_vllm.py --dataset synthetic --methods Naive VideoRAG-V
See experiments/run_all.sh for every run used in the report.
"""
import argparse
import ast
import json
import math
import os
import sys
import unicodedata

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(REPO, 'generation'))
from utils import prompt as P  # noqa: E402
from utils import data_io  # noqa: E402

PROMPTS = dict(P.METHOD2PROMPT)
PROMPTS['TextVideoRAG'] = '{scripts}\nExplain {query}.'
ALL_METHODS = ['Naive', 'TextVideoRAG', 'VideoRAG-V', 'VideoRAG-VT', 'Oracle-V', 'Oracle-VT']

DATASETS = {
    'synthetic': 'datasets/qa/synthetic.json',
    'wikihow': 'experiments/data/wikihow_sub150.json',
}
DEFAULT_RETRIEVAL = 'experiments/results/retrieval/{dataset}/query2videos_ensemble_script_chunk.json'

# Qwen2.5-VL settings shared with webdemo/run_demo.sh.
QWEN_NUM_FRAMES, QWEN_FPS = 32, 1
QWEN_MAX_PIXELS, QWEN_MIN_PIXELS = 224 * 224, 4 * 28 * 28


# ----------------------------------------------------------------------------- prompts

def normalize_text(text):
    """Query normalisation of generation/inference.py."""
    return unicodedata.normalize('NFKC', text).replace('’', "'").lower()


def flags(method):
    """(uses video frames, uses transcript) for a method."""
    use_video = method in ['VideoRAG-V', 'VideoRAG-VT', 'Oracle-V', 'Oracle-VT']
    use_script = method in ['TextVideoRAG', 'VideoRAG-VT', 'Oracle-VT']
    return use_video, use_script


def video_path(vid):
    return os.path.join(REPO, f'datasets/videos/{vid}.mp4')


def build_messages(sample, method, query2videos, num_videos):
    """OpenAI-style chat messages for vLLM's llm.chat(), plus the video ids used.
    Retrieved videos come from query2videos[qid]; Oracle uses the gold videos."""
    use_video, use_script = flags(method)
    query = normalize_text(sample['wikihow_query_text'])
    videos = []
    if use_video or use_script:
        if 'Oracle' in method:
            videos = [v['video_id'] for v in sample['videos'][:num_videos]]
        else:
            videos = query2videos[str(sample['qid'])][:num_videos]
    scripts = data_io.get_scripts_for_videos([{'video_id': v} for v in videos]) if use_script else []
    text = PROMPTS[method].format(query=query, scripts=P.linearize_scripts(scripts))
    content = []
    if use_video:
        content += [{'type': 'video_url', 'video_url': {'url': 'file://' + video_path(v)}} for v in videos]
    content.append({'type': 'text', 'text': text})
    return [{'role': 'user', 'content': content}], videos


# ------------------------------------------------- Qwen2.5-VL with explicit frame indices
# vLLM's OpenCV loader (used through video_url) keeps n = min(32, floor(duration * 1 fps))
# frames, np.linspace over the native frames. `--frames uniform` reproduces exactly those
# indices but decodes the frames here, so the only difference to `--frames fs` (indices
# chosen by the trained selector) is which frames are used.
QWEN_TEMPLATE = ('<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
                 '{vision}{text}<|im_end|>\n<|im_start|>assistant\n')
QWEN_VIDEO_TOKEN = '<|vision_start|><|video_pad|><|vision_end|>'


def video_meta(vid):
    """(number of frames, fps, duration in seconds) as OpenCV reads them."""
    import cv2
    cap = cv2.VideoCapture(video_path(vid))
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return total, fps, (total / fps if fps > 0 else 0.0)


def uniform_indices_from_meta(total, fps, num_frames=QWEN_NUM_FRAMES, fps_target=QWEN_FPS):
    """Frame indices vLLM's OpenCV video loader picks for Qwen2.5-VL."""
    duration = total / fps if fps > 0 else 0.0
    n = max(1, min(num_frames, total, math.floor(duration * fps_target)))
    return list(range(total)) if n == total else np.linspace(0, total - 1, n, dtype=int).tolist()


def uniform_indices(vid, num_frames=QWEN_NUM_FRAMES, fps_target=QWEN_FPS):
    total, fps, _ = video_meta(vid)
    return uniform_indices_from_meta(total, fps, num_frames, fps_target)


def read_rgb(vid, indices):
    """Decode the given frames (RGB) with sequential grab/retrieve, as vLLM's loader does,
    so the pixels are identical to the `auto` path. Returns (frames array, kept indices)."""
    import cv2
    cap = cv2.VideoCapture(video_path(vid))
    want, got = set(int(i) for i in indices), {}
    for i in range(max(want) + 1):
        if not cap.grab():
            continue
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                got[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    cap.release()
    idx = [int(i) for i in sorted(want) if i in got]
    return np.stack([got[i] for i in idx]), idx


_RGB_CACHE = {}  # (video id, frame indices) -> ((total, fps, duration), (frames, indices))


def _read_job(job):
    vid, idx = job
    return job, video_meta(vid), read_rgb(vid, list(idx))


def prefetch_frames(jobs, workers=16):
    """Decode (video id, indices) jobs in parallel processes; a long video takes ~10 s."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    jobs = sorted({(v, tuple(int(i) for i in idx)) for v, idx in jobs} - set(_RGB_CACHE))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as ex:
        for job, meta, rgb in ex.map(_read_job, jobs, chunksize=1):
            _RGB_CACHE[job] = (meta, rgb)


def qwen_frames_input(text, vids_indices):
    """vLLM generate() input for Qwen2.5-VL from pre-decoded frames.
    vids_indices: list of (video id, frame indices)."""
    videos = []
    for vid, indices in vids_indices:
        key = (vid, tuple(int(i) for i in indices))
        if key not in _RGB_CACHE:
            prefetch_frames([key], workers=1)
        (total, fps, duration), (arr, idx) = _RGB_CACHE[key]
        # Metadata as the OpenCV loader would report it; do_sample_frames=False keeps our frames.
        videos.append((arr, {'total_num_frames': total, 'fps': fps, 'duration': duration,
                             'video_backend': 'opencv', 'frames_indices': idx, 'do_sample_frames': False}))
    inp = {'prompt': QWEN_TEMPLATE.format(vision=QWEN_VIDEO_TOKEN * len(videos), text=text)}
    if videos:
        inp['multi_modal_data'] = {'video': videos if len(videos) > 1 else videos[0]}
    return inp


# ----------------------------------------------------------------------------- InternVL2.5
# Mirrors generation/models/InternVL.py. InternLM2-based InternVL has no video token in vLLM,
# so (like the repo) each video becomes 32 evenly spaced 448x448 frames passed as images,
# prefixed "Frame{i}: <image>\n", in the internvl2_5 conversation template used by model.chat().
INTERNVL_SYSTEM = ('你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位'
                   '联合开发的多模态大语言模型。')
_FRAME_CACHE = {}  # video id -> list of PIL frames


def internvl_frames(vid, num_segments=32, size=448):
    """Frames at the middle of num_segments equal segments (get_index() with bound=None)."""
    if vid in _FRAME_CACHE:
        return _FRAME_CACHE[vid]
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(video_path(vid))
    max_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    seg = max_frame / num_segments
    idx = [int(seg / 2 + round(seg * i)) for i in range(num_segments)]
    frames, last = [], None
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            last = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((size, size), Image.BICUBIC)
        if last is not None:  # unreadable frame: repeat the previous one
            frames.append(last)
    cap.release()
    _FRAME_CACHE[vid] = frames
    return frames


def build_internvl_input(sample, method, query2videos, num_videos):
    """vLLM generate() input for InternVL2.5, plus the video ids used."""
    msgs, videos = build_messages(sample, method, query2videos, num_videos)
    text = msgs[0]['content'][-1]['text']
    images = [f for v in videos for f in internvl_frames(v)] if flags(method)[0] else []
    prefix = ''.join(f'Frame{i + 1}: <image>\n' for i in range(len(images)))
    prompt = (f'<|im_start|>system\n{INTERNVL_SYSTEM}<|im_end|>\n'
              f'<|im_start|>user\n{prefix}{text}<|im_end|>\n<|im_start|>assistant\n')
    inp = {'prompt': prompt}
    if images:
        inp['multi_modal_data'] = {'image': images}
    return inp, videos


# ----------------------------------------------------------------------------- main

def load_dataset(name, limit=None):
    """QA samples whose gold video was downloaded, so every method sees the same queries."""
    data = json.load(open(os.path.join(REPO, DATASETS[name])))
    for s in data:  # some dumps store `videos` as a Python-literal string
        if isinstance(s['videos'], str):
            s['videos'] = ast.literal_eval(s['videos'])
    data = [s for s in data if os.path.exists(video_path(s['videos'][0]['video_id']))]
    return data[:limit] if limit else data


def make_llm(model, gpu_mem, num_videos, max_new_tokens):
    """vLLM engine and sampling parameters (greedy) for Qwen2.5-VL or InternVL2.5."""
    from vllm import LLM, SamplingParams
    if 'InternVL' in model:
        llm = LLM(model=model, trust_remote_code=True, max_model_len=16384, gpu_memory_utilization=gpu_mem,
                  limit_mm_per_prompt={'image': 32 * max(1, num_videos)},
                  mm_processor_kwargs={'max_dynamic_patch': 1},  # one 448x448 tile per frame
                  seed=0)
        return llm, SamplingParams(temperature=0.0, max_tokens=max_new_tokens, stop=['<|im_end|>'])
    llm = LLM(model=model, max_model_len=12288, gpu_memory_utilization=gpu_mem,
              limit_mm_per_prompt={'video': max(1, num_videos), 'image': 0},
              allowed_local_media_path='/data',
              media_io_kwargs={'video': {'num_frames': QWEN_NUM_FRAMES, 'fps': QWEN_FPS}},
              mm_processor_kwargs={'max_pixels': QWEN_MAX_PIXELS, 'min_pixels': QWEN_MIN_PIXELS},
              seed=0)
    return llm, SamplingParams(temperature=0.0, max_tokens=max_new_tokens)


def build_inputs(data, method, query2videos, args, frame_sel, is_internvl):
    """One vLLM input per sample (chat messages or a raw prompt) and the video ids used."""
    def indices(s, v):  # frames for (sample, video): selector choice, else vLLM's uniform ones
        return (frame_sel.get(f"{s['qid']}|{v}") if frame_sel else None) or uniform_indices(v)

    explicit = args.frames != 'auto' and not is_internvl
    if explicit and flags(method)[0]:  # decode every needed frame set up front, in parallel
        jobs = [(v, indices(s, v)) for s in data
                for v in build_messages(s, method, query2videos, args.num_videos)[1]]
        prefetch_frames(jobs)
        print(f'decoded frames for {len(jobs)} (query, video) pairs', flush=True)

    inputs, used = [], []
    for s in data:
        if is_internvl:
            inp, vids = build_internvl_input(s, method, query2videos, args.num_videos)
        elif explicit:
            msgs, vids = build_messages(s, method, query2videos, args.num_videos)
            vi = [(v, indices(s, v)) for v in vids] if flags(method)[0] else []
            inp = qwen_frames_input(msgs[0]['content'][-1]['text'], vi)
        else:
            inp, vids = build_messages(s, method, query2videos, args.num_videos)
        inputs.append(inp)
        used.append(vids)
    return inputs, used


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=list(DATASETS), required=True)
    ap.add_argument('--methods', nargs='+', default=ALL_METHODS, choices=ALL_METHODS)
    ap.add_argument('--model', default='Qwen/Qwen2.5-VL-3B-Instruct')
    ap.add_argument('--retrieval', default=None,
                    help='query2videos json {qid: [video ids]}; default ' + DEFAULT_RETRIEVAL)
    ap.add_argument('--num_videos', type=int, default=1, help='retrieved videos per query (paper: 1)')
    ap.add_argument('--max_new_tokens', type=int, default=1024)
    ap.add_argument('--limit', type=int, default=None, help='first N samples only (debug; output *.limitN.json)')
    ap.add_argument('--gpu_mem', type=float, default=0.35, help='vLLM gpu_memory_utilization')
    ap.add_argument('--out_dir', default='experiments/results/generation')
    ap.add_argument('--frames', choices=['auto', 'uniform', 'fs'], default='auto',
                    help='Qwen only, see module docstring')
    ap.add_argument('--frame_sel', default=None,
                    help='json {"<qid>|<video_id>": [frame indices]} for --frames fs')
    ap.add_argument('--tag_suffix', default='', help='appended to the model name in the output path')
    return ap.parse_args(argv)


def main():
    args = parse_args()
    os.chdir(REPO)  # generation/utils/data_io reads transcripts from ./datasets/scripts

    data = load_dataset(args.dataset, args.limit)
    print(f'{args.dataset}: {len(data)} samples with available oracle video', flush=True)
    query2videos = {}
    if any(m.startswith(('VideoRAG', 'TextVideoRAG')) for m in args.methods):
        query2videos = json.load(open(args.retrieval or DEFAULT_RETRIEVAL.format(dataset=args.dataset)))
    frame_sel = json.load(open(args.frame_sel)) if args.frames == 'fs' else None

    is_internvl = 'InternVL' in args.model
    llm, sp = make_llm(args.model, args.gpu_mem, args.num_videos, args.max_new_tokens)
    model_tag = args.model.split('/')[-1] + args.tag_suffix

    for method in args.methods:
        out_path = f'{args.out_dir}/{args.dataset}/{model_tag}/{method}.json'
        if os.path.exists(out_path) and not args.limit:
            print(f'[skip] {out_path} exists', flush=True)
            continue
        inputs, used = build_inputs(data, method, query2videos, args, frame_sel, is_internvl)
        if is_internvl or args.frames != 'auto':
            outputs = llm.generate(inputs, sp, use_tqdm=True)  # raw prompts
        else:
            outputs = llm.chat(inputs, sp, use_tqdm=True)      # chat messages, vLLM applies the template
        results = {
            s['qid']: {
                'question': s['wikihow_query_text'],
                'gt': s['answer_text'],
                'pred': o.outputs[0].text,
                'videos': v,
                'n_prompt_tokens': len(o.prompt_token_ids),
            }
            for s, o, v in zip(data, outputs, used)
        }
        if args.limit:
            out_path = out_path.replace('.json', f'.limit{args.limit}.json')
        data_io.save_results(results, out_path)
        print(f'[done] {method} -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
