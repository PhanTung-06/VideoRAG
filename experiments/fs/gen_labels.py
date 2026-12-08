"""Frame selection for generation, label collection (paper App. A.3).

For every training query (WikiHowQA, outside the 150-query test subset) whose gold
video has more than 32 one-fps frames, sample K random 32-frame subsets of the 64
k-means candidates and answer the query with Qwen2.5-VL-3B given each subset
(Oracle-V prompt). train_selectors.py scores each answer with ROUGE-L and labels the
top-3 subsets True and the bottom-3 False. The paper uses LLaVA-Video-7B and 40
subsets; we use the generator of our main runs (Qwen2.5-VL-3B) and K=12 for time.

Output: experiments/fs/labels_generation.json
  {qid: {video, question, gt, subsets: [K lists of 32 frame indices], preds: [K answers]}}
The file is rewritten after every chunk, and queries already in it are skipped, so an
interrupted run can simply be restarted.

Run inside the vLLM env (VLLM_ENV in experiments/env.sh) (LD_LIBRARY_PATH=$ENV/lib) from the repo root:
  python experiments/fs/gen_labels.py
"""
import argparse
import json
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import gen_vllm as G  # noqa: E402

OUT = 'experiments/fs/labels_generation.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=12)
    ap.add_argument('--chunk', type=int, default=20, help='queries per vLLM batch')
    ap.add_argument('--gpu_mem', type=float, default=0.35)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    # Only videos longer than 32 s need a selection (shorter ones use all their 1-fps frames).
    data = json.load(open('experiments/data/wikihow_train384.json'))
    items = []
    for s in data:
        vid = s['videos'][0]['video_id']
        c = f'experiments/fs/cands/{vid}.npz'
        if os.path.exists(G.video_path(vid)) and os.path.exists(c):
            z = np.load(c)
            if len(z['idx']) > 32:
                items.append((s, vid, z['idx'][z['c64']]))
    if args.limit:
        items = items[:args.limit]
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    items = [it for it in items if str(it[0]['qid']) not in done]
    print(f'{len(items)} queries to label ({len(done)} done)', flush=True)
    if not items:
        return

    # Same Qwen2.5-VL settings as the main runs (gen_vllm.py); frames are passed explicitly.
    from vllm import LLM, SamplingParams
    llm = LLM(model='Qwen/Qwen2.5-VL-3B-Instruct', max_model_len=12288, gpu_memory_utilization=args.gpu_mem,
              limit_mm_per_prompt={'video': 1, 'image': 0},
              mm_processor_kwargs={'max_pixels': 224 * 224, 'min_pixels': 4 * 28 * 28}, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=1024)

    for b in range(0, len(items), args.chunk):
        reqs, meta = [], []
        for s, vid, cand in items[b:b + args.chunk]:
            msgs, _ = G.build_messages(s, 'Oracle-V', {}, 1)
            text = msgs[0]['content'][-1]['text']
            total, fps, duration = G.video_meta(vid)
            arr, idx = G.read_rgb(vid, cand)
            pos = {i: p for p, i in enumerate(idx)}
            # Deterministic per query, independent of chunking and of the other queries.
            rng = np.random.default_rng(zlib.crc32(str(s['qid']).encode()))
            subsets = [sorted(rng.choice(idx, size=32, replace=False).tolist()) for _ in range(args.k)]
            for sub in subsets:
                frames = arr[[pos[i] for i in sub]]
                md = {'total_num_frames': total, 'fps': fps, 'duration': duration, 'video_backend': 'opencv',
                      'frames_indices': sub, 'do_sample_frames': False}
                reqs.append({'prompt': G.QWEN_TEMPLATE.format(vision=G.QWEN_VIDEO_TOKEN, text=text),
                             'multi_modal_data': {'video': (frames, md)}})
            meta.append((s, vid, subsets))
        outs = llm.generate(reqs, sp, use_tqdm=False)
        k = 0
        for s, vid, subsets in meta:
            done[str(s['qid'])] = {'video': vid, 'question': s['wikihow_query_text'], 'gt': s['answer_text'],
                                   'subsets': subsets, 'preds': [o.outputs[0].text for o in outs[k:k + len(subsets)]]}
            k += len(subsets)
        json.dump(done, open(OUT, 'w'))
        print(f'[{min(b + args.chunk, len(items))}/{len(items)}] labelled', flush=True)


if __name__ == '__main__':
    main()
