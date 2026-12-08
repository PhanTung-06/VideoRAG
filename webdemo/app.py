"""VideoRAG web demo backend: type a question, get an answer grounded in a retrieved video.

Pipeline (paper Sec. 3), with the components of the experiments:
  1. Retrieval: embed the query with InternVideo2 (encoder_server.py) and score every
     indexed video by  alpha * sim(q, transcript) + (1 - alpha) * sim(q, frames)
     (index from build_index.py); keep the top-1 video.
  2. Generation: Qwen2.5-VL-3B, served by vLLM (run_demo.sh), answers from 32 uniformly
     sampled frames of that video (VideoRAG-V), plus its transcript (VideoRAG-VT).
     Naive = same LVLM without any video, shown side by side for comparison.
The prompt is built by experiments/gen_vllm.py (the paper's prompts), so the demo asks
the LVLM exactly what the experiments asked it.

Endpoints:
  POST /api/ask               {query, method, alpha, compare_naive} -> Server-Sent Events:
                              retrieval (top-5 + scores), start / token / done / error per
                              answer ('main' and optionally 'naive'), end
  GET  /api/frames/{id}       the 32 frames given to the LVLM, as small JPEG data URLs
  GET  /api/transcript/{id}   transcript of a video
  GET  /video/{id}.mp4        the video file
  GET  /api/info              number of videos, model, example questions, encoder / vLLM status
  GET  /                      static/index.html (the HTML UI); gradio_app.py is another UI

Run inside the vLLM env (VLLM_ENV in experiments/env.sh) from the repo root (normally started by run_demo.sh):
  ENCODER_URL=http://localhost:8601 VLLM_URL=http://localhost:8602/v1 python webdemo/app.py --port 7860
"""
import argparse
import asyncio
import base64
import json
import os
import re
import sys
import time

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, 'experiments'))
import gen_vllm as G  # noqa: E402  prompts, frame sampling (no vLLM import at module level)
from retrieval_iv2 import read_script  # noqa: E402

os.chdir(REPO)  # generation/utils/data_io reads transcripts from ./datasets/scripts

METHODS = ['VideoRAG-VT', 'VideoRAG-V', 'Naive']
CFG = {
    'encoder_url': os.environ.get('ENCODER_URL', 'http://127.0.0.1:8601'),
    'vllm_url': os.environ.get('VLLM_URL', 'http://127.0.0.1:8602/v1'),
    'model': os.environ.get('VLLM_MODEL', 'Qwen/Qwen2.5-VL-3B-Instruct'),
    'max_tokens': int(os.environ.get('MAX_TOKENS', 1024)),
}

# ----------------------------------------------------------------------------- index
_idx = np.load(os.path.join(HERE, 'index/corpus.npz'))
IDS = [str(x) for x in _idx['ids']]
VISUAL, TEXT = _idx['visual'], _idx['text']  # (N, 512) each, L2-normalised
META = json.load(open(os.path.join(HERE, 'index/meta.json')))
ID_SET = set(IDS)

# Example questions shown in the UI; each one retrieves a matching video as top-1.
EXAMPLES = [
    'How to make filo pastry',
    'How to make vegan pancakes',
    'How to make a cheese omelette',
    'How to clean a waffle iron',
    'How to make movie theater popcorn',
    "What is a common sequence of steps for replacing a car's brake disc?",
]


def retrieval_text(query):
    """Text embedded for retrieval. WikiHowQA retrieval uses the HowTo100M-style query
    ('Make Vegan Pancakes'), i.e. the question without a leading 'How to'; the LVLM
    still gets the full question."""
    q = query.strip().rstrip('?.! ')
    return re.sub(r'^(how\s+(to|do\s+i|do\s+you|can\s+i)\s+)', '', q, flags=re.I) or q


async def embed(text):
    """InternVideo2 text embedding from encoder_server.py."""
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post(CFG['encoder_url'] + '/encode', json={'text': text})
        r.raise_for_status()
        return np.asarray(r.json()['embedding'], dtype=np.float32)


async def retrieve(query, alpha, k=5):
    """Top-k videos by alpha * text similarity + (1 - alpha) * visual similarity."""
    q = await embed(retrieval_text(query))
    sv, st = VISUAL @ q, TEXT @ q
    score = alpha * st + (1 - alpha) * sv
    order = np.argsort(-score)[:k]
    return [{
        'id': IDS[i], 'title': META[IDS[i]]['title'], 'duration': META[IDS[i]]['duration'],
        'has_transcript': META[IDS[i]]['has_transcript'],
        'score': round(float(score[i]), 4), 'visual': round(float(sv[i]), 4), 'text': round(float(st[i]), 4),
    } for i in order]


def build_messages(query, method, vid):
    """Chat messages for vLLM (video passed as a file:// URL) and the prompt text,
    built by the experiments' code with the retrieved video as the only candidate."""
    sample = {'qid': 'demo', 'wikihow_query_text': query, 'videos': []}
    messages, _ = G.build_messages(sample, method, {'demo': [vid]}, num_videos=1)
    return messages, messages[0]['content'][-1]['text']


# ----------------------------------------------------------------------------- app
app = FastAPI(title='VideoRAG demo')
LLM = AsyncOpenAI(base_url=CFG['vllm_url'], api_key='EMPTY')  # vLLM's OpenAI-compatible server


class Ask(BaseModel):
    query: str
    method: str = 'VideoRAG-VT'
    alpha: float = 0.5
    compare_naive: bool = True


def sse(obj):
    return 'data: ' + json.dumps(obj, ensure_ascii=False) + '\n\n'


async def generate(queue, target, query, method, vid):
    """Stream one answer into the queue as start / token* / done (or error) events."""
    t0 = time.time()
    try:
        messages, prompt_text = build_messages(query, method, vid)
        await queue.put({'type': 'start', 'target': target, 'method': method,
                         'prompt': prompt_text if len(prompt_text) < 1500 else prompt_text[:1500] + ' …'})
        stream = await LLM.chat.completions.create(  # greedy, as in the experiments
            model=CFG['model'], messages=messages, temperature=0.0, max_tokens=CFG['max_tokens'], stream=True)
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                await queue.put({'type': 'token', 'target': target, 'text': delta})
        await queue.put({'type': 'done', 'target': target, 'seconds': round(time.time() - t0, 1)})
    except Exception as e:
        await queue.put({'type': 'error', 'target': target, 'message': f'{type(e).__name__}: {e}'})


@app.post('/api/ask')
async def ask(req: Ask):
    query = req.query.strip()
    if not query:
        raise HTTPException(400, 'empty query')
    if req.method not in METHODS:
        raise HTTPException(400, f'method must be one of {METHODS}')
    alpha = min(max(req.alpha, 0.0), 1.0)

    async def events():
        queue = asyncio.Queue()
        top_vid = None
        if req.method != 'Naive':
            t0 = time.time()
            try:
                results = await retrieve(query, alpha)
            except Exception as e:
                yield sse({'type': 'error', 'target': 'main', 'message': f'Retrieval failed: {e}'})
                return
            top_vid = results[0]['id']
            yield sse({'type': 'retrieval', 'results': results, 'alpha': alpha,
                       'retrieval_query': retrieval_text(query), 'seconds': round(time.time() - t0, 2)})
        # The main answer and the optional Naive answer are generated concurrently;
        # their events are interleaved through one queue, each tagged with its target.
        targets = [('main', req.method)]
        if req.compare_naive and req.method != 'Naive':
            targets.append(('naive', 'Naive'))
        tasks = [asyncio.create_task(generate(queue, t, query, m, top_vid)) for t, m in targets]
        finished = 0
        try:
            while finished < len(tasks):
                ev = await queue.get()
                if ev['type'] in ('done', 'error'):
                    finished += 1
                yield sse(ev)
        finally:  # client disconnected: stop generating
            for t in tasks:
                t.cancel()
        yield sse({'type': 'end'})

    return StreamingResponse(events(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


def _thumbnails(vid, width=160):
    """The frames vLLM gives Qwen2.5-VL (same indices as gen_vllm.uniform_indices),
    resized to `width` px and JPEG-encoded as data URLs, with their timestamps."""
    import cv2
    cap = cv2.VideoCapture(G.video_path(vid))
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    out = []
    for i in G.uniform_indices_from_meta(total, fps):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            continue
        h, w = f.shape[:2]
        f = cv2.resize(f, (width, int(h * width / w)))
        ok, buf = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 70])
        out.append({'t': round(i / fps, 1) if fps else 0, 'src': 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()})
    cap.release()
    return out


@app.get('/api/frames/{vid}')
async def frames(vid: str):
    if vid not in ID_SET:
        raise HTTPException(404)
    return {'frames': await run_in_threadpool(_thumbnails, vid)}  # decoding blocks: run off the event loop


@app.get('/api/transcript/{vid}')
async def transcript(vid: str):
    if vid not in ID_SET:
        raise HTTPException(404)
    return {'transcript': read_script(vid)}


@app.get('/video/{vid}.mp4')
async def video(vid: str):
    if vid not in ID_SET:  # only indexed ids, so the path cannot escape datasets/videos
        raise HTTPException(404)
    return FileResponse(G.video_path(vid), media_type='video/mp4')  # supports Range requests (seeking)


@app.get('/api/info')
async def info():
    status = {}
    async with httpx.AsyncClient(timeout=3) as c:
        for name, url in [('encoder', CFG['encoder_url'] + '/health'),
                          ('vllm', CFG['vllm_url'].rsplit('/v1', 1)[0] + '/health')]:
            try:
                status[name] = (await c.get(url)).status_code == 200
            except Exception:
                status[name] = False
    return {'n_videos': len(IDS), 'model': CFG['model'], 'examples': EXAMPLES, 'methods': METHODS, 'status': status}


@app.get('/')
async def index():
    return HTMLResponse(open(os.path.join(HERE, 'static/index.html'), encoding='utf-8').read())


if __name__ == '__main__':
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='localhost', help='0.0.0.0 to open it to other machines')
    ap.add_argument('--port', type=int, default=7860)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
