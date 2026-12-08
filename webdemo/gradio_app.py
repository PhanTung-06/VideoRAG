"""Gradio front-end for the VideoRAG demo, with a public share link.

It loads no model: every request goes to the running demo backend (webdemo/app.py,
started by run_demo.sh), so the encoder and vLLM are shared with the HTML UI.

Normally started by `GRADIO=1 webdemo/run_demo.sh`. By hand, in its own env (gradio is
not installed in the vLLM env), once the backend is up:
  source experiments/env.sh
  BACKEND_URL=http://localhost:7860 $GRADIO_PY webdemo/gradio_app.py --share
--share asks Gradio for a public https://<id>.gradio.live link (valid up to 1 week, new
id on every restart); anyone with the link can use the demo.
"""
import argparse
import base64
import io
import json
import os
import time

# /tmp/gradio may belong to another user on a shared server: keep Gradio's file cache here.
os.environ.setdefault('GRADIO_TEMP_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '.gradio_tmp'))

import gradio as gr  # noqa: E402
import requests  # noqa: E402
from PIL import Image  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
VIDEO_DIR = os.path.join(REPO, 'datasets/videos')
BACKEND = os.environ.get('BACKEND_URL', 'http://localhost:7860').rstrip('/')

# UI label -> method name of the backend.
METHODS = {
    'VideoRAG-VT (frame + transcript)': 'VideoRAG-VT',
    'VideoRAG-V (chỉ frame)': 'VideoRAG-V',
    'Naïve (không retrieval)': 'Naive',
}


def info():
    """Backend /api/info, or placeholders if the backend is not reachable yet."""
    try:
        return requests.get(BACKEND + '/api/info', timeout=5).json()
    except Exception:
        return {'n_videos': 0, 'model': '?', 'examples': [], 'status': {'encoder': False, 'vllm': False}}


def frames(vid):
    """The 32 LVLM frames of a video as (PIL image, caption) pairs for gr.Gallery."""
    try:
        data = requests.get(f'{BACKEND}/api/frames/{vid}', timeout=120).json()['frames']
    except Exception:
        return []
    out = []
    for f in data:
        raw = base64.b64decode(f['src'].split(',', 1)[1])
        out.append((Image.open(io.BytesIO(raw)).convert('RGB'), f"{f['t']}s"))
    return out


def transcript(vid):
    try:
        return requests.get(f'{BACKEND}/api/transcript/{vid}', timeout=30).json()['transcript'] or '(không có transcript)'
    except Exception:
        return ''


def steps(retr=None, gen=None):
    """Markdown progress line: Retrieval -> Generation, with timings once known."""
    r = f'✅ **1 · Retrieval** ({retr})' if retr else '⏳ **1 · Retrieval**'
    g = f'✅ **2 · Generation** ({gen})' if gen else '⏳ **2 · Generation**'
    return r + ' &nbsp;→&nbsp; ' + g


def ask(query, method_label, compare, alpha):
    """Generator: relay the backend's SSE stream to the Gradio outputs (see `outs` in build())."""
    query = (query or '').strip()
    method = METHODS[method_label]
    compare = bool(compare) and method != 'Naive'
    state = {'status': steps(), 'video': None, 'vinfo': '', 'top': [], 'frames': [], 'tr': '',
             'main': '', 'naive': '' if compare else '_(tắt so sánh)_', 'prompt': ''}
    if method == 'Naive':
        state['status'] = '⏭️ **1 · Retrieval** (bỏ qua) &nbsp;→&nbsp; ⏳ **2 · Generation**'
        state['vinfo'] = '_Naïve không dùng video._'

    # Heavy outputs (video, 32 frames, tables) are sent only when they change; on every
    # other update they are gr.skip(), otherwise Gradio re-encodes them for each token.
    heavy = ['video', 'vinfo', 'top', 'frames', 'tr', 'prompt']
    dirty = set(heavy)
    last = [0.0]

    def pack():
        out = [state['status'], state['main'], state['naive']]
        out += [state[k] if k in dirty else gr.skip() for k in heavy]
        dirty.clear()
        last[0] = time.time()
        return tuple(out)

    if not query:
        state['status'] = '⚠️ Nhập câu hỏi trước.'
        yield pack()
        return
    yield pack()

    body = {'query': query, 'method': method, 'alpha': float(alpha), 'compare_naive': compare}
    retr_time = None
    try:
        with requests.post(BACKEND + '/api/ask', json=body, stream=True, timeout=(10, 600)) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith('data: '):
                    continue
                ev = json.loads(line[6:])
                t = ev['type']
                if t == 'retrieval':
                    res = ev['results']
                    top = res[0]
                    retr_time = f"{ev['seconds']:.2f}s"
                    state['status'] = steps(retr_time)
                    state['video'] = os.path.join(VIDEO_DIR, top['id'] + '.mp4')
                    state['vinfo'] = (f"**{top['title'] or top['id']}**  \nYouTube ID `{top['id']}` · "
                                      f"score Text + Visual = {top['score']:.3f} (Text {top['text']:.3f}, Visual {top['visual']:.3f})")
                    state['top'] = [[i + 1, r['title'] or r['id'], r['id'], round(r['score'], 3), round(r['text'], 3), round(r['visual'], 3)]
                                    for i, r in enumerate(res)]
                    dirty.update(['video', 'vinfo', 'top'])
                    yield pack()
                    state['frames'] = frames(top['id'])
                    state['tr'] = transcript(top['id'])
                    dirty.update(['frames', 'tr'])
                    yield pack()
                elif t == 'start' and ev['target'] == 'main':
                    state['prompt'] = ev['prompt']
                    dirty.add('prompt')
                elif t == 'token':
                    state[ev['target']] += ev['text']
                    if time.time() - last[0] > 0.1:  # throttle UI updates while streaming
                        yield pack()
                elif t == 'done':
                    if ev['target'] == 'main':
                        state['status'] = (steps(retr_time, f"{ev['seconds']}s") if method != 'Naive' else
                                           f"⏭️ **1 · Retrieval** (bỏ qua) &nbsp;→&nbsp; ✅ **2 · Generation** ({ev['seconds']}s)")
                    yield pack()
                elif t == 'error':
                    state[ev['target']] += f"\n\n⚠️ Lỗi: {ev['message']}"
                    yield pack()
    except Exception as e:
        state['status'] = f'⚠️ Không gọi được backend: {e}'
        yield pack()


def build():
    """The Gradio Blocks UI."""
    meta = info()
    examples = meta.get('examples') or ['How to make filo pastry']
    with gr.Blocks(title='VideoRAG Demo') as demo:
        gr.Markdown(
            '# VideoRAG Demo\n'
            'Retrieval-Augmented Generation over Video Corpus (arXiv 2501.05874). '
            f"Corpus: **{meta.get('n_videos', 0)} video** HowTo100M · Retrieval: **InternVideo2** · "
            f"LVLM: **{meta.get('model', '?').split('/')[-1]}**. Câu hỏi nên bằng tiếng Anh, dạng *how-to*.")
        with gr.Row():
            query = gr.Textbox(label='Câu hỏi', placeholder='How to make vegan pancakes', scale=5)
            btn = gr.Button('Hỏi', variant='primary', scale=1)
        gr.Examples(examples, inputs=query)
        with gr.Row():
            method = gr.Radio(list(METHODS), value=list(METHODS)[0], label='Method')
            compare = gr.Checkbox(True, label='So sánh với Naïve')
            alpha = gr.Slider(0, 1, value=0.5, step=0.1, label='α (trọng số Text)')
        status = gr.Markdown(steps())
        with gr.Row():
            with gr.Column(scale=5):
                video = gr.Video(label='Video được retrieve (top-1)', interactive=False)
                vinfo = gr.Markdown()
                gallery = gr.Gallery(label='32 frame đưa vào LVLM', columns=8, height=220, preview=False)
                with gr.Accordion('Top-5 video', open=False):
                    top = gr.Dataframe(headers=['#', 'Video', 'ID', 'Score', 'Text', 'Visual'], interactive=False)
                with gr.Accordion('Transcript', open=False):
                    tr = gr.Textbox(lines=8, show_label=False, interactive=False)
            with gr.Column(scale=6):
                main = gr.Markdown(label='Câu trả lời', container=True, min_height=200)
                gr.Markdown('**Naïve · không retrieval**')
                naive = gr.Markdown(container=True, min_height=120)
                with gr.Accordion('Prompt gửi LVLM', open=False):
                    prompt = gr.Textbox(lines=6, show_label=False, interactive=False)
        outs = [status, main, naive, video, vinfo, top, gallery, tr, prompt]
        btn.click(ask, [query, method, compare, alpha], outs)
        query.submit(ask, [query, method, compare, alpha], outs)
        gr.Markdown('Pipeline: score = α·sim(q, Text) + (1−α)·sim(q, Visual), top-1 video, 32 frame uniform (1 fps), greedy decoding.')
    return demo


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='localhost', help='0.0.0.0 to open it to other machines')
    ap.add_argument('--port', type=int, default=7861)
    ap.add_argument('--share', action='store_true', help='create a public *.gradio.live link')
    args = ap.parse_args()
    # allowed_paths: gr.Video serves the retrieved mp4 straight from datasets/videos.
    build().queue(default_concurrency_limit=4).launch(
        server_name=args.host, server_port=args.port, share=args.share, allowed_paths=[VIDEO_DIR], show_error=True)
