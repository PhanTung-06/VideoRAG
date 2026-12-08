"""InternVideo2 query encoder for the web demo.

Loads the InternVideo2 stage-2 model once and serves text embeddings over HTTP, so
the web app (which runs in the vLLM env) can embed a user query in the same space as
the indexed videos. Standard library only, no extra packages.

Run inside the videorag_iv2 env from the repo root:
  python webdemo/encoder_server.py --port 8601
POST /encode {"text": "..."}  ->  {"embedding": [512 floats, L2-normalised]}
GET  /health                  ->  {"ok": true}
"""
import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(REPO, 'experiments'))

MODEL = None
LOCK = threading.Lock()


def encode(text):
    """L2-normalised InternVideo2 text embedding. The lock serialises GPU calls from the
    server's threads."""
    import torch
    with LOCK, torch.no_grad():
        f = MODEL.get_txt_feat(text).squeeze(0)
        f = f / f.norm()
    return f.float().cpu().tolist()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health':
            self._send(200, {'ok': True})
        else:
            self._send(404, {'error': 'not found'})

    def do_POST(self):
        if self.path != '/encode':
            return self._send(404, {'error': 'not found'})
        try:
            n = int(self.headers.get('Content-Length', 0))
            text = json.loads(self.rfile.read(n) or b'{}').get('text', '').strip()
            if not text:
                return self._send(400, {'error': 'empty text'})
            self._send(200, {'embedding': encode(text)})
        except Exception as e:  # keep the server alive on bad input
            self._send(500, {'error': str(e)})

    def log_message(self, fmt, *args):  # silence per-request access logs
        pass


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8601)
    ap.add_argument('--model_path', default=os.path.join(REPO, 'checkpoints/InternVideo2-stage2_1b-224p-f4.pt'))
    args = ap.parse_args()
    import retrieval_iv2 as R
    MODEL = R.load_model(args.model_path).eval()
    encode('warm up')
    print(f'encoder ready on http://{args.host}:{args.port}', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
