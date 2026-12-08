#!/bin/bash
# Start the VideoRAG web demo: InternVideo2 query encoder + vLLM (Qwen2.5-VL-3B) + web app,
# and optionally the Gradio front-end with a public *.gradio.live link.
#
#   webdemo/run_demo.sh                  # web UI on http://localhost:7860
#   GRADIO=1 webdemo/run_demo.sh         # + Gradio on http://localhost:7861 and a public link
#   HOST=0.0.0.0 webdemo/run_demo.sh     # open to other machines (no login!)
#
# Env vars: HOST (localhost), PORT (7860), ENC_PORT (8601), VLLM_PORT (8602), GPU_MEM (0.3 = vLLM's share
# of the GPU, ~24 GB on an A100 80GB), VLLM_MODEL, GRADIO (0/1), GRADIO_PORT (7861),
# GRADIO_SHARE (1 = public link), WAIT_SECS (900). Python envs: experiments/env.sh.
# Stop: Ctrl+C, or kill this script; every process it started is stopped with it.
# Logs: webdemo/logs/{encoder,vllm,app,gradio}.log
set -u
cd "$(dirname "$0")/.."
source experiments/env.sh
HOST=${HOST:-localhost}
PORT=${PORT:-7860}
ENC_PORT=${ENC_PORT:-8601}
VLLM_PORT=${VLLM_PORT:-8602}
GPU_MEM=${GPU_MEM:-0.3}
MODEL=${VLLM_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
LOG=webdemo/logs
mkdir -p $LOG

if [ ! -f webdemo/index/corpus.npz ]; then
  echo "Index missing: run  $IV2_PY webdemo/build_index.py  first"; exit 1
fi

PIDS=()
cleanup() { echo; echo "Stopping demo..."; kill "${PIDS[@]}" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT INT TERM

# Wait until <url> answers, or fail if <pid> died. vLLM usually needs 2-6 min (imports,
# weights, CUDA graphs), longer when the shared machine is busy: WAIT_SECS (default 900).
wait_for() {  # name url pid
  for _ in $(seq 1 $(( ${WAIT_SECS:-900} / 2 ))); do
    curl -sf "$2" > /dev/null && { echo "      $1 ready"; return 0; }
    kill -0 "$3" 2>/dev/null || { echo "      $1 crashed, see $LOG"; exit 1; }
    sleep 2
  done
  echo "      $1 not ready after ${WAIT_SECS:-900} s, see $LOG"; exit 1
}

# 1) Query encoder (internal only: 127.0.0.1).
echo "[1/3] InternVideo2 encoder  -> 127.0.0.1:$ENC_PORT  (log: $LOG/encoder.log)"
$IV2_PY webdemo/encoder_server.py --port $ENC_PORT > $LOG/encoder.log 2>&1 &
PIDS+=($!)

# 2) LVLM server (internal only). Same settings as the experiments (experiments/gen_vllm.py):
#    <= 32 frames at 1 fps, <= 224*224 pixels per frame; greedy decoding is set by the app.
#    --allowed-local-media-path lets the app pass videos as file:// URLs.
echo "[2/3] vLLM $MODEL -> 127.0.0.1:$VLLM_PORT  (log: $LOG/vllm.log)"
$VLLM_ENV/bin/vllm serve $MODEL --host 127.0.0.1 --port $VLLM_PORT \
  --max-model-len 12288 --gpu-memory-utilization $GPU_MEM --seed 0 \
  --limit-mm-per-prompt '{"video": 1, "image": 0}' \
  --allowed-local-media-path /data \
  --media-io-kwargs '{"video": {"num_frames": 32, "fps": 1}}' \
  --mm-processor-kwargs '{"max_pixels": 50176, "min_pixels": 3136}' \
  > $LOG/vllm.log 2>&1 &
PIDS+=($!)

wait_for encoder http://127.0.0.1:$ENC_PORT/health "${PIDS[0]}"
wait_for vLLM http://127.0.0.1:$VLLM_PORT/health "${PIDS[1]}"

# 3) Web app (the only part exposed on $HOST).
echo "[3/3] Web app -> http://$HOST:$PORT  (log: $LOG/app.log)"
ENCODER_URL=http://127.0.0.1:$ENC_PORT VLLM_URL=http://127.0.0.1:$VLLM_PORT/v1 VLLM_MODEL=$MODEL \
  $VLLM_PY webdemo/app.py --host $HOST --port $PORT > $LOG/app.log 2>&1 &
PIDS+=($!)

# 4) Optional Gradio front-end. It loads no model and calls the web app's API.
if [ "${GRADIO:-0}" = "1" ]; then
  GRADIO_PORT=${GRADIO_PORT:-7861}
  APP_URL=http://$HOST:$PORT
  [ "$HOST" = "0.0.0.0" ] && APP_URL=http://127.0.0.1:$PORT
  wait_for "web app" $APP_URL/api/info "${PIDS[2]}"
  SHARE=""; [ "${GRADIO_SHARE:-1}" = "1" ] && SHARE="--share"
  echo "[+] Gradio -> http://$HOST:$GRADIO_PORT ${SHARE:++ public link}  (log: $LOG/gradio.log)"
  # SSL_CERT_FILE: the system CA bundle, needed to open the share tunnel.
  BACKEND_URL=$APP_URL SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    $GRADIO_PY -u webdemo/gradio_app.py --host $HOST --port $GRADIO_PORT $SHARE > $LOG/gradio.log 2>&1 &
  PIDS+=($!)
  if [ -n "$SHARE" ]; then
    for _ in $(seq 1 30); do
      URL=$(grep -o "https://[a-z0-9]*\.gradio\.live" $LOG/gradio.log | head -1)
      [ -n "$URL" ] && { echo "      Public link: $URL"; break; }
      sleep 2
    done
  fi
fi
echo "Demo running. Ctrl+C to stop."
wait
