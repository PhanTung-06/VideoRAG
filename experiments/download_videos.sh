#!/bin/bash
# Download YouTube videos by id into datasets/videos/<id>.mp4.
#   experiments/download_videos.sh <id_list.txt> [parallel_jobs=6]
# Video only, <= 360p, H.264 preferred: transcripts already exist in datasets/scripts/, so
# no audio is needed, and retrieval/generation use <= 224 px frames anyway.
# Existing files are skipped. Each failure leaves experiments/logs/dl_err_<id>.txt
# (most failures are videos removed from YouTube or made private).
# yt-dlp needs `--js-runtimes node` for YouTube's player JS.
cd "$(dirname "$0")/.."
source experiments/env.sh
LIST=$1; JOBS=${2:-6}
OUT=datasets/videos; mkdir -p $OUT experiments/logs

dl() {
  id=$1
  [ -f "$OUT/$id.mp4" ] && { echo "SKIP $id"; return; }
  if $YTDLP --js-runtimes node -q --no-warnings --no-progress \
      -f "bv*[height<=360][vcodec^=avc1]/bv*[height<=360]/b[height<=360]/wv*/w" \
      --remux-video mp4 -o "$OUT/%(id)s.%(ext)s" --retries 3 --socket-timeout 30 \
      -- "$id" >/dev/null 2>"experiments/logs/dl_err_$id.txt"; then
    rm -f "experiments/logs/dl_err_$id.txt"; echo "OK $id"
  else
    echo "FAIL $id $(grep -m1 ERROR experiments/logs/dl_err_$id.txt | cut -c1-150)"
  fi
}
export -f dl; export YTDLP OUT
xargs -a "$LIST" -P "$JOBS" -I{} bash -c 'dl {}'
