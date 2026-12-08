#!/bin/bash
# Every step of the reduced-scale VideoRAG reproduction, in order. Run from anywhere:
#   experiments/run_all.sh <stage> [<stage> ...]      e.g.  experiments/run_all.sh retrieval gen
#   experiments/run_all.sh all
# Stages (each one only needs the outputs of the stages before it):
#   data        query subsets and video lists             (make_subsets.py)
#   download    YouTube videos -> datasets/videos/         (download_videos.sh)
#   retrieval   InternVideo2 features, R@k, alpha sweep    (retrieval_iv2.py)
#   gen         Qwen2.5-VL-3B, 6 methods x 2 datasets      (gen_vllm.py)
#   internvl    InternVL2.5-8B, 6 methods x 2 datasets     (gen_vllm.py)
#   random      ablation: random video instead of retrieved (make_random_retrieval.py, gen_vllm.py)
#   fs          learned frame selection, both selectors     (fs/*.py, retrieval_iv2.py, gen_vllm.py)
#   eval        ROUGE-L / BLEU-4 / BERTScore tables + bootstrap CIs (evaluate_all.py, bootstrap_ci.py)
# Generation skips any <method>.json that already exists, so a stage can be re-run safely.
# Logs: experiments/logs/<stage>.log. Results: experiments/results/.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/env.sh
mkdir -p experiments/logs
DATASETS="synthetic wikihow"
GEN="$VLLM_PY experiments/gen_vllm.py"

stage_data() {
  python3 experiments/make_subsets.py
}

stage_download() {
  # ~5-10 s per video at 360p; videos removed from YouTube are reported as FAIL and skipped.
  experiments/download_videos.sh experiments/data/videos_all.txt 8
  experiments/download_videos.sh experiments/data/videos_wikihow_train.txt 8   # only needed for fs
}

stage_retrieval() {
  for DS in $DATASETS; do
    $IV2_PY experiments/retrieval_iv2.py extract        --dataset $DS
    $IV2_PY experiments/retrieval_iv2.py extract_chunks --dataset $DS
    $IV2_PY experiments/retrieval_iv2.py eval           --dataset $DS                         # whole transcript
    $IV2_PY experiments/retrieval_iv2.py eval           --dataset $DS --text_key script_chunk # used for generation
  done
}

stage_gen() {
  # VideoRAG-* and TextVideoRAG use query2videos_ensemble_script_chunk.json (alpha = 0.5).
  for DS in $DATASETS; do $GEN --dataset $DS; done
}

stage_internvl() {
  # sentencepiece 0.2.2 rejects InternLM2's tokenizer.model ("piece must not include null
  # character"); 0.2.0 is installed separately (SPM020_PATH, env.sh) and put first on PYTHONPATH.
  for DS in $DATASETS; do
    PYTHONPATH=${SPM020_PATH:+$SPM020_PATH:}${PYTHONPATH:-} \
      $GEN --dataset $DS --model OpenGVLab/InternVL2_5-8B --gpu_mem 0.42
  done
}

stage_random() {
  python3 experiments/make_random_retrieval.py
  for DS in $DATASETS; do
    $GEN --dataset $DS --methods VideoRAG-V VideoRAG-VT --gpu_mem 0.2 --tag_suffix _random \
      --retrieval experiments/results/retrieval/$DS/query2videos_random.json
  done
}

stage_fs() {
  local RET=experiments/results/retrieval
  # 1) Candidates: 1-fps frames, CLIP features, k-means (8 and 64 candidates) per video.
  $VIDEORAG_PY experiments/fs/candidates.py experiments/data/videos_all.txt experiments/data/videos_wikihow_train.txt
  # 2) Labels on the 384 training queries: InternVideo2 similarity of all 70 4-frame combos,
  #    and Qwen2.5-VL-3B answers for 12 random 32-frame subsets (ROUGE-L scored at training).
  $IV2_PY experiments/fs/retrieval_fs.py label
  $VLLM_PY experiments/fs/gen_labels.py
  # 3) Retrieval selector -> 4 frames per corpus video -> InternVideo2 features -> R@k.
  CUDA_VISIBLE_DEVICES="" $VIDEORAG_PY experiments/fs/train_selectors.py retrieval
  for DS in $DATASETS; do
    $IV2_PY experiments/fs/retrieval_fs.py extract --dataset $DS
    $IV2_PY experiments/retrieval_iv2.py eval --dataset $DS --text_key script_chunk --video_key video_fs
  done
  # 4) Generation selector -> 32 frames per (query, video) pair.
  CUDA_VISIBLE_DEVICES="" $VIDEORAG_PY experiments/fs/train_selectors.py generation
  # 5) Generation with Qwen2.5-VL-3B:
  #    _uniformnp  same uniform frames as `gen`, passed explicitly (control for the input path)
  #    _fs         selected frames; VideoRAG-* also use retrieval with selected frames
  #    _fsret      retrieval with selected frames, usual uniform frames (isolates retrieval)
  for DS in $DATASETS; do
    $GEN --dataset $DS --methods Oracle-V --frames uniform --tag_suffix _uniformnp
    $GEN --dataset $DS --methods Oracle-V Oracle-VT --frames fs \
      --frame_sel experiments/fs/sel_generation.json --tag_suffix _fs
    $GEN --dataset $DS --methods VideoRAG-V VideoRAG-VT --frames fs \
      --frame_sel experiments/fs/sel_generation.json --tag_suffix _fs \
      --retrieval $RET/$DS/query2videos_ensemble_script_chunk_video_fs.json
    $GEN --dataset $DS --methods VideoRAG-V VideoRAG-VT --tag_suffix _fsret \
      --retrieval $RET/$DS/query2videos_ensemble_script_chunk_video_fs.json
  done
}

stage_eval() {
  local Q=Qwen2.5-VL-3B-Instruct
  CUDA_VISIBLE_DEVICES="" $VIDEORAG_PY experiments/evaluate_all.py
  $VIDEORAG_PY experiments/bootstrap_ci.py $Q ${Q}_random
  $VIDEORAG_PY experiments/bootstrap_ci.py $Q ${Q}_fs --methods VideoRAG-V VideoRAG-VT Oracle-V Oracle-VT
  $VIDEORAG_PY experiments/bootstrap_ci.py $Q ${Q}_fsret
  $VIDEORAG_PY experiments/bootstrap_ci.py $Q ${Q}_uniformnp --methods Oracle-V
}

[ $# -ge 1 ] || { sed -n '2,15p' "$0"; exit 1; }
STAGES=("$@")
[ "$1" = all ] && STAGES=(data download retrieval gen internvl random fs eval)
for S in "${STAGES[@]}"; do
  declare -F "stage_$S" > /dev/null || { echo "unknown stage: $S"; exit 1; }
  echo "=== $S  (log: experiments/logs/$S.log)"
  "stage_$S" 2>&1 | tee "experiments/logs/$S.log"
done
