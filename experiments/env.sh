# Python environments used by the experiments and the web demo. Sourced by
# experiments/run_all.sh, experiments/download_videos.sh and webdemo/run_demo.sh.
#
#   videorag      transformers 4.51, CLIP, rouge-score / bert-score, yt-dlp -> evaluation, frame candidates, selectors, download
#   videorag_iv2  InternVideo2 (torch 2.6, transformers 4.28)               -> retrieval features, demo query encoder
#   vllm          vLLM 0.19.1                                               -> generation, demo LVLM server and web app
#   gradio_demo   gradio 6 + requests                                       -> optional Gradio front-end of the demo
#
# Machine-specific paths go in experiments/env.local.sh (not committed; see
# env.local.sh.example). Any variable below can also be set in the shell.
_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$_ENV_DIR/env.local.sh" ] && source "$_ENV_DIR/env.local.sh"

# Folder holding the conda envs (default: <conda base>/envs).
if [ -z "${CONDA_ENVS:-}" ] && command -v conda > /dev/null; then
  CONDA_ENVS=$(conda info --base)/envs
fi
CONDA_ENVS=${CONDA_ENVS:-$HOME/miniconda3/envs}

VIDEORAG_PY=${VIDEORAG_PY:-$CONDA_ENVS/videorag/bin/python}
IV2_PY=${IV2_PY:-$CONDA_ENVS/videorag_iv2/bin/python}
VLLM_ENV=${VLLM_ENV:-$CONDA_ENVS/vllm}
VLLM_PY=$VLLM_ENV/bin/python
GRADIO_PY=${GRADIO_PY:-$CONDA_ENVS/gradio_demo/bin/python}
YTDLP=${YTDLP:-$CONDA_ENVS/videorag/bin/yt-dlp}
# Optional folder with sentencepiece 0.2.0 (pip install --target <dir> sentencepiece==0.2.0),
# put first on PYTHONPATH for InternVL2.5: 0.2.2 rejects InternLM2's tokenizer.model.
SPM020_PATH=${SPM020_PATH:-}

# vLLM's CUDA libraries live in its env.
export LD_LIBRARY_PATH=$VLLM_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
