#!/usr/bin/env bash
# Install what the experiment needs; safe to run again. Linux x86-64.
#   deploy/setup.sh all    one machine with an NVIDIA GPU and Docker
#   deploy/setup.sh gpu    only what serves the models (e.g. Colab, which has no Docker)
#   deploy/setup.sh cpu    only packs, agent tasks and scoring (the second machine)
set -euo pipefail
part=${1:-all}
root=$(cd "$(dirname "$0")/.." && pwd)
home=${BENCH_HOME:-$root/runs/five-models}
envs=/opt/bench  # not under /root, /home or /tmp: the sandbox hides those, and code answers run with this Python
export UV_PYTHON_INSTALL_DIR=$envs/python
vllm_nightly=59e27f24ef28035ebc97338749acbc1be2f5a5b0  # Qwen4 needs it; vLLM 0.35.0 does not know the model

case $part in all|gpu|cpu) ;; *) echo "usage: deploy/setup.sh all|gpu|cpu" >&2; exit 2 ;; esac
[ "$(id -u)" = 0 ] || { echo "Run as root: code written by a model is only started as a user without rights." >&2; exit 1; }
command -v git >/dev/null || { echo "git is missing" >&2; exit 1; }
if [ "$part" != cpu ]; then
  command -v nvidia-smi >/dev/null || { echo "No NVIDIA GPU found; use 'cpu' for the second machine" >&2; exit 1; }
fi
if [ "$part" != gpu ]; then
  docker info >/dev/null 2>&1 || { echo "Docker is not running; the agent tasks need it" >&2; exit 1; }
fi
command -v uv >/dev/null || python3 -m pip install -q uv
mkdir -p "$home" "$envs"

environment() {  # environment NAME PYTHON requirement...
  local folder=$envs/$1
  [ -x "$folder/bin/python" ] || uv venv -q --managed-python --python "$2" "$folder"
  uv pip install -q --python "$folder/bin/python" "${@:3}"
  uv pip install -q --python "$folder/bin/python" --no-deps nvidia-ifbench==26.3
  "$folder/bin/python" -m nltk.downloader -q -d "$folder/nltk_data" punkt punkt_tab stopwords averaged_perceptron_tagger_eng
}

environment env 3.13 -r "$root/deploy/requirements.txt"
if [ "$part" != cpu ]; then
  environment env-vllm 3.12 vllm==0.35.0 -r "$root/deploy/requirements-grade.txt"
  environment env-q4 3.12 -r "$root/deploy/requirements-grade.txt" \
    "https://wheels.vllm.ai/$vllm_nightly/vllm-0.36.0rc1.dev826%2Bg59e27f24e-cp311-abi3-manylinux_2_28_x86_64.whl"
  "$envs/env-q4/bin/vllm" download-kernels || echo "kernels not downloaded; vLLM will compile them at the first start"
  "$envs/env-q4/bin/python" "$root/deploy/qwen4_tokenizer.py"
fi

echo
echo "Ready. Next:"
echo "  export BENCH_HOME=$home"
echo "  source $envs/env/bin/activate"
echo "  python -m bench.reproduce all        # see README for single steps"
