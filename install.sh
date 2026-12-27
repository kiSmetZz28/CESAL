#!/usr/bin/env bash
# CESAL one-command installation (README, "Installation"): creates the three
# Conda environments (cesal-edge, cesal-cloud, logparser), installs their pinned requirements
# and CESAL, and fetches the pre-built ExecuTorch 0.5.0 runtime. Safe to re-run: existing
# environments are reused.
#
#   ./install.sh    then: conda activate cesal-edge && python run.py data os
#
# Linux x86-64 only (executor_runner is an x86-64 binary; on Windows use WSL2).
# Docker users can skip this: the Dockerfile builds the same environments.
set -euo pipefail

EDGE_ENV="${EDGE_ENV:-cesal-edge}"
CLOUD_ENV="${CLOUD_ENV:-cesal-cloud}"
LOGPARSER_ENV="${LOGPARSER_ENV:-logparser}"
PY_VER=3.10.0
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

command -v conda >/dev/null 2>&1 || {
    echo "ERROR: conda not found. Install Miniforge/Miniconda first:"
    echo "       https://github.com/conda-forge/miniforge"; exit 1; }
[ "$(uname -s)" = "Linux" ] || echo "WARNING: only Linux x86-64 is supported; on Windows use WSL2."
[ "$(uname -m)" = "x86_64" ] || echo "WARNING: the pre-built executor_runner is x86-64; $(uname -m) is unsupported."

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

create_env () {        # $1 env name   $2 python version
    if conda env list | awk '{print $1}' | grep -qx "$1"; then
        echo ">>> $1 already exists — reusing"
    else
        echo ">>> creating $1 (python $2)"
        conda create -yn "$1" "python=$2"
    fi
}

make_env () {          # $1 env name   $2 requirements file   $3 pytorch index
    create_env "$1" "$PY_VER"
    echo ">>> installing $2 into $1"
    conda run -n "$1" --no-capture-output pip install -r "$2" --extra-index-url "$3"
    conda run -n "$1" --no-capture-output pip install -e .
}

make_env "$EDGE_ENV"  environment/edge/requirements.txt  https://download.pytorch.org/whl/cpu
make_env "$CLOUD_ENV" environment/cloud/requirements.txt https://download.pytorch.org/whl/cu124

# Loghub's Drain parser (logparser3), used by `run.py data os`, needs Python 3.7.
create_env "$LOGPARSER_ENV" 3.7
echo ">>> installing environment/logparser/requirements.txt into $LOGPARSER_ENV"
conda run -n "$LOGPARSER_ENV" --no-capture-output pip install -r environment/logparser/requirements.txt

# ExecuTorch 0.5.0 + its bundled torchao: not on PyPI (PEP 440 local versions),
# so they are fetched and installed into the edge environment here.
echo ">>> installing the ExecuTorch 0.5.0 runtime into $EDGE_ENV"
conda run -n "$EDGE_ENV" --no-capture-output \
    env PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu \
    python tools/setup_executorch.py

echo ">>> verifying"
conda run -n "$EDGE_ENV" --no-capture-output python -c "import executorch.exir, torchao; print('    executorch + torchao OK')"
conda run -n "$LOGPARSER_ENV" --no-capture-output python -c "import logparser.Drain; print('    logparser OK')"
test -x cesal_inference_pipeline/executorch/cmake-out/executor_runner \
    && echo "    executor_runner OK" \
    || { echo "ERROR: executor_runner missing — the ExecuTorch install did not complete."; exit 1; }
conda run -n "$EDGE_ENV" --no-capture-output python run.py check

cat <<MSG

Environment setup and core software checks completed:

    conda activate $EDGE_ENV     # edge tier: data, Q-BAT conversion, edge detection, routing
    conda activate $CLOUD_ENV    # cloud tier: BAT training and inference, LLM classification

The $LOGPARSER_ENV environment holds Loghub's Drain parser; \`run.py data os\` finds it by itself
(if you renamed it, set CESAL_LOGPARSER_PYTHON to its python).

Next:

  1. Download the Loghub raw logs and build the data:

        conda activate $EDGE_ENV
        python run.py data os        # OpenStack.tar.gz -> data/OpenStack/raw/ -> data/OpenStack/
        python run.py data hdfs      # HDFS_v1.zip      -> data/HDFS/raw/      -> data/HDFS/

     To skip training, download the prepared BAT and Q-BAT models:

        python run.py download os    # 5 seeds, about 29 GB
        python run.py download hdfs  # seed 44, about 3.9 GB

  2. Run the whole pipeline (training, thresholds, Q-BAT export, detection, summary):

        python run.py all os         # seeds 59 82 11 67 80
        python run.py all hdfs       # seed 44; needs a GPU node with more than 32 GB RAM

  Once seed 59's OpenStack models are trained and evaluated (python run.py all os --seed 59),
  python run.py smoke runs a small edge-to-cloud check on them.
MSG
