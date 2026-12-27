# CESAL artifact image (ghcr.io/kismetzz28/cesal): the three Conda environments and the ExecuTorch
# runtime, built as in README Step 1. Raw logs, checkpoints and LLM weights are not baked in:
# `run.py data`, `run.py download` and the first `run.py classify` fetch them into the volumes
# mounted by the README's docker run.
# linux/amd64 + Ubuntu 24.04: executor_runner is x86-64 and needs glibc >= 2.38.
FROM --platform=linux/amd64 ubuntu:24.04

LABEL org.opencontainers.image.source="https://github.com/kiSmetZz28/CESAL" \
      org.opencontainers.image.description="CESAL (ACSAC 2026) artifact: cesal-edge, cesal-cloud and logparser environments with ExecuTorch 0.5.0" \
      org.opencontainers.image.licenses="MIT"

ARG MINIFORGE_VERSION=26.7.2-0
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PIP_NO_CACHE_DIR=1

# Compilers and git are needed by ExecuTorch's install_requirements.py (builds the pip package).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/miniforge.sh \
        "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
    && bash /tmp/miniforge.sh -b -p /opt/conda \
    && rm /tmp/miniforge.sh \
    && /opt/conda/bin/conda clean -afy
ENV PATH=/opt/conda/bin:$PATH

WORKDIR /app

# ── Environments (README Step 1) ──────────────────────────────────────────────
# Built from the requirement files alone, so source changes do not rebuild them.
COPY environment/ environment/

RUN conda create -yn cesal-cloud python=3.10.0 \
    && conda clean -afy \
    && /opt/conda/envs/cesal-cloud/bin/pip install -r environment/cloud/requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu124

RUN conda create -yn cesal-edge python=3.10.0 \
    && conda clean -afy \
    && /opt/conda/envs/cesal-edge/bin/pip install -r environment/edge/requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu

# Loghub's Drain parser (logparser3) for `run.py data os` needs Python 3.7.
RUN conda create -yn logparser python=3.7 \
    && conda clean -afy \
    && /opt/conda/envs/logparser/bin/pip install -r environment/logparser/requirements.txt

# cesal-edge first on PATH, as after `conda activate cesal-edge` (ExecuTorch's build uses its
# cmake, and one-off `docker run ... python` commands use this environment).
ENV PATH=/opt/conda/envs/cesal-edge/bin:$PATH

# ── ExecuTorch 0.5.0 runtime ──────────────────────────────────────────────────
# setup_executorch.py fetches the pre-built tree and runs its install_requirements.py
# (PIP_EXTRA_INDEX_URL lets it find torch 2.6.0+cpu). The build fails if the runner or exir
# (used by `run.py convert`) is missing; pip-out/ build scratch is removed in the same layer.
COPY tools/__init__.py tools/setup_executorch.py tools/
RUN PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu python tools/setup_executorch.py \
    && test -x cesal_inference_pipeline/executorch/cmake-out/executor_runner \
    && python -c "import executorch.exir, torchao" \
    && rm -rf cesal_inference_pipeline/executorch/pip-out

# ── Source ────────────────────────────────────────────────────────────────────
COPY . .
RUN /opt/conda/envs/cesal-edge/bin/pip install -e . \
    && /opt/conda/envs/cesal-cloud/bin/pip install -e .

# Check classification dependencies without downloading weights or requiring a GPU.
RUN /opt/conda/envs/cesal-cloud/bin/python -c \
    "import accelerate, sentencepiece; from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen2ForCausalLM, LlamaForCausalLM, Gemma2ForCausalLM; import incident_response.evaluate; print('Classification dependencies ready')"

# The edge tier spawns the cloud tier with this interpreter; `run.py data os` uses the logparser one.
# expandable_segments avoids fragmentation OOMs when Qwen2.5-14B is partly offloaded on a 16 GB GPU.
ENV CESAL_CLOUD_PYTHON=/opt/conda/envs/cesal-cloud/bin/python \
    CESAL_LOGPARSER_PYTHON=/opt/conda/envs/logparser/bin/python \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# `conda activate cesal-edge` / `cesal-cloud` work as in the README; a new shell starts in cesal-edge.
RUN conda init bash && echo "conda activate cesal-edge" >> /root/.bashrc

CMD ["bash"]
