ARG BASE
ARG GPU_TARGET=hopper
FROM ${BASE} AS dependencies
ARG ROLE
ARG GPU_TARGET=hopper
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv python3-dev git build-essential ninja-build ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/meftune
ENV PATH=/opt/meftune/bin:$PATH
COPY infra/aws/images/runtime.lock /tmp/runtime.lock
RUN pip install setuptools==80.9.0 wheel==0.45.1 && \
    if [ "$ROLE" = cpu ]; then pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu && sed -i '/^nvidia-/d; /^triton==/d' /tmp/runtime.lock; fi && pip install -r /tmp/runtime.lock
RUN if [ "$ROLE" = gpu ]; then \
      pip install -c /tmp/runtime.lock deepspeed==0.20.3 flash-linear-attention==0.6.1 && \
      case "$GPU_TARGET" in hopper) arch=9.0 ;; blackwell) arch=10.0+PTX ;; *) exit 2 ;; esac && \
      TORCH_CUDA_ARCH_LIST="$arch" CAUSAL_CONV1D_FORCE_BUILD=TRUE pip install --no-build-isolation git+https://github.com/Dao-AILab/causal-conv1d.git@da6dbaa9fd5a919967f14d3fd031da1288ad5025; fi
COPY infra/aws/images/flash-attn4-cu12.lock /tmp/flash-attn4-cu12.lock
RUN if [ "$ROLE" = gpu ] && [ "$GPU_TARGET" = blackwell ]; then \
      pip install -c /tmp/runtime.lock -r /tmp/flash-attn4-cu12.lock && \
      python -c 'from importlib.metadata import version; print(version("flash-attn-4"))'; fi
RUN if [ "$ROLE" = gpu ] && [ "$GPU_TARGET" = hopper ]; then \
      git clone --filter=blob:none https://github.com/Dao-AILab/flash-attention /tmp/flash && \
      git -C /tmp/flash checkout 060c9188beec3a8b62b33a3bfa6d5d2d44975fab && git -C /tmp/flash submodule update --init --recursive && \
      cd /tmp/flash/hopper && MAX_JOBS=4 pip install --no-build-isolation . && rm -rf /tmp/flash; fi
# The training environment keeps /usr/local/cuda on 12.8. vLLM uses its CUDA 13.2 wheel and toolchain.
ENV MEFTUNE_VLLM_CUDA_HOME=/usr/local/cuda-13.2
RUN if [ "$ROLE" = gpu ]; then \
      apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-13-2 cuda-cudart-dev-13-2 libcurand-dev-13-2 libcublas-dev-13-2 && \
      update-alternatives --set cuda /usr/local/cuda-12.8 && rm -rf /var/lib/apt/lists/* && \
      /usr/bin/python3 -m venv /opt/meftune-vllm && \
      /opt/meftune-vllm/bin/pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu132 torch==2.14.0+cu132 vllm==0.35.0 transformers==5.25.1 && \
      CUDA_HOME=$MEFTUNE_VLLM_CUDA_HOME PATH=/opt/meftune-vllm/bin:$MEFTUNE_VLLM_CUDA_HOME/bin:$PATH /opt/meftune-vllm/bin/vllm download-kernels && \
      /opt/meftune-vllm/bin/python -c 'from vllm import LLM, SamplingParams'; fi
FROM dependencies AS blackwell
COPY infra/aws/images/b300-ptxas.lock /tmp/b300-ptxas.lock
COPY infra/aws/images/b300-fla /opt/b300-toolchain/fla-config
# Keep the native sm_103a assembler separate from Torch's CUDA 12 libraries.
ENV TRITON_PTXAS_PATH=/opt/b300-toolchain/nvidia/cu13/bin/ptxas
ENV FLA_CONFIG_DIR=/opt/b300-toolchain/fla-config FLA_CACHE_MODE=default
RUN pip install --no-cache-dir --no-deps --require-hashes --target /opt/b300-toolchain -r /tmp/b300-ptxas.lock && \
    python -c 'from triton import knobs; import os; assert knobs.nvidia.ptxas.path == os.environ["TRITON_PTXAS_PATH"]' && \
    "$TRITON_PTXAS_PATH" --help | grep -q sm_103a
FROM dependencies AS hopper
FROM ${GPU_TARGET} AS runtime
COPY . /build
WORKDIR /build
RUN pip wheel --no-deps . -w /opt/wheels && pip install --no-deps /opt/wheels/*.whl
RUN meftune plan --experiment sft_only >/dev/null && python -c 'from meftune.vendor_trl.sft_trainer import SFTTrainer'
