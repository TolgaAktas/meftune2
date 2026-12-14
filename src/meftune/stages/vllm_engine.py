"""Give each distributed evaluation rank an isolated, checkpoint-scoped vLLM replica."""

import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from meftune.stages import vllm_worker


def worker_environment(local_rank, cpu, python):
    env = os.environ.copy()
    devices = env.get("CUDA_VISIBLE_DEVICES")
    if cpu:
        device = ""
    elif devices is None:
        device = str(local_rank)
    else:
        visible = devices.split(",")
        if local_rank >= len(visible) or visible[local_rank].strip() in {"", "-1"}:
            raise ValueError(f"No visible GPU for evaluation rank {local_rank}")
        device = visible[local_rank].strip()
    for key in list(env):
        if key.startswith(("TORCHELASTIC_", "SLURM_", "PET_")) or key in {
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "GROUP_RANK",
            "GROUP_WORLD_SIZE",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "TRITON_PTXAS_PATH",
            "PYTHONPATH",
            "VIRTUAL_ENV",
        }:
            env.pop(key)
    env.update(
        CUDA_VISIBLE_DEVICES=device,
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    if not cpu and (cuda_home := env.get("MEFTUNE_VLLM_CUDA_HOME")):
        env["CUDA_HOME"] = env["CUDA_PATH"] = cuda_home
        env["PATH"] = str(Path(cuda_home) / "bin") + os.pathsep + env.get("PATH", "")
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    return env


@contextmanager
def open_engine(location, cfg, state):
    installed = "/opt/meftune-vllm/bin/python"
    python = (
        cfg.engine_python
        or os.environ.get("MEFTUNE_VLLM_PYTHON")
        or (installed if Path(installed).is_file() else sys.executable)
    )
    executable = shutil.which(python)
    if not executable:
        raise RuntimeError(
            f"Missing evaluation interpreter {python}. Configure MEFTUNE_VLLM_PYTHON."
        )
    kwargs = {
        "model": str(location),
        "tokenizer": str(location),
        "tensor_parallel_size": 1,
        "dtype": cfg.dtype,
        "generation_config": "vllm",
        "seed": cfg.seed,
        "language_model_only": True,
        "max_num_seqs": cfg.max_num_seqs,
        "gpu_memory_utilization": cfg.gpu_memory_utilization,
    }
    if cfg.use_cpu:
        kwargs["enforce_eager"] = True
    if cfg.max_model_len is not None:
        kwargs["max_model_len"] = cfg.max_model_len
    if cfg.attention_backend != "auto":
        kwargs["attention_config"] = {"backend": cfg.attention_backend}
    proc = subprocess.Popen(
        [executable, "-u", vllm_worker.__file__],
        env=worker_environment(state.local_process_index, cfg.use_cpu, executable),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    def exchange(message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(
                "vLLM worker exited without a response. Inspect worker.log."
            )
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"vLLM evaluation worker: {response['error']}")
        return response

    try:
        if exchange(kwargs).get("ready") != vllm_worker.VLLM_VERSION:
            raise RuntimeError("Unexpected vLLM worker handshake")
        yield lambda requests: exchange(requests)["rows"]
        proc.stdin.close()
        if proc.wait(timeout=90):
            raise RuntimeError(f"vLLM worker exited with status {proc.returncode}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdin.close()
        proc.stdout.close()
