#!/usr/bin/env bash
# Start the persistent controller environment on an existing GPU host with data EBS mounted.
set -euo pipefail
runtime=${1:?usage: start-runtime.sh sha256:IMAGE_ID}
[[ $runtime =~ ^sha256:[a-f0-9]{64}$ ]]
[[ $(docker image inspect "$runtime" --format '{{.Id}}') == "$runtime" ]]
mountpoint -q /data/meftune || { echo 'Mount the retained data volume at /data/meftune first.' >&2; exit 1; }
cache="/data/meftune/.cache/kernels/${runtime#sha256:}"
nvme_mount=${MEFTUNE_EC2_NVME_MOUNT-/opt/dlami/nvme}
scratch_args=()
if [[ -n "$nvme_mount" ]] && mountpoint -q "$nvme_mount"; then
  mkdir -p "$nvme_mount/meftune-checkpoints"
  scratch_args=(--mount "type=bind,src=$nvme_mount/meftune-checkpoints,dst=/meftune-checkpoints"
                -e MEFTUNE_CHECKPOINT_SCRATCH=/meftune-checkpoints)
fi
docker run --detach --name meftune-controller --restart unless-stopped --gpus all \
  --network host --ipc host --mount type=bind,src=/data/meftune,dst=/data/meftune \
  "${scratch_args[@]}" \
  -w /data/meftune -e "MEFTUNE_RUNTIME_ID=$runtime" -e HF_HOME=/data/meftune/.hf \
  -e "TRITON_CACHE_DIR=$cache/triton" -e "TORCH_EXTENSIONS_DIR=$cache/torch_extensions" \
  -e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 -e "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=$cache/fa4" \
  -e AWS_REGION -e AWS_DEFAULT_REGION -e WANDB_API_KEY "$runtime" sleep infinity
