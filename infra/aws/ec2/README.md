# One EC2 host for SFT and offline evaluation

Use `deployment=ec2_b300` for eight B300 GPUs on `p6-b300.48xlarge`. The fallback is `deployment=ec2_p5en` for eight H200 GPUs on `p5en.48xlarge`. Both use the same research wheel, model, examples and batch of 24. The profiles use BF16, ZeRO-2 and the pinned Gated DeltaNet/convolution dependencies. B300 requests pinned FlashAttention-4 for its full-attention layers. P5en requests the pinned Hopper FlashAttention-3 build. Post-fit generation explicitly loads BF16 weights, including from consolidated FP32 exports, and uses the corresponding hardware backend. Qwen3.5-4B has eight full-attention layers and 24 Gated DeltaNet layers. The latter use flash-linear-attention and causal-conv1d. Keep the profile pinned across comparison arms. Single-host RL is deferred.

On B300 the image pins NVIDIA's 13.2.51 assembler for Triton and a 32-by-64 tile for the Gated DeltaNet backward kernel. The hardware check compares the gated layer's output and five input gradients with an FP32 recurrent reference, then checks for finite outputs and gradients at the configured sequence length. Keep the resulting JSON alongside the FlashAttention measurement. Run these checks again after changing the compiler, Triton, flash-linear-attention or GPU architecture.

The CPU checkpoint publisher uses eight S3 multipart requests per large file by default. Set `MEFTUNE_S3_UPLOAD_WORKERS` in its environment to change the concurrency. It bounds the queued part buffers and checks the full file digest before committing each object.

The [Codex EC2 launch skill](../../../skills/launch-aws-instance/SKILL.md) covers baking a release, verifying its regional AMI and numbered template, and starting or reattaching a host. The controller keeps Triton, PyTorch extension and FA4 kernel caches on the retained data volume, scoped by runtime image ID. A replacement with that release can reuse compiled kernels.

## Distributed SFT and image qualification

The controller launches one torchrun process group with eight ranks. TRL passes the composed `configs/deepspeed/zero2.yaml` to Transformers and Accelerate. DeepSpeed partitions gradients and optimizer state across the eight GPUs and overlaps communication with backpropagation. The frozen 4B protocol specifies PyTorch AdamW. To compare fused AdamW in a separate study, set `_fit.sft_config.optim=adamw_torch_fused` on each arm and record its new plan fingerprint. The effective batch is 8 ranks × 1 example × 3 accumulation steps. The rank-zero `metrics/distributed.json` records the engine's observed ZeRO stage, rank count, batch sizes and selected text attention backend. GPU stage hardware receipts include the installed FlashAttention package version. Evaluation shards prompts across eight independent model replicas after training.

On a candidate image run the following inside the container, substituting `flash_attention_3` on P5en. The probe checks outputs and all three gradients against FP32 math at short length, then times warmed BF16 forward/backward at 16,384 tokens with the 4B model's 16 query heads, four KV heads, and head dimension 256. Run the SDPA comparison on the same host. This is an attention microbenchmark. Use the normal one-step plain and paired SFT → HF reload → decode smoke to check the model's linear-attention blocks, distributed engine and checkpoint path. Preserve the receipts with the image release. Choose a backend for a matched campaign using model-level throughput and numerical checks, and pin it across arms.

```sh
python /build/infra/aws/images/qualify_attention.py flash_attention_4
python /build/infra/aws/images/qualify_attention.py sdpa
```

## Build and prepare the image

Run `infra/aws/ec2/build-runtime.sh b300` or `infra/aws/ec2/build-runtime.sh p5en` on a Linux amd64 Docker builder. The script builds the committed checkout with the existing CUDA base digest, locks the application wheels and prints the immutable local Docker image ID. It requires buildx and disk space for CUDA compilation. Record the ID separately for each profile. It can be preloaded onto an EC2 image builder with `docker save` and `docker load`. Install a compatible NVIDIA driver, Docker and NVIDIA Container Toolkit on the EC2 host AMI. Use an instance profile for scoped S3 access. Store credentials outside the image.

On a disposable GPU image builder with only the root EBS volume attached, load the runtime and check its image ID with `docker image inspect`. Bake once with `aws ec2 create-image --instance-id BUILDER_ID --name meftune-PROFILE-RELEASE` and wait for `aws ec2 wait image-available --image-ids AMI_ID`. Create a numbered EC2 launch template per hardware target referencing its regional AMI, subnet, security group and instance profile. Mount a retained data EBS volume at `/data/meftune` for the run. Give it sufficient room for the prepared data, model cache and native/HF checkpoint staging. Keep its deletion policy independent of the Spot instance. An existing approved AMI with the same runtime can also be attached. Verify real BF16 forward/backward at the registered length, export and reload on the selected GPU before claiming qualification.

## Select a host and inspect the job

The allocator previews the two templates without contacting AWS. Adding `--allocate` explicitly requests **one billable Spot instance**. Keep the state file on persistent operator storage. A definitive capacity refusal advances to P5en. A timeout retries the same idempotency token. Repeating a completed request returns its recorded instance. The instance and AZ choice is fixed before a study starts.

```sh
python infra/aws/ec2/allocate.py --region us-west-2 --profile AWS_PROFILE_NAME \
  --b300-template lt-PRIMARY:1 --p5en-template lt-FALLBACK:1 \
  --state run_artifacts/ec2-allocation.json
meftune plan --experiment sft_evaluate -- deployment=ec2_b300
```

Start the persistent container on the selected host with `infra/aws/ec2/start-runtime.sh sha256:IMAGE_ID`. Use the returned allocation profile and its corresponding image. The script verifies the image ID and the data mount. When the DLAMI instance-store filesystem is mounted at `/opt/dlami/nvme`, training ranks save there. After every rank closes its shards, the trainer seals immutable links and resumes. A CPU thread copies the snapshot to retained EBS, flushes it and atomically exposes it to the publisher. The existing publisher commits native and Hugging Face manifests to S3. Recovery on a replacement host uses complete durable checkpoints. Set `MEFTUNE_EC2_NVME_MOUNT` to another instance-store mount or an empty string to select direct EBS saves. Each staged checkpoint records its CPU copy time in `staging.json`.

Place the study bindings at `/data/meftune/bindings.json` and supply S3 manifest references or files present on the data volume. Run the controller once inside this container. For example, the following is a **later submission** of one tuning candidate.

```sh
docker exec meftune-controller meftune study --sweep nemotron_4b \
  --candidate 11 --bindings /data/meftune/bindings.json --root /data/meftune/studies/4b-b300 \
  -- deployment=ec2_b300 run_root=/data/meftune/runs artifact_root=s3://PROJECT_BUCKET/runs
```

SFT owns all eight GPUs with three accumulation steps at microbatch one. The worker agent exits before the next stage can acquire the GPU lock. The registered trial decodes its final HF export on all eight GPUs and grades on CPU. The full campaign refit evaluates the retained exports from its checkpoint index on the development panel. Full SFT reuses the tuning and development data, so this panel is a training-overlap diagnostic for the refit. Use the separately registered locked benchmarks for final accuracy claims. A training-only experiment still ends at its declared final stage.

The supervisor records hardware and generation under each stage attempt. It checks the pinned runtime, IMDSv2 instance type and observed GPUs before GPU work. The CPU checkpoint publisher runs alongside SFT and can reattach after a controller restart. A Spot notice requests a coordinated save. On abrupt loss attach the retained volume to a compatible replacement in its AZ, start the same image, and repeat the campaign command or `meftune resume RUN_ID --run-root /data/meftune/runs`. A new host boot reopens the same attempt and SFT restores its latest committed native checkpoint. With no committed native save it replays from its stage input. Cross-AZ recovery also requires restoring controller/study state and the workspace. A sole model export does not contain that state. [Spot prices and tuning budget](../../../research/nemotron_4b/EC2_SPOT_BUDGET.md)


## Experiment tracking

Every research pipeline logs its stage status, committed manifest references and aggregate metrics to W&B project `meftune2`. The controller owns one pipeline record, and each SFT attempt has a detailed training stream in the same run group. The run ID links evaluation-only jobs, training attempts and their local artifacts. Launch with W&B credentials available to the controller and its workers. Use `tracking.enabled=false` only for an explicitly untracked run. If the service is unavailable at startup, `wandb-offline.json` records the SDK directory to upload with `wandb sync <directory>` once connectivity returns. The controller also writes `tracking/summary.json` in the run workspace.
