# MEFTune single-host handoff

Run these steps from the MEFTune checkout. Read `infra/aws/ec2/README.md` for the current deployment and recovery contract.

- Build the committed checkout on Linux amd64 using `infra/aws/ec2/build-runtime.sh b300` or `p5en`. Capture the Docker image ID and Git revision per target. When moving the image to a clean builder, use `docker save` / `docker load` and verify `docker image inspect` returns that exact ID. Install `infra/aws/ec2/start-runtime.sh` from the same revision at `/opt/meftune-host/start-runtime.sh` on the builder. Store the runtime and launcher on its root EBS. Bake the AMI using the [image workflow](bake.md). A Docker build alone produces no EC2 AMI.
- Qualify the candidate on the actual hardware. Check all eight GPUs. Inside the container run `python /build/infra/aws/images/qualify_attention.py flash_attention_4` on B300 or use `flash_attention_3` on P5en. Record the BF16 forward/backward result, the DeepSpeed training step, HF export/reload and post-fit decoding. Record the target, revision, runtime ID, AMI ID and qualification result together. Conditionally prewarm pinned model files on the retained data volume once.
- For each available qualified release use the skill's read-only live check. Prefer `p6-b300.48xlarge` and use `p5en.48xlarge` on definitive capacity failure. Supply only operator-approved candidates in one region. An existing EBS volume constrains both candidates to its AZ. Within a matched comparison keep the selected profile fixed. The project allocator owns Spot submission and retries.

```sh
python infra/aws/ec2/allocate.py --profile "$AWS_PROFILE" --region "$REGION" \
  --b300-template "$B300_TEMPLATE" --p5en-template "$P5EN_TEMPLATE" \
  --state "$ALLOCATION_RECEIPT"
```

The variables ending in `_TEMPLATE` contain `lt-ID:NUMBER`. Omit an unavailable target's flag. The default prints the plan. Add `--allocate` for an authorized new host and reuse that same durable receipt on retry. Describe its returned instance and match the selected profile to its release record. A receipt for a terminated instance identifies the old allocation. A deliberately requested replacement uses a new receipt and the prior study workspace.

On the host, verify that `/data/meftune` is mounted from the intended retained EBS volume before starting the controller. For a fresh host run `/opt/meftune-host/start-runtime.sh "$RUNTIME_ID"`. If `meftune-controller` exists, inspect its image ID, bind source/destination and GPU request against the release. Reuse a matching running container or start the matching stopped container. Reconcile a mismatch before touching it. Verify `docker exec meftune-controller nvidia-smi -L` and `docker exec meftune-controller meftune --help`. Preserve the mounted data, run receipts and checkpoint state. One controller owns the pipeline. SFT uses eight ranks and generative evaluation follows training.
