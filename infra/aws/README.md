# Regional release and stage allocations

Use a single eight-GPU EC2 instance for the campaign. The primary profile is `ec2_b300` and the fallback is `ec2_p5en`. The instructions below describe the legacy ParallelCluster path. [Standalone EC2 runbook](ec2/README.md)

## Existing ParallelCluster deployment

The controller runs on the ParallelCluster head node. Submit from a checkout mounted on shared FSx with an absolute run root on that mount. The Slurm CPU queue runs data preparation and grading. Each SFT or offline decoding job requests its own GPU allocation. One torchrun agent starts on each host, and only global rank zero closes the stage outputs. The controller reads the completed output inventory and publishes it to the configured S3 prefix.

Build from the checkout on a Linux Docker Buildx builder with ECR push permission and the pinned ParallelCluster CLI. Set `MEFTUNE_PARENT_AMI` to the chosen regional Ubuntu 24.04 x86_64 parent and `MEFTUNE_IMAGE_BUCKET` to an image-build bucket. The release spec defaults to the project SSO profile, us-east-1 and 512 GiB encrypted root volumes. Edit the regional spec if the deployment uses another region. The image builder and compute instances need access to the release assets and the project artifact bucket.

```sh
meftune image build --spec infra/aws/images/release.yaml --plan
meftune image build --spec infra/aws/images/release.yaml --output /fsx/releases/meftune.json
```

The first command prints a fingerprint and image IDs. The second builds the runtime containers, publishes immutable ECR digests and waits for both regional AMIs. Provision with the CPU/GPU AMI IDs from that release. Set the region, subnet, existing FSx ID, key pair and scoped artifact bucket referenced by `cluster.yaml`, then render it through OmegaConf before passing it to ParallelCluster. Supply a subnet with access to S3/ECR, FSx networking, and the selected GPU capacity. Verify the host/container driver, FA3 and DeltaNet kernels and a two-host collective on the target release before training the 4B campaign.

```sh
python -c 'from omegaconf import OmegaConf as O; O.save(O.load("infra/aws/cluster.yaml"), "/tmp/meftune-cluster.yaml", resolve=True)'
pcluster create-cluster --cluster-name meftune2 --cluster-configuration /tmp/meftune-cluster.yaml
```

On the head node, compose a job using `deployment.backend=slurm`, `deployment.image_release=/fsx/releases/meftune.json`, an absolute `run_root`, and its S3 `artifact_root`. Use `meftune submit --experiment NAME -- ...` to detach the controller. Use `status` and `resume` against the same run root. A study executes the same stage allocator when given the Slurm overrides. Durable checkpoint jobs and prediction shards live on FSx. S3 stores the published native and portable model manifests selected by the job.

The generated GPU scripts use one network namespace per host and request every configured GPU on that host. The RL learner/rollout role launcher has a separate qualification ticket after the SFT comparison. The host requires Docker and the NVIDIA container runtime for GPU stages. An image build or cluster creation incurs AWS charges.

[AWS ParallelCluster image build](https://docs.aws.amazon.com/parallelcluster/latest/ug/pcluster.build-image-v3.html) · [Image builder configuration](https://docs.aws.amazon.com/parallelcluster/latest/ug/Build-v3.html) · [Slurm job allocation](https://slurm.schedmd.com/sbatch.html)

## Recovering a Spot SFT allocation

Deploy `spot-events.yaml` once in the cluster region. It creates the EC2 warning rule, a dedicated SQS queue, and a read/delete policy for the head node. Set `MEFTUNE_SPOT_READER_ARN` to the stack's `ReaderPolicyArn` before rendering the cluster. Set `deployment.spot_queue_url` to its `QueueUrl` in the experiment. The GPU container needs its instance identity from IMDSv2. The controllers sharing the queue must use the same FSx mount and inbox.

The head first writes each notice to FSx and then acknowledges SQS. The controller matches the instance ID and timestamp against the current Slurm allocation. At the next optimizer-step boundary, rank zero broadcasts the save request. All ranks close their checkpoint shards. Rank zero durably stages them on FSx and records the safe step. Training can continue as the CPU publisher uploads. The controller requeues the *whole* allocation once the handoff is safe or the warning grace period expires. A warning can arrive too late for a new save.

After an abrupt loss, Slurm can automatically requeue the batch job. If the job leaves the active queue, the controller checks the scheduler's recorded state. It can request a fallback requeue for a confirmed node loss or preemption while the job record remains available. The restart gets a fresh workspace, checks sealed checkpoint jobs from prior generations, finishes interrupted publications and restores the newest committed native state. A failure before the first completed save replays from the original model and seed. Application failures retain their diagnostics. [Slurm job state and requeue](https://slurm.schedmd.com/scontrol.html)

The local recovery drill starts two CPU ranks, kills one during a collective with the next checkpoint only partly written, and compares both replacement ranks' next sample, parameter, momentum, learning rate and RNG output against uninterrupted training. Regional EC2 interruption delivery, NCCL/DeepSpeed restart and the 4B SFT-to-inference handoff still require live qualification.

For the 16,384-token handoff check, the registered training roster contains one intact example of exactly that length, UUID `ultra_dsv4_cot_aops_rs1_000008586` at zero-based row 10029 in the pinned eligible source. The longest example in the 50,000-row tuning roster is 16,382 tokens. Select the boundary example from the full training roster for qualification and keep it out of the registered tuning order. Run the ordinary SFT and paired objectives on the pinned release, record the observed attention kernels and distributed reductions, then reload each committed HF export on a fresh inference allocation. Compare deterministic fixed-prefix logits with those captured in the training process and record the tolerance, maximum error and resulting dataset-owned grades.

## Checkpoint storage

The native policy retains the newest `s3_keep_last` committed durable steps, all explicitly pinned native steps and the final step. A newer durable native commit also makes older unpinned FSx-only backups eligible for removal. The publisher removes only the native payload identified by the run's own manifest. Each selected HF export has its own files and remains available for deferred evaluation. For an exact optimizer-state branch, add the step to `native.pin_steps` before training.

Managed native downloads acquire a reader record while copying and verifying files. Rotation defers to active readers, retains hashes and writes the retirement outcome to the checkpoint job. A reader that dies before releasing its record can retain a backup until its lease is reconciled. Native consumers need conditional write access to the availability record. After a reader finishes on a closed run, the controller can repeat the recorded policy with `meftune reconcile-checkpoints --queue PATH_TO_CHECKPOINT_JOBS`. On versioned S3 buckets, configure the project prefix's noncurrent-version lifecycle to bound charges for historical object versions. [S3 lifecycle for noncurrent versions](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)
