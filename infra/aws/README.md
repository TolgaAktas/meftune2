# Regional release and stage allocations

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
