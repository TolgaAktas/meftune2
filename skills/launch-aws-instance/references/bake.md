# Bake an EC2 release once

Keep a small JSON record on persistent operator storage per project, hardware target and region. The following values illustrate the format. Use observed IDs when publishing. For containerized ML jobs also record `runtime_id` (full Docker image ID), `revision` (full Git SHA), and the path to the qualification receipt.

```json
{
  "account": "123456789012",
  "region": "us-west-2",
  "ami_owner": "123456789012",
  "ami_id": "ami-0123456789abcdef0",
  "template_id": "lt-0123456789abcdef0",
  "template_version": 3,
  "architecture": "x86_64",
  "instance_type": "p6-b300.48xlarge",
  "market": "spot"
}
```

1. Resolve the approved parent AMI by region, owner, architecture, OS and target GPU driver. Record the concrete ID. Provision a **disposable builder** with adequate root EBS and access via the approved instance profile. Build once per distinct driver/runtime family. For MEFTune use the [target-specific build](meftune.md). Put Docker's data root and the installed runtime on the root EBS. Verify their backing mount with `docker info --format '{{.DockerRootDir}}'` and `findmnt -T`. Software on instance-store NVMe disappears on a fresh boot.
2. Install the pinned runtime, host driver/toolkit and project launch files on the builder. Stage only committed project inputs. Keep private keys, W&B/HF tokens, personal AWS profiles, training data and checkpoints outside the image. Clean builder-specific credentials, temporary archives, shell/cloud-init history and per-instance identity using the parent image's documented image-preparation procedure. Confirm SSM or the approved SSH mechanism will initialize on a fresh host.
3. Before snapshotting, verify the account and root-only EBS attachment. EC2 snapshots attached EBS volumes in CreateImage. Name the release uniquely by project, target and immutable build identity. If a previous create timed out, look up the exact name under `--owners self`, reconcile the source instance ID and state, and wait on that AMI. A failed image requires investigation.
4. Run the following on the **operator** machine for a requested bake. The default EC2 reboot gives the filesystem a consistent snapshot. Preserve the returned ID and wait for `available`. Report any still-billable builder or snapshot at handoff. [AWS EBS-backed image creation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/creating-an-ami-ebs.html)

```bash
set -eu
ec2=(aws --profile "$AWS_PROFILE" --region "$REGION" ec2)
[[ "$(aws --profile "$AWS_PROFILE" --region "$REGION" sts get-caller-identity --query Account --output text)" == "$ACCOUNT" ]]
builder=$("${ec2[@]}" describe-instances --instance-ids "$BUILDER_ID" \
  --query 'Reservations[0].Instances[0]' --output json)
jq -e '.RootDeviceType == "ebs" and
  ([.BlockDeviceMappings[] | select(.Ebs) | .DeviceName] == [.RootDeviceName])' <<<"$builder" >/dev/null
ami=$("${ec2[@]}" create-image --instance-id "$BUILDER_ID" --name "$RELEASE_NAME" \
  --query ImageId --output text)
echo "$ami"
"${ec2[@]}" wait image-available --image-ids "$ami"
```

5. Create a **numbered** launch template version from the approved network/IAM/storage template. Set its literal ImageId to the candidate AMI. For example, use `ec2 create-launch-template-version --launch-template-id "$TEMPLATE_ID" --source-version "$SOURCE_VERSION" --launch-template-data "$(jq -nc --arg id "$ami" '{ImageId:$id}')"`. For a first template use `create-launch-template` with the approved site settings. Verify the effective AMI root device name, subnet/AZ, access rules, project tags and deletion policies. In another region, copy/share the image as authorized, wait for availability and record the destination IDs.
6. Boot one fresh candidate through that exact numbered version, perform the project's workload smoke and record the results alongside the release. Publish the qualified record to the operator's persistent release location. Reuse it for subsequent launches. Make a new version when the baked dependencies, driver or packaged project code change. Keep existing versions addressable for resume.
