---
name: launch-aws-instance
description: Launch or restart an AWS EC2 project host from a versioned prebuilt AMI, or bake and qualify a reusable image release. Supports single-host ML jobs and MEFTune GPU profiles.
---

# Launch AWS Instance

Identify the requested operation (preview, bake, new host, restart existing host) and the project checkout. Use the named AWS profile and region from the request or project. Match the STS account to the release. For an expired SSO session use the selected profile's login. Keep secrets on the operator machine or obtain them at runtime through the instance role.

**Preview or select a release.** Read the project's release record. It binds account, region, hardware, market, AMI owner/ID and a numeric launch-template version. A containerized project can also pin its runtime image ID and source revision. See the [release record and image workflow](references/bake.md) for the fields and the first build. Run the helper relative to the installed skill directory. Its default mode is offline. Use a Python with boto3 for the read-only AWS check.

```sh
python scripts/check_release.py "$RELEASE_FILE"
python scripts/check_release.py "$RELEASE_FILE" --live --profile "$AWS_PROFILE"
```

**New host.** Use the requested market and project-authorized release. If region selection depends on price, query live Spot price history for each feasible AZ and account for access to retained storage. For MEFTune, follow [its allocator and host handoff](references/meftune.md). For other projects use a single EC2 RunInstances request. Set the following variables from the validated record. Use a unique client token saved in the operator's run receipt before submission. On retry use the identical request, account, region, placement and token. Reconcile an ambiguous response by describing instances with its client-token filter before considering another request. Record the returned instance ID.

```bash
market_args=()
if [[ "$MARKET" == spot ]]; then
  market_args=(--instance-market-options '{"MarketType":"spot"}')
fi
aws --profile "$AWS_PROFILE" --region "$REGION" ec2 run-instances \
  --launch-template "LaunchTemplateId=$TEMPLATE_ID,Version=$VERSION" \
  --instance-type "$INSTANCE_TYPE" --count 1 --client-token "$CLIENT_TOKEN" \
  --metadata-options HttpTokens=required "${market_args[@]}" \
  --query 'Instances[0].InstanceId' --output text
```

**Restart.** Describe the identified instance and verify account, region, AMI, instance type, project tags and market against the requested release. For a running host continue to readiness. For a pending host wait. For a stopped, startable instance use `ec2 start-instances --instance-ids "$INSTANCE_ID"` in the same profile and region. Check Spot request type before promising a restart. A one-time Spot termination requires replacement. Report a terminal state and reconcile its retained storage before making a replacement request.

**Readiness.** Wait for EC2 running and status checks, then verify SSM connectivity or use the configured SSH access. A private host can use SSM without a public IP. Identify retained EBS by volume ID and filesystem UUID before mounting. Verify the runtime, expected devices, project entry point and durable output path from inside the host. Routine startup uses the baked software. Keep shared model/data caches on retained storage. Return instance ID, AZ, market, AMI, template version, runtime, access command, and mounted storage. Report the last successful check if setup fails. Starting an instance and submitting a training job are distinct operations.
