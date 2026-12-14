"""Acquire one Spot host from versioned launch templates. Default mode prints the requests."""

import argparse
import json
import re
import uuid
from dataclasses import asdict
from pathlib import Path

from botocore.exceptions import ClientError

from meftune.artifacts.store import write_json
from meftune.configuration.compose import compose_experiment
from meftune.infrastructure.local import RunError, exclusive


def target(name, template):
    template_id, version = template.split(":")
    if not re.fullmatch(r"lt-[0-9a-f]+", template_id) or not re.fullmatch(
        r"[1-9][0-9]*", version
    ):
        raise ValueError(
            "Use a launch template ID and a numeric version, e.g. lt-0123:4"
        )
    profile = compose_experiment("sft_only", [f"deployment={name}"]).deployment
    if profile.backend != "ec2_single":
        raise ValueError("Expected a standalone EC2 profile")
    return {
        "profile": name,
        "hardware": asdict(profile.ec2),
        "template": template_id,
        "version": version,
    }


def allocate(client, state_file, identity, targets):
    """Remember the selected candidate before issuing RunInstances. A timeout retries its token."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    selection = {"identity": identity, "targets": targets}
    with exclusive(state_file.with_suffix(".lock")):
        if state_file.exists():
            state = json.loads(state_file.read_bytes())
            if state["selection"] != selection:
                raise RunError("A pending or completed allocation has different inputs")
        else:
            state = {"selection": selection, "token": uuid.uuid4().hex, "denied": []}
            write_json(state_file, state)
        if "instance" in state:
            return state["instance"]
        for index in range(len(state["denied"]), len(targets)):
            choice = targets[index]
            try:
                result = client.run_instances(
                    LaunchTemplate={
                        "LaunchTemplateId": choice["template"],
                        "Version": choice["version"],
                    },
                    InstanceType=choice["hardware"]["instance_type"],
                    MinCount=1,
                    MaxCount=1,
                    ClientToken=f"{state['token']}-{index}",
                    InstanceMarketOptions={
                        "MarketType": "spot",
                        "SpotOptions": {
                            "SpotInstanceType": "one-time",
                            "InstanceInterruptionBehavior": "terminate",
                        },
                    },
                    MetadataOptions={"HttpTokens": "required"},
                    TagSpecifications=[
                        {
                            "ResourceType": "instance",
                            "Tags": [
                                {"Key": "meftune:allocation", "Value": state["token"]}
                            ],
                        }
                    ],
                )
            except ClientError as exc:
                code = exc.response["Error"]["Code"]
                if code not in {
                    "InsufficientInstanceCapacity",
                    "InsufficientHostCapacity",
                    "UnfulfillableCapacity",
                }:
                    raise
                state["denied"].append({"profile": choice["profile"], "error": code})
                write_json(state_file, state)
                continue
            (instance,) = result["Instances"]
            state["instance"] = {
                "instance_id": instance["InstanceId"],
                "profile": choice["profile"],
                "instance_type": choice["hardware"]["instance_type"],
            }
            write_json(state_file, state)
            return state["instance"]
        raise RunError("Spot capacity exhausted for the supplied templates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--profile", help="AWS credential profile")
    parser.add_argument("--b300-template", help="lt-ID:VERSION")
    parser.add_argument("--p5en-template", help="lt-ID:VERSION for the fallback")
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument(
        "--allocate", action="store_true", help="Issue a billable EC2 request"
    )
    args = parser.parse_args()
    if not (args.b300_template or args.p5en_template):
        parser.error("Provide at least one numbered launch template")
    targets = []
    if args.b300_template:
        targets.append(target("ec2_b300", args.b300_template))
    if args.p5en_template:
        targets.append(target("ec2_p5en", args.p5en_template))
    if args.allocate:
        import boto3

        session = boto3.Session(profile_name=args.profile, region_name=args.region)
        identity = {
            "account": session.client("sts").get_caller_identity()["Account"],
            "region": args.region,
        }
        print(
            json.dumps(
                allocate(session.client("ec2"), args.state, identity, targets), indent=2
            )
        )
    else:
        print(
            json.dumps(
                {"region": args.region, "spot_targets_in_order": targets}, indent=2
            )
        )
