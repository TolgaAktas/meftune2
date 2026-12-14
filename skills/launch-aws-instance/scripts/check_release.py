"""Validate a pinned EC2 release locally or against its AWS account and template."""

import argparse
import json
import re
from pathlib import Path


def load_release(path):
    record = json.loads(path.read_text())
    patterns = {
        "account": r"[0-9]{12}",
        "region": r"[a-z][a-z0-9-]+-[0-9]+",
        "ami_id": r"ami-[0-9a-f]{8}(?:[0-9a-f]{9})?",
        "ami_owner": r"[0-9]{12}",
        "template_id": r"lt-[0-9a-f]+",
        "instance_type": r"[a-z0-9-]+\.[a-z0-9]+",
        "architecture": r"(?:x86_64|arm64)",
        "market": r"(?:spot|on-demand)",
    }
    for field, pattern in patterns.items():
        if not isinstance(record.get(field), str) or not re.fullmatch(
            pattern, record[field]
        ):
            raise ValueError(f"Missing or invalid {field}")
    if (
        type(record.get("template_version")) is not int
        or record["template_version"] < 1
    ):
        raise ValueError("template_version must be a positive integer")
    for field, pattern in (
        ("runtime_id", r"sha256:[a-f0-9]{64}"),
        ("revision", r"[a-f0-9]{40}"),
    ):
        if field in record and not re.fullmatch(pattern, str(record[field])):
            raise ValueError(f"Invalid {field}")
    return record


def verify(record, sts, ec2):
    if sts.get_caller_identity()["Account"] != record["account"]:
        raise ValueError("AWS caller account differs from release")
    images = ec2.describe_images(
        ImageIds=[record["ami_id"]], Owners=[record["ami_owner"]]
    )["Images"]
    if len(images) != 1:
        raise ValueError("Expected one visible AMI matching the release ID and owner")
    image = images[0]
    if (image["State"], image["Architecture"], image["RootDeviceType"]) != (
        "available",
        record["architecture"],
        "ebs",
    ):
        raise ValueError(
            "Expected an available EBS-backed AMI of the release architecture"
        )
    (template,) = ec2.describe_launch_template_versions(
        LaunchTemplateId=record["template_id"],
        Versions=[str(record["template_version"])],
    )["LaunchTemplateVersions"]
    data = template["LaunchTemplateData"]
    if (
        data.get("ImageId") != image["ImageId"]
        or data.get("InstanceType", record["instance_type"]) != record["instance_type"]
    ):
        raise ValueError("Launch template image or instance type differs from release")
    market = data.get("InstanceMarketOptions", {}).get("MarketType")
    if market and market != record["market"]:
        raise ValueError("Launch template market differs from release")
    return {
        "ami_id": image["ImageId"],
        "root_device": image["RootDeviceName"],
        "template": f"{record['template_id']}:{record['template_version']}",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument(
        "--live", action="store_true", help="Check STS, AMI and template (read only)"
    )
    parser.add_argument("--profile")
    args = parser.parse_args()
    release = load_release(args.release)
    if args.live:
        import boto3

        session = boto3.Session(
            profile_name=args.profile, region_name=release["region"]
        )
        print(
            json.dumps(
                verify(release, session.client("sts"), session.client("ec2")), indent=2
            )
        )
    else:
        print(json.dumps(release, indent=2))
