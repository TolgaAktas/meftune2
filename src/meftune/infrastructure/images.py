"""Build region-scoped ECR containers and ParallelCluster AMIs from fingerprinted inputs."""

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from meftune.artifacts.store import digest, encoded, write_json
from meftune.infrastructure.local import RunError


def context_files(root):
    files = [
        root / "pyproject.toml",
        root / "infra/aws/images/Dockerfile",
        root / "infra/aws/images/runtime.lock",
        root / "infra/aws/images/b300-ptxas.lock",
        root / "infra/aws/images/flash-attn4-cu12.lock",
    ]
    files.extend(p for p in (root / "infra/aws/images/b300-fla").rglob("*") if p.is_file())
    for path in ["src/meftune", "configs", "vendor/trl"]:
        files.extend(
            f
            for f in (root / path).rglob("*")
            if f.is_file() and "__pycache__" not in f.parts and f.suffix in (".py", ".yaml", ".md", "")
        )
    return sorted(files)


def shell(argv, *, data=None, env=None):
    result = subprocess.run(argv, input=data, capture_output=True, env=env, check=False)
    if result.returncode:
        raise RunError(f"{argv[0]} failed: {result.stderr.decode()[-1500:]}")
    return result.stdout.decode().strip()


def image_build(spec_path, out, *, preview=False, containers_only=False):
    import boto3

    cfg = OmegaConf.to_container(OmegaConf.load(spec_path), resolve=True)
    root = Path(spec_path).resolve().parents[3]
    files = context_files(root)
    hashes = {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in files}
    fingerprint = digest(encoded([cfg, hashes]))
    region = cfg["region"]
    account = cfg["account"]
    registry = f"{account}.dkr.ecr.{region}.amazonaws.com"
    if not re.fullmatch("ami-[a-f0-9]+", cfg["parent_ami"]):
        raise RunError("Set the regional pinned parent AMI")
    builds = {role: f"meftune2-{role}-{fingerprint[:12]}" for role in ["cpu", "gpu"]}
    if preview:
        return {"fingerprint": fingerprint, "image_ids": builds, "region": region, "file_count": len(files)}
    session = boto3.Session(region_name=region, profile_name=cfg.get("profile"))
    if session.client("sts").get_caller_identity()["Account"] != account:
        raise RunError("Image account mismatch")
    if not containers_only and str(cfg["parallelcluster"]) not in shell(["pcluster", "version"]):
        raise RunError("ParallelCluster version mismatch")
    ecr = session.client("ecr")
    s3 = session.client("s3")
    env = dict(os.environ, AWS_REGION=region, AWS_DEFAULT_REGION=region)
    if profile := cfg.get("profile"):
        env["AWS_PROFILE"] = profile
        for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
            env.pop(key, None)
    import base64

    auth = ecr.get_authorization_token()["authorizationData"][0]["authorizationToken"]
    user, password = base64.b64decode(auth).split(b":", 1)
    shell(
        ["docker", "login", "--username", user.decode(), "--password-stdin", registry],
        data=password,
        env=env,
    )
    release = {
        "fingerprint": fingerprint,
        "account": account,
        "region": region,
        "containers": {},
        "amis": {},
    }
    repo = cfg["repository"]
    try:
        ecr.describe_repositories(repositoryNames=[repo])
    except ecr.exceptions.RepositoryNotFoundException:
        ecr.create_repository(repositoryName=repo, imageTagMutability="IMMUTABLE")
    with TemporaryDirectory() as tmp:
        build = Path(tmp)
        for file in files:
            dest = build / file.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
        for role, image_id in builds.items():
            tag = f"{role}-{fingerprint}"

            def get_digest(tag=tag):
                return ecr.describe_images(repositoryName=repo, imageIds=[{"imageTag": tag}])[
                    "imageDetails"
                ][0]["imageDigest"]

            try:
                checksum = get_digest()
            except ecr.exceptions.ImageNotFoundException:
                shell(
                    [
                        "docker",
                        "buildx",
                        "build",
                        "--platform",
                        "linux/amd64",
                        "--push",
                        "--build-arg",
                        "BASE=" + cfg[role + "_base"],
                        "--build-arg",
                        "ROLE=" + role,
                        "-t",
                        registry + "/" + repo + ":" + tag,
                        "-f",
                        str(build / "infra/aws/images/Dockerfile"),
                        str(build),
                    ],
                    env=env,
                )
                checksum = get_digest()
            image = f"{registry}/{repo}@{checksum}"
            release["containers"][role] = image
            if containers_only:
                continue
            bootstrap = """#!/bin/bash
set -euo pipefail
apt-get update
apt-get install -y docker.io python3-venv
systemctl enable --now docker
usermod -aG docker ubuntu
"""
            bootstrap += f"aws ecr get-login-password --region {shlex.quote(region)} | docker login --username AWS --password-stdin {shlex.quote(registry)}\n"
            bootstrap += f"docker pull {shlex.quote(image)}\n"
            if role == "gpu":
                bootstrap += "command -v nvidia-ctk\nnvidia-ctk runtime configure --runtime=docker\nsystemctl restart docker\n"
            if role == "cpu":
                bootstrap += f'cid=$(docker create {shlex.quote(image)})\ndocker cp "$cid:/opt/wheels" /opt/meftune-wheels\ndocker rm "$cid"\npython3 -m venv /opt/meftune-controller\n/opt/meftune-controller/bin/pip install /opt/meftune-wheels/*.whl boto3 optuna\nln -sf /opt/meftune-controller/bin/meftune /usr/local/bin/meftune\n'
            bootstrap += "docker logout " + shlex.quote(registry) + "\n"
            key = f"images/{fingerprint}/{role}.sh"
            s3.put_object(Bucket=cfg["asset_bucket"], Key=key, Body=bootstrap.encode())
            conf = {
                "Region": region,
                "Image": {"RootVolume": {"Size": cfg["root_gib"], "Encrypted": True}},
                "Build": {
                    "ParentImage": cfg["parent_ami"],
                    "InstanceType": cfg[role + "_builder"],
                    "Installation": {
                        "NvidiaSoftware": {"Enabled": role == "gpu"},
                        "LustreClient": {"Enabled": True},
                    },
                    "Components": [{"Type": "script", "Value": f"s3://{cfg['asset_bucket']}/{key}"}],
                    "Iam": {
                        "AdditionalIamPolicies": [
                            {"Policy": "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"}
                        ]
                    },
                },
            }
            config = build / (role + ".yaml")
            config.write_text(OmegaConf.to_yaml(conf))
            desc = ["pcluster", "describe-image", "--image-id", image_id, "--region", region]
            try:
                shell(desc, env=env)
                exists = True
            except RunError as exc:
                if not any(k in str(exc).lower() for k in ("not found", "does not exist", "notfound")):
                    raise
                exists = False
            if not exists:
                shell(
                    [
                        "pcluster",
                        "build-image",
                        "--image-id",
                        image_id,
                        "--region",
                        region,
                        "-c",
                        str(config),
                    ],
                    env=env,
                )
            while True:
                info = json.loads(shell(desc, env=env))
                status = info["imageBuildStatus"]
                if status == "BUILD_COMPLETE":
                    release["amis"][role] = info["ec2AmiInfo"]["amiId"]
                    break
                if status != "BUILD_IN_PROGRESS":
                    raise RunError(f"{image_id}: {status}")
                time.sleep(20)
    write_json(out, release)
    return release
