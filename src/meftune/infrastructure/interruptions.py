"""Route EC2 Spot events by instance and Slurm allocation generation on shared storage."""

import json
import os
import re
from datetime import datetime
from time import time
from urllib.request import Request, urlopen

from meftune.artifacts.checkpoints import await_publication, publish_job
from meftune.artifacts.manifest import ArtifactRef, load_ref
from meftune.artifacts.store import LocalStore, create_json, write_json


def collect(queue_url, inbox):
    import boto3

    sqs = boto3.client("sqs")
    response = sqs.receive_message(
        QueueUrl=queue_url, MaxNumberOfMessages=10, WaitTimeSeconds=0
    )
    for message in response.get("Messages", []):
        event = json.loads(message["Body"])
        if (
            event.get("source") != "aws.ec2"
            or event.get("detail-type") != "EC2 Spot Instance Interruption Warning"
        ):
            continue
        instance = event["detail"]["instance-id"]
        event_id = event["id"]
        if not re.fullmatch(r"i-[a-f0-9]+", instance) or not re.fullmatch(
            r"[\w-]+", event_id
        ):
            raise ValueError("Invalid EC2 interruption event")
        create_json(LocalStore(inbox), f"{instance}/{event_id}.json", event)
        sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=message["ReceiptHandle"])


def register_host(allocation):
    # Only the node's first worker reads its own instance identity (IMDSv2).
    if int(os.environ.get("LOCAL_RANK", "0")) != 0:
        return
    base = "http://169.254.169.254/latest/"
    with urlopen(
        Request(
            base + "api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        ),
        timeout=2,
    ) as r:
        token = r.read().decode()
    with urlopen(
        Request(
            base + "meta-data/instance-id", headers={"X-aws-ec2-metadata-token": token}
        ),
        timeout=2,
    ) as r:
        instance = r.read().decode()
    write_json(
        allocation / "hosts" / (instance + ".json"),
        {"instance": instance, "node": os.environ["SLURMD_NODENAME"], "start": time()},
    )


def respond(attempt, inbox, job, restarts, command, *, now=None, grace_seconds=75):
    now = time() if now is None else now
    allocation = attempt / "allocations" / str(restarts)
    request = allocation / "spot.json"
    if not request.exists():
        events = []
        for f in (allocation / "hosts").glob("*.json"):
            host = json.loads(f.read_bytes())
            for notice in (inbox / host["instance"]).glob("*.json"):
                event = json.loads(notice.read_bytes())
                issued = datetime.fromisoformat(
                    event["time"].replace("Z", "+00:00")
                ).timestamp()
                if issued >= host["start"] - 2:
                    events.append(
                        {"id": event["id"], "issued": issued, "node": host["node"]}
                    )
        if not events:
            return
        write_json(
            request,
            {
                "events": events,
                "deadline": min(e["issued"] for e in events) + grace_seconds,
            },
        )
    if (allocation / "requeued.json").exists():
        return
    if (
        not (allocation / "safe.json").exists()
        and now < json.loads(request.read_bytes())["deadline"]
    ):
        return
    # Reconcile an accepted request whose acknowledgement was lost during controller restart.
    live = command(["scontrol", "show", "job", "-o", job])
    match = re.search(r"\bRestarts=(\d+)\b", live)
    if not match:
        raise ValueError("Missing Slurm restart count")
    if int(match[1]) == restarts:
        command(["scontrol", "requeue", job])
    write_json(allocation / "requeued.json", {"job_id": job, "restart": restarts})


def recovery_checkpoint(attempt, generation, *, controller_owned=False):
    """Finish sealed FSx jobs, ignore unsealed saves, and recover highest compatible publication."""
    best = None
    for epoch in range(generation):
        queue = attempt / "allocations" / str(epoch) / "checkpoint_jobs"
        for path in sorted(queue.glob("*"), reverse=True):
            if not (path / "job.json").is_file():
                continue
            entry = await_publication(path) if controller_owned else publish_job(path)
            if "native_retired" in entry:
                continue
            ref = ArtifactRef(**entry["native"])
            load_ref(ref)
            if best is None or (entry["step"], epoch) > best[:2]:
                best = (entry["step"], epoch, entry)
            break
    return best[2] if best else None


def recover_node_loss(attempt, job, max_restarts, command):
    """Reconcile Slurm's automatic requeue before retrying a confirmed lost node."""
    live = command(["scontrol", "show", "job", "-o", job])
    state = re.search(r"\bJobState=(\w+)", live)
    generation = re.search(r"\bRestarts=(\d+)", live)
    if not state or not generation:
        return False
    if state[1] in {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "REQUEUED"}:
        return True
    restart = int(generation[1])
    if state[1] not in {"NODE_FAIL", "PREEMPTED"} or restart >= max_restarts:
        return False
    receipt = attempt / "allocations" / str(restart) / "requeued.json"
    if receipt.exists():
        return False
    command(["scontrol", "requeue", job])
    write_json(receipt, {"job_id": job, "restart": restart, "reason": state[1]})
    return True
