"""Fence checkpoint hydration against retirement of run-owned native payloads."""

import json
from contextlib import contextmanager
from time import time
from uuid import uuid4

from meftune.artifacts.store import ArtifactError, Conflict, encoded, relative


def change(store, update):
    key = "availability.json"
    while True:
        value, version = store.read_version(key)
        state = json.loads(value) if value else {"phase": "available", "readers": []}
        next_state = update(state)
        if next_state is None:
            return state
        try:
            store.cas(key, encoded(next_state), version)
            return next_state
        except Conflict:
            continue


@contextmanager
def native_reader(store, inventory):
    if not inventory.get("managed_native"):
        yield
        return
    reader = uuid4().hex

    def acquire(state):
        if state["phase"] != "available" or state.get("retire_requested"):
            raise ArtifactError(
                "Native checkpoint has been retired by its retention policy"
            )
        return {**state, "readers": [*state["readers"], reader]}

    change(store, acquire)
    try:
        yield
    finally:
        change(
            store, lambda s: {**s, "readers": [r for r in s["readers"] if r != reader]}
        )


def retire(store, inventory):
    if not inventory.get("managed_native"):
        return False

    def claim(state):
        if state["phase"] != "available":
            return None
        if state["readers"]:
            return (
                None
                if state.get("retire_requested")
                else {**state, "retire_requested": True}
            )
        return {**state, "phase": "retiring"}

    state = change(store, claim)
    if state["phase"] == "retired":
        return True
    if state["phase"] == "available":
        return False
    for entry in inventory["files"]:
        store.remove_file("files/" + relative(entry["path"]))
    change(
        store,
        lambda s: (
            {**s, "phase": "retired", "retired_at": time()}
            if s["phase"] == "retiring"
            else None
        ),
    )
    return True
