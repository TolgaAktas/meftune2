"""Small CPU stages for exercising the artifact and recovery contracts."""

from pathlib import Path

from meftune.artifacts.store import write_json
from meftune.orchestration.contracts import StageResult


class WriteText:
    def run(self, context, inputs):
        output = Path(context.workspace) / "payload"
        output.mkdir()
        (output / "message.txt").write_text(context.stage.text, encoding="utf-8")
        return StageResult({"text": "payload"}, {"records": 1})


class ReadText:
    def run(self, context, inputs):
        (source,) = inputs.artifacts["source"]
        output = Path(context.workspace) / "receipt"
        text = (Path(source.local_path) / "message.txt").read_text(encoding="utf-8")
        write_json(output / "receipt.json", {"text": text, "input_digest": source.digest})
        return StageResult({"receipt": "receipt"}, {"records": 1})
