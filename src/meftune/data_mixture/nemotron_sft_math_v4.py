"""Tool-free Nemotron-SFT-Math-v4 reasoning demonstrations."""

import re
from dataclasses import dataclass

from meftune.artifacts.store import digest, encoded
from meftune.configuration.schema import DatasetConfig
from meftune.data_mixture.base import DatasetAdapter
from meftune.data_mixture.schema import ExcludedRecord, NormalizedRecord, SourceRecord

_TOOL_MARKUP = re.compile(r"</?tool_(?:call|response)(?:\s[^>]*)?>", re.IGNORECASE)


@dataclass
class NemotronSFTConfig(DatasetConfig):
    response_subset: str = "cot"


class NemotronSFTMath(DatasetAdapter[NemotronSFTConfig]):
    settings_type = NemotronSFTConfig

    def normalize(self, row):
        s = self.settings
        uid = row.get("uuid")
        if not isinstance(uid, str) or not uid.strip():
            raise ExcludedRecord(uid, "missing_uuid")
        if row.get("subset") != s.response_subset:
            raise ExcludedRecord(uid, "excluded_subset")
        if row.get("tools"):
            raise ExcludedRecord(uid, "tool_schema")
        for name in ("source", "license", "dataset", "problem"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ExcludedRecord(uid, f"missing_{name}")
        raw = row.get("messages")
        if not isinstance(raw, list) or not raw:
            raise ExcludedRecord(uid, "missing_messages")
        messages = []
        for m in raw:
            if not isinstance(m, dict):
                raise ExcludedRecord(uid, "invalid_message")
            role = m.get("role")
            if role in ("tool", "function") or any(
                m.get(key) for key in ("tool_calls", "tool_call_id", "function_call", "tools")
            ):
                raise ExcludedRecord(uid, "tool_use")
            content, reasoning = m.get("content"), m.get("reasoning_content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                raise ExcludedRecord(uid, "non_text_message")
            if reasoning is not None and (role != "assistant" or not isinstance(reasoning, str)):
                raise ExcludedRecord(uid, "invalid_reasoning")
            if _TOOL_MARKUP.search(content) or (reasoning and _TOOL_MARKUP.search(reasoning)):
                raise ExcludedRecord(uid, "tool_markup")
            msg = {"role": role, "content": content}
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            messages.append(msg)
        roles = [m["role"] for m in messages]
        turns = roles[1:] if roles[0] == "system" else roles
        if (
            not turns
            or turns[-1] != "assistant"
            or any(role != ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(turns))
        ):
            raise ExcludedRecord(uid, "invalid_turn_order")
        if not messages[-1]["content"].strip() or not messages[-1].get("reasoning_content", "").strip():
            raise ExcludedRecord(uid, "incomplete_demonstration")
        source = SourceRecord(
            adapter=s._target_,
            dataset_path=s.dataset_path,
            revision=s.revision,
            hf_subset=s.hf_subset,
            split=s.hf_split,
            uuid=uid,
            source=row["source"],
            dataset=row["dataset"],
            subset=row["subset"],
            license=row["license"],
            url=row.get("url"),
            user_url=row.get("user_url"),
            username=row.get("username"),
        )
        sample_id = digest(encoded([s.dataset_path, s.hf_subset, s.hf_split, uid]))
        return NormalizedRecord(
            sample_id,
            self.problem_key(row["problem"]),
            row["problem"],
            source,
            messages,
            {"expected_answer": row.get("expected_answer")},
        )

    def render_inputs(self, record, *, training):
        if training:
            return [dict(m) for m in record.messages]
        # Generation starts from the source's initial question and optional system instruction.
        first_user = next(i for i, m in enumerate(record.messages) if m["role"] == "user")
        return [dict(m) for m in record.messages[: first_user + 1]]

    def evaluate(self, records):
        raise ValueError("Nemotron SFT has no configured grading protocol")
