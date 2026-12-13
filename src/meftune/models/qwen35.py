"""Qwen text rendering. Use the snapshot's own template and fast tokenizer."""

import re
from functools import lru_cache

from meftune.models.base import ModelAdapter, RenderedInput, TokenSpan

# Only inspect template-generated skeletons. User text can contain these same strings.
_LAYOUT = re.compile(
    r"<\|im_start\|>(system|user|assistant)\n|MEFTUNE_FIELD_(\d+)_(content|reasoning_content)_"
)


class Qwen35Renderer:
    def __init__(self, tokenizer):
        if not tokenizer.is_fast or not tokenizer.chat_template:
            raise ValueError("Qwen rendering requires a fast tokenizer with a chat template")
        self.tokenizer = tokenizer
        self._layout = lru_cache(maxsize=64)(self._build_layout)

    def _template(self, messages, generation):
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation)

    def count_tokens(self, messages, *, generation=False):
        if isinstance(messages, str):
            return len(self.tokenizer(messages, add_special_tokens=False, truncation=False)["input_ids"])
        ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=generation,
            return_dict=False,
            truncation=False,
            padding=False,
        )
        return len(ids)

    def _build_layout(self, shape, generation):
        # Preserve the template's role and empty-field branches. Placeholders locate source text
        # independently of repeated words, literal control strings and BPE token boundaries.
        marked = []
        for i, (role, content, reasoning) in enumerate(shape):
            entry = {"role": role, "content": f"MEFTUNE_FIELD_{i}_content_" if content else ""}
            if reasoning is not None:
                entry["reasoning_content"] = f"MEFTUNE_FIELD_{i}_reasoning_content_" if reasoning else ""
            marked.append(entry)
        return self._template(marked, generation)

    def render(self, messages, *, generation=False):
        if not messages:
            raise ValueError("Expected text messages")
        fields = []
        for m in messages:
            if (
                m.get("role") not in {"system", "user", "assistant"}
                or not isinstance(m.get("content"), str)
                or m.get("tool_calls")
                or m.get("tool_call_id")
            ):
                raise ValueError("Expected text-only system, user or assistant messages")
            content = m["content"].strip()
            reasoning = m.get("reasoning_content")
            if reasoning is not None and not isinstance(reasoning, str):
                raise ValueError("Expected reasoning_content to be text")
            if m["role"] == "assistant" and reasoning is None and "</think>" in content:
                # Same legacy inline-reasoning split as the upstream Qwen template.
                reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                content = content.rsplit("</think>", 1)[1].lstrip("\n")
            fields.append(
                {
                    "role": m["role"],
                    "content": content,
                    "reasoning_content": reasoning.strip() if reasoning is not None else None,
                }
            )
        shape = tuple(
            (
                m["role"],
                bool(m["content"]),
                None if m["reasoning_content"] is None else bool(m["reasoning_content"]),
            )
            for m in fields
        )
        layout = self._layout(shape, generation)
        text = self._template(messages, generation)
        char_spans = []
        offset = 0
        role = "system"

        def append(value, section):
            nonlocal offset
            if value:
                if not text.startswith(value, offset):
                    raise ValueError("Qwen template could not align source fields with rendered text")
                offset += len(value)
                char_spans.append((offset, role, section))

        cursor = 0
        for match in _LAYOUT.finditer(layout):
            append(layout[cursor : match.start()], "control")
            header, i, field = match.groups()
            if header:
                role = header
                append(match.group(), "control")
            else:
                append(fields[int(i)][field], "content" if field == "content" else "reasoning")
            cursor = match.end()
        append(layout[cursor:], "control")
        if offset != len(text):
            raise ValueError("Qwen template left unaligned text")
        tokens = self.tokenizer(
            text, add_special_tokens=False, truncation=False, padding=False, return_offsets_mapping=True
        )
        spans = []
        index = 0
        for pos, (start, end) in enumerate(tokens["offset_mapping"]):
            while char_spans[index][0] <= start:
                index += 1
            limit, role, section = char_spans[index]
            # Treat a BPE token that straddles framing and content conservatively as control.
            if end > limit:
                section = "control"
            if spans and (spans[-1].role, spans[-1].section) == (role, section):
                continue
            spans.append(TokenSpan(pos, 0, role, section))
        ids = tokens["input_ids"]
        spans = [
            TokenSpan(s.start, spans[i + 1].start if i + 1 < len(spans) else len(ids), s.role, s.section)
            for i, s in enumerate(spans)
        ]
        return RenderedInput(text, ids, spans)


class Qwen35Model(ModelAdapter):
    def renderer(self, model):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model.path, local_files_only=True, trust_remote_code=False)
        return Qwen35Renderer(tokenizer)
