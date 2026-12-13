import json
import os
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path

from hydra.utils import get_class

from meftune.configuration.compose import ConfigError, compose_experiment
from meftune.data_mixture.schema import ExcludedRecord
from meftune.orchestration.plan import build_plan

GOLD = json.loads((Path(__file__).parent / "fixtures/qwen35_4b_render.json").read_text())


def sample():
    return {
        "uuid": "trace-1",
        "dataset": "Nemotron-SFT-Math-v4",
        "subset": "cot",
        "source": "Math StackExchange",
        "problem": "What is 6 × 7?",
        "license": "cc-by-sa-4.0",
        "url": "https://example.org/question",
        "user_url": "https://example.org/author",
        "username": "Author",
        "tools": [],
        "messages": deepcopy(GOLD["messages"]),
        "expected_answer": "verifier-only sentinel",
    }


def adapters():
    cfg = compose_experiment("sft_only")
    data = cfg.mixtures["sft"].members["nemotron"]
    return get_class(data._target_)(data, None), get_class(cfg.model._target_)(cfg.model, None)


class DatasetInputs(unittest.TestCase):
    def setUp(self):
        self.data, _ = adapters()

    def test_provenance_and_prompt_boundary(self):
        row = sample()
        record = self.data.normalize(row)
        self.assertEqual(record.source.revision, "6ff59db36a066c3382c1febb8d0b4a87d14320c6")
        meta = asdict(record.source)
        for name in ("uuid", "license", "url", "user_url", "username", "subset", "source", "dataset"):
            self.assertEqual(meta[name], row[name])
        self.assertEqual(meta["split"], "train")
        self.assertEqual(record.verifier["expected_answer"], row["expected_answer"])
        self.assertEqual(record.messages, row["messages"])
        actor = self.data.render_inputs(record, training=False)
        self.assertEqual(actor, row["messages"][:-1])
        for training in (False, True):
            self.assertNotIn("verifier-only", repr(self.data.render_inputs(record, training=training)))
        another = self.data.normalize({**row, "uuid": "trace-2", "problem": " What   is 6 × 7? "})
        self.assertEqual(record.problem_id, another.problem_id)
        self.assertNotEqual(record.sample_id, another.sample_id)
        with self.assertRaisesRegex(ValueError, "grading protocol"):
            self.data.evaluate([])

    def test_training_only_dataset_rejected_for_scoring(self):
        config = compose_experiment("evaluate_only")
        config.panel = self.data.settings
        with self.assertRaisesRegex(ConfigError, "does not declare dataset evaluation"):
            build_plan(config)

    def test_tool_and_invalid_record_exclusions(self):
        for changes, message, reason in [
            ({"subset": "tir"}, {}, "excluded_subset"),
            ({"tools": [{"function": {}}]}, {}, "tool_schema"),
            ({}, {"role": "tool"}, "tool_use"),
            ({}, {"tool_call_id": "abc"}, "tool_use"),
            ({}, {"tool_calls": [{"name": "calc"}]}, "tool_use"),
            ({}, {"content": ["image"]}, "non_text_message"),
            ({}, {"reasoning_content": "try <tool_call>calc</tool_call>"}, "tool_markup"),
            ({}, {"content": "<tool_response>4</tool_response>"}, "tool_markup"),
            ({}, {"reasoning_content": ""}, "incomplete_demonstration"),
        ]:
            row = {**sample(), **changes}
            row["messages"][-1].update(message)
            with self.subTest(reason=reason), self.assertRaises(ExcludedRecord) as excluded:
                self.data.normalize(row)
            self.assertEqual((excluded.exception.uuid, excluded.exception.reason), ("trace-1", reason))

    @unittest.skipUnless(find_spec("datasets"), "install meftune[inputs]")
    def test_stream_hf_loader_through_local_json_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text(json.dumps(sample()) + "\n")
            self.data.settings = replace(
                self.data.settings,
                dataset_path="json",
                revision=None,
                hf_kwargs={"data_files": str(path), "cache_dir": directory},
            )
            rows = self.data.load_source()
            record = self.data.normalize(next(iter(rows)))
            self.assertEqual(record.source.uuid, "trace-1")
            self.assertEqual(record.source.dataset_path, "json")


@unittest.skipUnless(find_spec("transformers"), "install meftune[inputs]")
class PinnedQwenInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from huggingface_hub import try_to_load_from_cache

        cls.data, model = adapters()
        if not os.getenv("MEFTUNE_TEST_HUB") and not isinstance(
            try_to_load_from_cache(GOLD["repository"], "tokenizer.json", revision=GOLD["revision"]), str
        ):
            raise unittest.SkipTest("Set MEFTUNE_TEST_HUB=1 to acquire the pinned tokenizer")
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        model.settings.local_files_only = not os.getenv("MEFTUNE_TEST_HUB")
        cls.model = model.resolve(Path(cls.temp.name), tokenizer_only=True)
        cls.renderer = model.renderer(cls.model)

    def test_upstream_ids_reasoning_final_and_role_boundaries(self):
        self.assertEqual(self.model.revision, GOLD["revision"])
        for mode, generation in [("generation", True), ("training", False)]:
            msgs = self.data.render_inputs(self.data.normalize(sample()), training=not generation)
            result = self.renderer.render(msgs, generation=generation)
            upstream = self.renderer.tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=generation, return_dict=False
            )
            self.assertEqual(result.text, GOLD[mode]["text"])
            self.assertEqual(result.input_ids, GOLD[mode]["input_ids"])
            self.assertEqual(result.input_ids, upstream)
            self.assertEqual(result.spans[0].start, 0)
            self.assertEqual(result.spans[-1].end, len(upstream))
            self.assertTrue(all(a.end == b.start for a, b in zip(result.spans, result.spans[1:])))
            regions = [
                (s.role, s.section, self.renderer.tokenizer.decode(upstream[s.start : s.end]))
                for s in result.spans
                if s.section != "control"
            ]
            expected = [("system", "content", "Speak plainly."), ("user", "content", "What is 6 × 7?")]
            if not generation:
                expected += [
                    ("assistant", "reasoning", "Six sevens sum to 42."),
                    ("assistant", "content", "42"),
                ]
            self.assertEqual(regions, expected)

    def test_exact_inclusive_length_with_long_reasoning(self):
        row = sample()
        msg = row["messages"][-1]
        msg["reasoning_content"] = "x"
        fixed = len(self.renderer.render(row["messages"]).input_ids)
        msg["reasoning_content"] += " x" * (16384 - fixed)
        result = self.data.prepare_sft_record(row, self.renderer, max_tokens=16384)
        self.assertEqual(result.rendered_token_count, 16384)
        self.assertEqual(result.messages, row["messages"])
        msg["reasoning_content"] += " x"
        with self.assertRaises(ExcludedRecord) as excluded:
            self.data.prepare_sft_record(row, self.renderer, max_tokens=16384)
        self.assertEqual(
            (excluded.exception.reason, excluded.exception.rendered_token_count), ("over_token_limit", 16385)
        )

    def test_repeated_marker_text_and_older_reasoning_follow_native_template(self):
        msgs = deepcopy(GOLD["messages"])
        msgs.extend(
            [
                {"role": "user", "content": "MEFTUNE_FIELD_2_content_ 你好?"},
                {"role": "assistant", "content": "<think>réponse</think>\n42"},
            ]
        )
        result = self.renderer.render(msgs)
        self.assertEqual(
            result.input_ids,
            self.renderer.tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=False),
        )
        self.assertNotIn("Six sevens", result.text)
        self.assertIn("MEFTUNE_FIELD_2_content_", result.text)
