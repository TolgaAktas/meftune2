import json
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

from meftune.orchestration.contracts import ArtifactInput, StageInputs
from meftune.stages.prepare_sft import PrepareSFT


@unittest.skipUnless(find_spec("trl") and find_spec("torch"), "install meftune[sft]")
class PreparationTests(unittest.TestCase):
    def test_clean_step_parity_and_shared_pad_eos(self):
        import torch
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from trl import SFTConfig, SFTTrainer

        from meftune.training.sft.trainer import PreparedCollator, ProjectSFTTrainer

        with tempfile.TemporaryDirectory() as tmp:
            vocab = {"<eos>": 0, "a": 1, "b": 2, "c": 3}
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab)),
                pad_token="<eos>",
                eos_token="<eos>",
            )
            rows = [
                {
                    "sample_id": "a",
                    "input_ids": [1, 2, 0],
                    "labels": [-100, 2, 0],
                    "spans": [],
                    "completion_start": 1,
                    "assistant_masks": [False, True, True],
                },
                {
                    "sample_id": "b",
                    "input_ids": [1, 0],
                    "labels": [1, 0],
                    "spans": [],
                    "completion_start": 1,
                    "assistant_masks": [False, True],
                },
            ]
            args = SFTConfig(
                output_dir=tmp,
                report_to="none",
                use_cpu=True,
                bf16=False,
                gradient_checkpointing=False,
                per_device_train_batch_size=2,
                max_steps=1,
                learning_rate=0.01,
                save_strategy="no",
                disable_tqdm=True,
                dataset_kwargs={"skip_prepare_dataset": True},
                use_liger_kernel=False,
            )
            torch.manual_seed(7)
            model = GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=4,
                    bos_token_id=None,
                    n_embd=8,
                    n_layer=1,
                    n_head=1,
                    n_positions=16,
                    resid_pdrop=0,
                    embd_pdrop=0,
                    attn_pdrop=0,
                    pad_token_id=0,
                    eos_token_id=0,
                )
            )
            upstream = SFTTrainer(
                model=deepcopy(model),
                train_dataset=Dataset.from_list(
                    [{k: r[k] for k in ("input_ids", "labels")} for r in rows]
                ),
                processing_class=tokenizer,
                args=deepcopy(args),
            )
            local = ProjectSFTTrainer.for_prepared(
                model, Dataset.from_list(rows), tokenizer, deepcopy(args)
            )
            sample = upstream.data_collator(
                [{k: r[k] for k in ("input_ids", "labels")} for r in rows]
            )
            cand = local.data_collator(rows)
            for k in sample:
                torch.testing.assert_close(sample[k], cand[k])
            self.assertEqual(cand["labels"].tolist(), [[-100, 2, 0], [1, 0, -100]])
            for a, b in [(True, False), (False, True), (True, True)]:
                labels = PreparedCollator(
                    0, assistant_only_loss=a, completion_only_loss=b
                )(rows)["labels"]
                self.assertEqual(labels.tolist(), [[-100, 2, 0], [-100, 0, -100]])
            for trainer in (upstream, local):
                loss = trainer.compute_loss(trainer.model, dict(sample))
                loss.backward()
            for p, q in zip(
                upstream.model.parameters(), local.model.parameters(), strict=True
            ):
                torch.testing.assert_close(p.grad, q.grad)
            for trainer in (upstream, local):
                trainer.model.zero_grad(set_to_none=True)
                trainer.train()
            for p, q in zip(
                upstream.model.parameters(), local.model.parameters(), strict=True
            ):
                torch.testing.assert_close(p, q)

    def test_stage_writes_cached_native_qwen_documents(self):
        import os
        from dataclasses import asdict

        import pyarrow as pa
        import pyarrow.parquet as pq
        from huggingface_hub import try_to_load_from_cache

        from meftune.configuration.compose import compose_experiment

        gold = json.loads(
            (Path(__file__).parent / "fixtures/qwen35_4b_render.json").read_text()
        )
        cfg = compose_experiment("sft_only").model
        if not isinstance(
            try_to_load_from_cache(cfg.source, "tokenizer.json", revision=cfg.revision),
            str,
        ):
            self.skipTest("acquire the pinned tokenizer with MEFTUNE_TEST_HUB=1")
        cfg.local_files_only = True
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input"
            source.mkdir()
            row = {
                "messages": gold["messages"],
                "source_id": "s",
                "problem_id": "q",
                "sample_id": "x",
                "rendered_token_count": len(gold["training"]["input_ids"]),
            }
            rows = [row]
            for index in range(1, 16):
                variant = deepcopy(row)
                variant["sample_id"] = f"x-{index}"
                variant["messages"][-1]["content"] += f" Answer {index}." * index
                variant["rendered_token_count"] = None
                rows.append(variant)
            pq.write_table(pa.Table.from_pylist(rows), source / "train.parquet")
            inputs = StageInputs(
                {"model": [{"settings": asdict(cfg)}]},
                {"data": [ArtifactInput("sft_data", "fixture", "1" * 64, str(source))]},
            )
            outputs = []
            for run in ["one", "two"]:
                work = Path(tmp) / run / "00_prepare" / "attempts" / "1"
                work.mkdir(parents=True)
                ctx = SimpleNamespace(
                    workspace=str(work), stage=SimpleNamespace(split="train", workers=2)
                )
                result = PrepareSFT().run(ctx, inputs)
                outputs.append(work / result.outputs["train"] / "documents.parquet")
            self.assertTrue(os.path.samefile(*outputs))
            parallel = pq.read_table(outputs[0]).to_pylist()
            serial_work = (
                Path(tmp) / "independent-cache" / "run" / "00_prepare" / "attempts" / "1"
            )
            serial_work.mkdir(parents=True)
            ctx = SimpleNamespace(
                workspace=str(serial_work), stage=SimpleNamespace(split="train", workers=1)
            )
            serial = PrepareSFT().run(ctx, inputs)
            expected = pq.read_table(serial_work / serial.outputs["train"] / "documents.parquet")
            self.assertEqual(parallel, expected.to_pylist())
            self.assertEqual([doc["sample_id"] for doc in parallel], [r["sample_id"] for r in rows])
            doc = parallel[0]
            self.assertEqual(doc["input_ids"], gold["training"]["input_ids"])
            self.assertEqual(
                doc["completion_start"], len(gold["generation"]["input_ids"])
            )
            self.assertTrue(any(doc["assistant_masks"]))
            self.assertNotIn("verifier_json", doc)
