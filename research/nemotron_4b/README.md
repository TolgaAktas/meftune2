# Frozen 4B study (EXP-01 and EXP-02)

### Finding runs in W&B

The display name puts the model, training method and active sweep settings between an optional prefix and ordered suffixes. The final label identifies the pipeline, training stage or standalone measurement. For example, the baseline controller appears as `Benchmark | Qwen3.5-4B-Base | Plain SFT | B48 | Nemotron Math 50k | Pipeline`. Open the group to see its training metrics. Filter across groups with tags such as `role:sft`, `method:plain-sft`, `tie:jsd` or `gpu:b300`. The pipeline record includes evaluation summaries.

Set these fields under `tracking` in an experiment YAML, or pass Hydra overrides such as `'tracking.name_suffixes=[Nemotron Math 50k,replicate 2]'`.

```yaml
tracking:
  name_prefix: Benchmark
  name_suffixes: [Nemotron Math 50k]
  tags: [benchmark, dataset:nemotron-math, cohort:50k]
```

Optuna appends the trial number. A paired training run shows its noise scheme, α, tying loss and λ (or the target gradient ratio for an older ratio-based trial). The run ID identifies a record across reconnects. Checkpoint paths use the pipeline ID.

After scoring, the controller appends one history row per evaluated checkpoint to its original W&B training run. In that run, plot `eval/<score-stage>/<source>/<decoding-profile>/accuracy` against `eval/checkpoint_step`. Each point includes the eligible denominator, correct count, draw count and model digest. The separate x-axis preserves the optimizer step even when evaluations finish later. The plain benchmark evaluates its final checkpoint. A decode stage consuming `stage://fit/checkpoint_index` evaluates each exported portable checkpoint.

An evaluation-only job can set `tracking.evaluation_training_workspaces` to the paths of the originating run directories. The publisher matches scored checkpoint digests against their committed checkpoint indexes. It verifies the W&B run ID and group, appends missing points, then reads them back. The controller records a pending receipt if tracking is offline or publication fails. To replay a completed score stage, run the following with online credentials. Older training workspaces may require `--entity`.

```sh
python -m meftune.orchestration.eval_history "$EVAL_RUN" --stage score \
  --training-workspace "$TRAIN_RUN" --entity tolgaaktas
```

### Measuring plain SFT batch size

Use the frozen benchmark plan and its tokenized training file. For a timing comparison, reuse the same example count, divisible by each global batch. For example, 576 examples allow 6, 8, 12 or 18 per GPU on eight GPUs with one accumulation step. The first optimizer update warms up the model. Compare `useful_tokens_s` on the measured examples. The probe excludes checkpoint writes and generative evaluation. To test capacity, repeat with `--mode capacity` and `--capacity-data` pointing to prepared data with an intact maximum-length example. This executes two full-length updates.

```sh
torchrun --standalone --nproc-per-node=8 research/nemotron_4b/batch_probe.py \
  --plain-plan "$RUN/plan.json" --data "$PREPARED_TRAIN/documents.parquet" \
  --output "$MEASUREMENTS" --mode speed --micro 12 --examples 576 \
  --bucket-updates 8 --trial-file speed-12.json
```

`peak_device_gb_per_rank` reports decimal GB for each rank. It combines peak PyTorch reservations with the observed non-PyTorch usage at the end of the measurement. Compare the busiest rank with whole-device telemetry during the production fit. Changing the global batch changes the number of optimizer updates per epoch, so record it with the benchmark score.

Each membership row records the UUID, source, length, group and zero-based physical row index in the SHA-256-pinned length-eligible Parquet. Train in file order for the registered comparison. A consumer can select the corresponding source row by index and verify the UUID before rendering. The tuning file contains the first 50,000 distinct demonstrations in the seeded tuning-pool order. Grade one demonstration per development group. The primary development denominator is the 287 parseable references among its 512 problems.

| Membership | Problems | Demonstrations |
|---|---:|---:|
| Final SFT, all length-eligible data | 60,885 | 208,696 |
| Tuning sampling pool | 54,707 | 187,297 |
| Tuning within training | 32,748 | 50,000 |
| Internal holdout | 6,078 | 20,489 |
| Development within holdout | 512 | 512 |
| External overlap excluded during tuning only | 100 | 910 |

The overlap audit read 1,319 GSM8K test questions, 500 MATH-500 questions and 7,732 RL questions, including the bare source questions for 3,984 masked rows. It used no model responses or benchmark scores. Grouping links normalized text, repeated source post URLs and candidate five-token shingle sets retrieved by six bottom hashes at Jaccard similarity ≥0.85. Every linked component touching an external question is reserved during tuning. Final SFT uses every length-eligible row, including the tuning data, development data and those overlaps. Report overlap-clean external scores for that model. Use `publish_inputs.py --include-full` to publish the final SFT input under the `train` binding. The algorithm can miss paraphrases or merge closely related variants. Unresolved semantic overlap and base-model pretraining contamination remain limitations. The RL reward audit is a separate ticket.

The frozen protocol specifies the optimizer and decoding defaults. The sweep config fixes 40 paired-view candidates, three NEFTune strengths and one plain-SFT control. No candidate scores were used. To reproduce with the input and grading extras installed, run from the checkout:

```sh
python research/nemotron_4b/freeze.py \
  --source run_artifacts/nemotron-sft-math-v4-qwen35-4b-16k/00_curate/output/sft/length_eligible.parquet \
  --output run_artifacts/nemotron-4b-freeze
python -m unittest discover -s tests -p test_frozen_membership.py
```

Publish the ordered SFT and development rows once. The calibration command uses the first eight training examples, renders them with each pinned model’s tokenizer, and measures separate CE and tie gradients on the initial weights. Independent GPU workers split the cells across devices. Each measurement supplies every numerical λ for that cell. Per-model `sweep.json` files specify the actual weights for Optuna. Candidate 11 uses α = 5 and centered-logit L2. Archived per-cell measurements include norms, sample IDs, peak PyTorch allocations, and the λ range for the chosen starting ratios.

```sh
python research/nemotron_4b/publish_inputs.py --include-full \
  --source run_artifacts/nemotron-sft-math-v4-qwen35-4b-16k/00_curate/output/sft/length_eligible.parquet
python research/nemotron_4b/calibrate.py --config configs/sweeps/nemotron_calibration.yaml \
  --bindings run_artifacts/nemotron-4b-bindings.json --output run_artifacts/calibration --devices 8
meftune study --sweep-file run_artifacts/calibration/qwen35_4b_base/sweep.json --candidate 11 --list
```

On the B300, run `research/nemotron_4b/batch_probe.py` with `--config configs/sweeps/nemotron_batch.yaml`, `--data` pointing to the registered prepared training `documents.parquet`, `--capacity-data` pointing to the full prepared SFT file with the exact-cap example, `--sweep` pointing to that model’s measured grid, and a fresh `--output` directory. Two real ZeRO-2 updates at the 16K limit exercise model, gradient and optimizer memory. A capacity search measures peak device memory with 5% headroom. The throughput comparison uses the same training examples in original order and in length buckets spanning eight optimizer updates, a separate warmup update, and elapsed time across all eight ranks. Read `safe_capacity` for the largest qualified common microbatch and `selected` for the fastest configuration tested. Use its `micro` and `global_batch` for the EC2 overrides `_fit.sft_config.per_device_train_batch_size` and `deployment.ec2.effective_batch_examples` across arms. Apply `_fit.length_bucket_updates` from that same receipt. The original data ordinal stays attached to each sample so the noise seeds survive reordering. The device qualification applies to the measured model, sequence cap and execution profile.

For the standalone campaign, select `deployment=ec2_b300` or the `ec2_p5en` fallback consistently. The Slurm command below is the legacy cluster example. [Standalone EC2 runbook](../../infra/aws/ec2/README.md) · [Spot cost estimate](EC2_SPOT_BUDGET.md)

On a configured Slurm controller, add `--candidate 11` to the usual study invocation with its Slurm overrides. This runs one full tuning pass over the frozen tuning membership and scores its final checkpoint on the development panel. Repeating that index reads the recorded result. To continue the rest of the grid, use the same study root, bindings and overrides and omit `--candidate`. Selection runs once every registered candidate has an observation. A tuning trial exercises the GPUs and checkpoint handoff. The exact-length boundary and deliberate node-loss drill have separate acceptance criteria.

The full campaign command runs candidate 11, resumes the remaining registered candidates, and starts one final MEFTune SFT from the original base weights with the selected recipe. Supply bindings from `--include-full`. Both fitting stages save resumable checkpoints every 100 optimizer steps. Repeat the command with the same paths and options to recover the same study and final run.

```sh
python research/nemotron_4b/campaign.py --bindings /fsx/study/bindings.json \
  --sweep-file run_artifacts/calibration/qwen35_4b_base/sweep.json \
  --study-root /var/lib/meftune/studies/nemotron-4b-direct \
  --common run_root=/fsx/runs --common deployment.backend=slurm \
  --common deployment.image_release=/fsx/releases/meftune.json \
  --common artifact_root=s3://PROJECT_BUCKET/runs \
  --common _prepare.workers=16 --trial-only _prepare_dev.workers=8
```

If CPU preparation has already published the tokenized train and validation artifacts, copy their binding file to the controller and run `python research/nemotron_4b/warm_cache.py --bindings /fsx/study/prepared-s3.json --run-root /fsx/runs` before starting the campaign. The command verifies both artifacts and installs them under the content-based keys used by the preparation stages. A change to the tokenizer, template, library versions or source produces a different cache key.

## Tracking the SFT sample budget

The original 50,000-example trials and the full-data refit score the same 64 development examples with clean teacher-forced next-token loss at step zero, every 100 optimizer updates, and at the last update. This is a forward-only measurement. `metrics/convergence.json` records the panel IDs, whether they occur in training, and the unique examples and original input tokens consumed from the one-pass sequential roster at each observation. With the registered batch, each interval covers 2,400 examples. Both views of an example count once.

At completion, `earliest_sustained` is the first measured point whose loss and every subsequent measurement stay within 0.01 nats/token of the best observed panel loss, with at least two later checks. A null value means the trace did not establish an early plateau at this resolution. The full refit's development panel is included in its training data. Use the disjoint tuning-trial curves to estimate a smaller future screening budget, then check that the reduced budget preserves recipe rankings on the scored endpoint. The rule does not stop training.

### Claude judging of the saved Nemotron panel

In the experiment workbook, a training arm's label gives the method, active noise and tie parameters, model, view count and global batch. Use the applied tying weight from the fit metrics for runs with calibration. The Training sheet records `entropy_nats` from the last `metrics/training.jsonl` interval ending at the final optimizer step. It averages full-vocabulary next-token entropy over supervised training tokens and over views. Each evaluation row stores its checkpoint’s logged entropy as a number so editor previews can display it. Accuracy recalculates from the row’s correct count and denominator, with an empty evaluation population shown as `n.a.`. The base model has no SFT interval.

Include answered-only accuracy, final-answer coverage and logged training entropy (nats/token) together in run updates and final comparisons. During a fit, label entropy with its measured optimizer step and mark generation accuracy pending until the judge completes. For interim entropy comparisons, use the same logged interval across arms with matched batches. For completed runs, use the final interval. The clean held-out entropy measurement has its own protocol.

The [matched 4B queue](sft_queue.yaml) runs JSD, raw-logit L2 and the two remaining one-view NEFTune noise strengths in order. Each fit uses the plain-SFT roster, learning-rate schedule, effective batch of 224 and final greedy evaluation. The queue stores all four plans before launching the first fit. Replaying it checks their fingerprints and resumes from the per-stage ledgers. The W&B evaluation receipt identifies the training run and final step for each score.

Each remaining 50,000-example tuning trial trains on its full roster, measures its final validation NLL and exports final weights locally for decoding. It skips intermediate saves and convergence probes. The controller keeps the temporary weights until the Nemotron predictions are committed and the public benchmark scores have been published for the same checkpoint. It then removes the weights. Predictions, per-example scores, training entropy and the model digest are retained. An interruption during training restarts the trial from the base model.

For the final weights of every matched tuning trial and each full-data training run, use the following three evaluations with zero-shot chat, greedy decoding, tools disabled and a 16,384-token output allowance. Report the training entropy alongside the scores. The same frozen prompts and extraction rules apply to every arm.

| Evaluation population | Scorer | Report |
| --- | --- | --- |
| 512 Nemotron SFT development prompts | NeMo math judge with Claude Fable 5.2 at `xhigh` | Accuracy among responses with a final answer, final-answer coverage and all-prompt accuracy |
| 1,319 GSM8K test prompts | lm-evaluation-harness GSM8K strict-match and flexible-extract | Both accuracies with the full 1,319 denominator |
| 500 MATH-500 test prompts | lm-evaluation-harness last-box extraction and Math-Verify equivalence | Accuracy over all 500 problems |

For the public benchmarks, grade the final section after the last closing reasoning marker, as in the archived plain-SFT evaluation. A missing final section earns zero. The [public benchmark runner](public_benchmarks.py) uses the plain-SFT panel and decoder configuration, verifies the final checkpoint and prompt identities, saves per-example scores, and publishes at the final step on the training W&B run. Its receipt allows publication retries to reuse completed generations. The CPU judge consumes saved Nemotron final predictions independently of GPU scheduling.

The 512 Nemotron prompts are held out for the 50k sweep. The requested full-data refit reuses eligible development rows, so report any training overlap for that model.

To run the public suite after a full 4B fit, pass its training workspace and the archived plain-SFT public evaluation workspace to the same runner.

```sh
python -m research.nemotron_4b.public_benchmarks --entity tolgaaktas \
  --reference "$RUN_ROOT/plain-sft-qwen35-4b-nemotron-50k-b224-v1-public-chat-v1" \
  "$FULL_TRAINING_WORKSPACE"
```

The plain 50k baseline also has historical public-test scores. Compare the three final evaluations across the matched sweep. If public-test performance influences the recipe choice, use fresh data for independent confirmation. The earlier five-shot GSM8K protocol uses different prompts.

From the repository root, run the CPU environment setup once on a new machine with `uv` installed, then preview or run the judge. The project Python environment supplies the controller and W&B. The isolated environment supplies the pinned NeMo Skills math judge.

```sh
bash research/nemotron_4b/setup_claude_judge.sh
.venv/bin/python research/nemotron_4b/claude_judge.py --dry-run
.venv/bin/python research/nemotron_4b/claude_judge.py
```

The default regrades the 16k-output panel using Claude Fable 5.2 with adaptive thinking and `xhigh` effort. NeMo builds the math judge prompt and a native Messages API adapter streams the response. The 32,768-token allowance covers both reasoning and the visible verdict. Each remote verdict records the model ID and token counts returned by the API. Model and effort identify the workspace and W&B metric series. [Anthropic effort settings](https://platform.claude.com/docs/en/build-with-claude/effort)

The live command reads `ANTHROPIC_API_KEY` or accepts a key through the hidden terminal prompt with `--prompt-for-key`. Organization-scoped keys can supply `ANTHROPIC_WORKSPACE_ID`. Use `--variant 32k` to grade the longer student generations, `--model MODEL_ID --effort LEVEL` to change the judge, or `--limit N` for a separate pilot. The script verifies the saved prediction digest. [Panel config](claude_judge.yaml)

To reopen the historical Sonnet evaluation, pass `--model claude-sonnet-4-6 --effort default`. That protocol used the OpenAI-compatible endpoint with provider defaults and a 1,024-token initial allowance. Completed verdicts are reused when resuming either protocol. Use `--retry-capped-at TOKENS` to raise the limit for previously truncated verdicts. Each score records the allowance used for that answer.

For the Nemotron development panel, compare SFT runs by **Claude accuracy when a final answer is present** (`accuracy_on_final_answers`). Divide the number of correct extracted answers by the number of nonempty final sections. Report **final-answer coverage** (`final_answer_coverage`) beside accuracy for every checkpoint and output-token cap. Each model can answer a different subset of the same 512 questions. A run with no extracted answers has zero coverage and undefined conditional accuracy. The workbook’s Evaluations tab puts `Final answer present` and answer coverage beside the public benchmark scores for the same checkpoint. Additional generation limits and scorers have separate columns.

Each Claude request contains the question, reference answer and the student's text after the first closing reasoning marker (`</think>`). Whitespace alone counts as missing. A nonempty final section qualifies even if generation reached the token cap or the answer lacks a box. NeMo accepts an exact text match directly. The summary also retains all-prompt accuracy (missing answers count as incorrect), accuracy on references eligible for symbolic grading and the original symbolic score.

The script prints its directory under `run_artifacts/claude-judge/`. It stores sample IDs, final answers and verdicts in `scores.jsonl`, counts and accuracies in `summary.json`, and the scoring configuration in `protocol.json`. Each attempt retains the upstream raw output and log. Rerun the same command after an interruption, malformed verdict, or W&B failure to pick up from the saved results. Completed metrics are appended under the original SFT run's checkpoint step. [Upstream judge](https://github.com/NVIDIA-NeMo/Skills/blob/b123c1ac994f105a0624c099725229bfd1fd19d8/nemo_skills/inference/llm_math_judge.py)

For another completed run on this registered panel, use its original `plan.json` and `ledger.json` together with read access to the published S3 artifacts. The exporter matches the final model digest to its checkpoint index, filters predictions to that model, verifies the frozen prompt panel, and derives the destination W&B run from the fit attempt. The following commands run on a CPU host.

```sh
.venv/bin/python -m research.nemotron_4b.final_judge_panel "$TRAINING_WORKSPACE" "$JUDGE_OUTPUT"
.venv/bin/python research/nemotron_4b/claude_judge.py --config "$JUDGE_OUTPUT/judge.json"
```
