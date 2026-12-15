# MEFTune implementation and experiment tickets

**C01 through C07 are complete. C08 has passed CPU integration tests. Distributed 4B qualification is pending. C09 and the local C10 handoff are implemented and tested. Two HF steps reload and native resume reproduces the next update on CPU. Native retention honors reader leases and pins in local and emulated S3 tests. C11 implements resumable offline decoding, dataset-owned scoring and paired reports. C12 registers 44 Optuna candidates, calibrates fixed coefficients and publishes reusable recipes. The C13 release builder and stage-specific Slurm launcher have offline tests. The C14 local drill requeues duplicate Spot notices once and reproduces the next update after a CPU rank dies mid-collective with a partial newer save. Regional AMI builds, the GPU kernel/collective tests, and the 4B SFT-to-inference qualification remain open.** At EXP-06, decide whether the held-out 4B results against both SFT baselines justify spending compute on RLVR and replication.

Read the tables from top to bottom for the recommended execution order. **Needs** lists direct dependencies. Tickets with satisfied dependencies can proceed in parallel. `IMP` tickets deliver reusable software or qualify an execution environment. `EXP` tickets use those capabilities to publish a dataset manifest, recipe, result, or research decision. IDs are stable so future commits can reference them. IMP-01 through IMP-11 are implemented and tested.

The repository includes an installable CPU planner and a local length-filtered dataset. The existing curation manifest records **208,696** intact SFT rows at or below 16,384 tokens, before problem grouping, contamination checks and holdouts. EXP-01 freezes 50,000 shared tuning demonstrations from a pool of 187,297. Final SFT uses all 208,696 length-eligible rows. [Registered memberships and protocol](research/nemotron_4b/README.md) For each experiment, retain the resolved config, input and checkpoint digests, per-item results where applicable, and the run manifest that supports the reported numbers.

From the checkout, install with `python -m pip install -e .` in a virtual environment. To inspect the ordered stages, artifact bindings and node roles, run:

```sh
meftune plan --experiment sft_rl_evaluate -- _decode_rl.resources.nodes=2
```

The `stages` array gives execution order. Each stage’s `dependencies` lists the earlier stages whose artifacts it reads.

Run the two-stage CPU fixture on Linux or macOS with:

```sh
meftune run --experiment local_handoff --run-id demo
meftune status demo
meftune resume demo
```

The producer writes a text artifact. The consumer checks its SHA-256 digest and records a receipt. Under `run_artifacts/demo/`, `ledger.json` lists stages, attempt IDs, worker PIDs and accepted manifests. Each stage publishes its public output map at `output/manifest.json` after its files are complete. After a controller interruption, `resume` reattaches to a live worker, finishes a pending publication, or retries a failed worker in a new attempt. Use the same installed code and run root for recovery.

The default artifact store is the local run root. To publish to S3, install `.[s3]` and pass `-- artifact_root=s3://BUCKET/PREFIX` to `run`. Keep the local ledger and attempts for recovery. Install `.[test]` and run `python -m unittest discover -s tests -v` to include the emulated S3 contract tests.

### Model and dataset inputs

Install the CPU input libraries with `python -m pip install -e '.[inputs,test]'`. Run `MEFTUNE_TEST_HUB=1 python -m unittest discover -s tests -v` to acquire the pinned Qwen tokenizer and check the stored reference token IDs. Subsequent test runs use the cached assets offline. The reference fixture covers both the complete SFT demonstration and the generation prefix. [Qwen fixture](tests/fixtures/qwen35_4b_render.json)

`model.source` accepts a Hub repository, an HF snapshot directory, or a local or S3 model artifact manifest. An S3 artifact directory resolves to its `artifact.json`. Set `model.manifest_digest` to verify a specific publication. `ModelAdapter.resolve(cache, tokenizer_only=True)` acquires the assets used by CPU preparation. Full resolution validates the HF configuration and weight shards or the requested native checkpoint. The result includes the backend-readable path, digest, selected capability and resolved Hub revision where applicable.

`model.intent=initialize` loads portable weights. A `branch` records its parent location and digest for a new trajectory. A `resume` requires matching native state. For resume or a native-state branch, supply `model.native` with `run_id`, `stage_id`, `stage_kind` and `compatibility_digest`. The checkpoint's `meftune/checkpoint.json` records those values, `schema_version: 1`, the optimizer `step`, a `components` map of state names to relative filenames, and a `sha256` map covering those files. Required components are model, optimizer, scheduler, RNG, cursor and trainer state, plus rollout state for RL. C10 implements backend checkpoint production and restore. [Resolver](src/meftune/artifacts/models.py)

The Nemotron adapter streams source rows and retains UUID, source attribution, reasoning, final answer and verifier reference. `prepare_sft_record` counts the complete templated demonstration before packing. `ExcludedRecord` identifies rejected rows by UUID and reason, with the measured length for over-limit rows. Generation receives only the initial question and optional system instruction. [Nemotron adapter](src/meftune/data_mixture/nemotron_sft_math_v4.py)

### Curation and grading

Install `.[inputs,grading,test]` and run `meftune run --experiment curate_sft --run-id curate-01` to publish the configured splits. Each accepted stage exposes `output/<stage>/<split>.parquet`, `curation.json` and `exclusions.jsonl` through its committed manifest. Source weights allocate capped samples without replacement and control interleaving. An uncapped job exhausts eligible sources. Stage and split ratios route whole problems. Supply benchmark datasets as holdouts and reviewed equivalent group IDs as aliases before sampling. The report records source counts, token totals and exclusions.

The dataset adapters grade saved responses. Nemotron and MATH-500 use the pinned Math-Verify final-expression protocol. GSM8K uses the packaged harness task and records both official filters, with strict-match as primary. Invalid references are excluded from accuracy denominators. An unparseable prediction with a valid reference scores zero. C18 covers restoration of missing RL prompts.

## Commit order

The active AWS sequence is D01/D01a → D02/D03 for EC2 → D04 → D07 for the standalone campaign. Prefer one eight-GPU `p6-b300.48xlarge`, with `p5en.48xlarge` as fallback. Keep the single-host recovery and reproducibility checks in this sequence. Park PCS provisioning (D05), cross-node comparisons (D06) and the PCS portions of other tickets until multi-node work resumes. D08 covers verl when RLVR starts. These changes extend C13–C14 and the RL launcher in C19. [Dependencies and acceptance tests](AWS_EXECUTION_PLAN.md#7-delivery-order-and-acceptance)

The first paid GPU run may execute one registered EXP-03 MEFTune candidate directly. Its completed development score counts toward the 44-trial study. Use its logs and exports as evidence for the parts of IMP-22 it exercises. Record the exact 16,384-token check and live recovery drill separately before closing those tickets.

Each row is one reviewable commit. Implement tickets within a row from left to right. For experiment tickets, commit the reproducible config and evidence summary with references to durable run artifacts. C17–C29 and C31 follow a positive EXP-06 funding decision. C30 can be cut at the submission deadline with the results available then.

| Commit | Tickets | Subject |
|---|---|---|
| C01 | IMP-01, IMP-02 | Compile typed experiment configs into offline run plans |
| C02 | IMP-03, IMP-04 | Publish artifacts and resume the local controller |
| C03 | IMP-05, IMP-06 | Resolve model inputs and normalize Nemotron SFT records |
| C04 | IMP-07, IMP-08 | Curate weighted mixtures and grade math through dataset adapters |
| C05 | EXP-01, EXP-02 | Freeze data memberships and register the 4B search |
| C06 | IMP-09 | Vendor the SFT trainer and prepare its inputs |
| C07 | IMP-10, IMP-11 | Implement independent noise, selectors and the four output ties |
| C08 | IMP-12, IMP-13 | Integrate one- and two-view SFT and qualify long examples |
| C09 | IMP-14 | Record rank-aware training metrics and timing |
| C10 | IMP-15 | Publish recoverable native checkpoints and complete HF exports |
| C11 | IMP-16, IMP-18 | Run offline decoding and produce paired evaluation reports |
| C12 | IMP-17 | Run restartable Optuna studies and publish selected recipes |
| C13 | IMP-19, IMP-20 | Build reusable images and launch stage-specific Slurm allocations |
| C14 | IMP-21, IMP-22 | Recover Spot jobs and qualify the 4B SFT handoff |
| C15 | EXP-03, EXP-04 | Publish the short-study results and freeze confirmation recipes |
| C16 | EXP-05, EXP-06 | Report the three full-data SFT arms and expansion decision |
| C17 | EXP-07, EXP-08, EXP-09 | Report the untied, matched-compute and length controls |
| C18 | IMP-23, EXP-10 | Restore RL questions and publish the verifier audit |
| C19 | IMP-24, IMP-25 | Train with verl and persist all rollouts and native state |
| C20 | IMP-26, IMP-27 | Score entropy and pass@k and qualify distributed RL recovery |
| C21 | EXP-11, EXP-12 | Freeze the rollout budget and report matched RLVR outcomes |
| C22 | EXP-13 | Report temperature and checkpoint-branch ablations |
| C23 | IMP-28, EXP-14 | Implement R3F and report its matched SFT comparison |
| C24 | IMP-29, EXP-15 | Test a direct entropy-preserving SFT initializer under RLVR |
| C25 | EXP-16 | Report the 9B frozen-recipe replication |
| C26 | IMP-30, EXP-17 | Add supplied mixture adapters and report task-family transfer |
| C27 | EXP-18 | Report the optional 0.8B replication |
| C28 | IMP-31, EXP-19 | Implement and compare perturbation and supervision variants |
| C29 | EXP-20 | Report robustness on verified problem variants |
| C30 | EXP-21 | Assemble submission evidence at the cutoff |
| C31 | EXP-22 | Report the optional frozen-checkpoint Taylor diagnostic |

## 1. Build the local pipeline and freeze the SFT data

The first runnable milestone is a CPU-only two-stage job. The first research artifact is the shared set of eligible training and development IDs. [Implementation plan §§1–4](IMPLEMENTATION_PLAN.md) · [Experiment plan §2](EXPERIMENT_PLAN.md)

| Ticket | Needs | Deliverable and acceptance |
|---|---|---|
| **IMP-01 · Compose typed experiment configs** | — | Add the installable CLI, Hydra/OmegaConf schemas and the seven config groups under `configs/`. Compose an imported stage list, replace the list from a job config, and independently override the second of two inference stages. On a CPU-only install, invalid fields identify their config path. |
| **IMP-02 · Compile and validate stage plans** | IMP-01 | In `orchestration/`, define stage specs, contexts, results, registries and typed input/output contracts. `meftune plan` resolves adapter factories, earlier-stage references, external inputs and node roles without allocations. Exercise SFT-only, RL-only, inference-only and composite plans. Reject a forward reference, duplicate stage ID or incompatible artifact kind. |
| **IMP-03 · Publish and resolve immutable artifacts** | IMP-02 | In `artifacts/`, implement the local and S3 stores, attempt workspaces, checksums and manifest-last publication. A reader sees only a completed artifact. Replaying a publication yields one accepted manifest, and a stale writer cannot replace it. |
| **IMP-04 · Run and resume one CPU controller** | IMP-02, IMP-03 | Wire `run`, `status`, `resume`, the ledger, local launcher and worker entry point. Run two fixture stages through the CLI. Interrupt after the producer writes a file and before publication. Restart, reconcile the attempt and show that the consumer reads exactly one committed output. |
| **IMP-05 · Resolve models and render Qwen inputs** | IMP-01, IMP-03 | In `models/` and `artifacts/`, accept HF revisions, local paths and S3 manifests. Distinguish portable weights, exact native resume and a new branch. A pinned Qwen3.5-4B-Base fixture reproduces upstream token IDs, role boundaries and reasoning text. A weights-only input requested for exact resume fails during validation. |
| **IMP-06 · Define dataset adapters and add Nemotron SFT** | IMP-01, IMP-05 | In `data_mixture/`, implement typed loading, normalization, rendering and the dataset-owned `evaluate` interface. Preserve source, UUID, split, attribution, messages, reasoning and final answer. Accept a tool-free 16,384-token fixture and exclude a 16,385-token row intact. Keep the reference on the verifier side. |
| **IMP-07 · Curate weighted mixtures and route problem groups** | IMP-04, IMP-06 | Write `curate/output/<stage>/<split>.parquet` and a manifest. Test one and multiple sources, source weights, scalar/list stage and split routing, ratios, global caps, per-source overrides, exhaustion and deterministic sampling. Verify group isolation across destinations and record overlap exclusions, source counts and token totals. |
| **IMP-08 · Implement dataset-owned math grading** | IMP-06 | Bind Nemotron and MATH-500 to pinned Math-Verify protocols and GSM8K to its pinned lm-eval-harness task. A mixed fixture dispatches through its source adapters. Verify native GSM8K filter parity, equivalent symbolic answers, malformed predictions and invalid references. |
| **EXP-01 · Freeze training, tuning and evaluation memberships** | IMP-07, IMP-08 | Verify or reproduce the length-filtered source manifest in `run_artifacts/nemotron-sft-math-v4-qwen35-4b-16k/00_curate/output/`. Audit groups and overlap against restored RL questions and benchmark questions before sampling. Reserve held-out groups and document unresolved collisions. Publish the full eligible train split, exactly **50,000** distinct demonstrations for shared MEFTune and NEFTune tuning, and the §2 development panel from the 10% holdout. Record source/length coverage, eligible grading denominator and digests. The tuning holdout returns to final training. Both SFT train manifests use **16,384 rendered tokens per intact example**. |
| **EXP-02 · Register the 4B search and scoring rules** | EXP-01 | Freeze the common example order, base revision, optimizer, masks, five noise/tying settings, generation protocol and development scorer. Register the locked GSM8K primary endpoint, separate MATH-500 transfer endpoint and proposed paired seeds. Publish the study specification before reading candidate scores. |

## 2. Implement MEFTune and qualify the SFT execution path

The training milestone is a real 4B SFT checkpoint that a separate inference job can reload and grade. Image, storage and scheduler work can start alongside the objective work. [Implementation plan §§3, 5–10](IMPLEMENTATION_PLAN.md)

| Ticket | Needs | Deliverable and acceptance |
|---|---|---|
| **IMP-09 · Vendor TRL and prepare SFT records on CPU** | IMP-05, IMP-06 | Pin TRL, Transformers and their helpers, retain the upstream source, license and revision under `vendor/trl/`, and expose the project trainer through `training/sft/`. Implement cached `prepare_sft` with structured examples. Match upstream labels, shifted targets, gradients and next update on a clean fixture, including assistant/completion flags, existing ignore labels and shared EOS/PAD IDs. |
| **IMP-10 · Build independent noisy views and token selectors** | IMP-09 | In `objectives/`, implement clean, NEFTune and fixed-reference noise with independent RNG per view. Derive CE, noise and tie masks separately. Test per-document scaling inside packs, zero noise on padding and default BOS/EOS exclusions, opt-in template controls, and the default tie on every real logit row. Flipping an upstream CE flag must preserve default noise and tie positions on identical tokens. |
| **IMP-11 · Implement the four output ties and reductions** | IMP-10 | Implement raw-logit L2, centered-logit L2, centered-logit cosine with a norm floor, and JSD from log probabilities. Match values and both-branch gradients to dense FP64 fixtures. Cover shift invariance where applicable, near-uniform logits, unequal vocabulary shards, distinct global CE/tie denominators and a rank with zero eligible rows. |
| **IMP-12 · Wire one- and two-view objectives into SFTTrainer** | IMP-09, IMP-11 | Configure one clean forward for `plain_sft`, one noised forward for `neftune_sft`, and two independently noised forwards with mean CE for paired arms. Instrument actual view/noise/tie calls, including zero tie calls for `two_view_untied`. Verify gradient accumulation, recomputation and upstream parity with noise and tying disabled. |
| **IMP-13 · Support long examples on the distributed SFT stack** | IMP-12 | Bind DeepSpeed, supported FA3 attention and Qwen's DeltaNet path. Implement chunked LM-head reductions and CPU tokenization, rank-aware data workers and length bucketing. Test values and gradients against the dense objective. For packing, change the first document and check isolation of the second across attention, convolution and recurrent state. Use bucketed independent examples until that check passes. |
| **IMP-14 · Record comparable training metrics and timings** | IMP-04, IMP-12 | Add one logical W&B writer per stage attempt in project `meftune2`, with durable local fallback. Log CE, teacher-forced accuracy, entropy, active masks, tie/noise metrics, unique and repeated-view tokens, throughput, wall time, data waits and checkpoint stalls. An uneven two-rank fixture reproduces single-process totals. |
| **IMP-15 · Commit native saves and publish portable HF checkpoints** | IMP-03, IMP-05, IMP-09 | Wire rank-coordinated saves and a durable CPU publication queue. Once required shards and immutable training state are safe on shared storage, GPUs can proceed while the publisher verifies, consolidates and uploads. Offline-load two distinct HF steps with tokenizer, template and configs. Verify native resume preserves the next update. Test duplicate notifications, partial uploads, every-K export, eval/branch pins and safe eviction under a byte budget. |
| **IMP-16 · Run offline inference and aggregate scores** | IMP-04, IMP-05, IMP-08 | Implement `infer` and `evaluate` stages for base weights and checkpoint indexes. Save keyed predictions, finish reasons and item scores. Retry a missing shard, consume native harness results once and reconcile expected IDs. Keep GPU decoding in a separate allocation from SFT and CPU grading in the dataset adapters. |
| **IMP-17 · Implement the Optuna CLI and reusable recipes** | IMP-12, IMP-14, IMP-15, IMP-16 | Implement `meftune study` with persistent `ask`/`tell`, ordinary short training jobs and offline development scoring. Calibrate fixed λ at the LM head on eight common training minibatches from the target gradient ratio. Store λ, noise settings, scores and scope in hashed recipes. Recover an interrupted trial without duplicate results. A new confirmation seed consumes the published recipe directly. |
| **IMP-18 · Implement paired statistical reports** | IMP-08, IMP-16 | In stage reporting, join item scores by problem group, arm, seed, endpoint and checkpoint. Produce paired percentage-point differences, seedwise estimates, crossed seed/problem bootstrap intervals and the roadmap’s multiplicity correction. Check identical and known-difference fixtures, missing outcomes and the noninferiority bound direction. Emit machine-readable estimates and the associated denominators. |
| **IMP-19 · Build reusable images and stage pinned inputs** | IMP-01, IMP-05 | Provide `meftune image build`, locked CPU/GPU dependencies, target-specific standalone EC2 and PCS AMIs, pinned runtimes and a release manifest. Build FA3 for the target GPU. Smoke-test the selected release and reuse its digests on a fresh cluster. Stage model/data caches by fingerprint. The later verl rollout qualification belongs to IMP-27. |
| **IMP-20 · Launch standalone EC2 and PCS stage workers** | IMP-04, IMP-19 | Wire `submit` to the chosen backend. Use a host supervisor and EBS on standalone EC2, or a CPU login node, Slurm queues and FSx on PCS. Publish durable S3 manifests on both. Allocate all three nodes for PCS SFT or offline inference. Verify one launcher per host, correct global rank counts, a two-host collective and correlation of stage attempts with Slurm job IDs. Release and reallocate GPUs between stages on the same cluster. |
| **IMP-21 · Recover an interrupted SFT allocation on Spot** | IMP-14, IMP-15, IMP-20 | Route Spot notices to the CPU controller, deduplicate requests and use a PCS Slurm requeue or restore the standalone EC2 host and its process group. On isolated workers, test duplicate warnings and abrupt loss mid-collective while a newer save is incomplete. Verify one requeue, selection of the last committed step, expected next samples and successful publication after a publisher restart. Required for the Spot execution path. |
| **IMP-22 · Qualify the 4B SFT-to-inference handoff** | IMP-07, IMP-13, IMP-15, IMP-16, IMP-20 | On the pinned stack, run ordinary SFT and a tied objective, including an intact 16,384-token training example. Record actual kernels, global reductions and packing mode. Commit the HF export, release the training allocation, hydrate it on fresh inference workers, compare fixed-prefix logits and obtain dataset-owned grades. Use IMP-21 for a Spot deployment. |

## 3. Execute the first 4B comparison

This is the shortest research path to a result. EXP-06 determines whether to spend compute on subsequent experiments. [Experiment plan §§3, 4 and 6](EXPERIMENT_PLAN.md)

| Ticket | Needs | Deliverable and acceptance |
|---|---|---|
| **EXP-03 · Run the 44 short SFT jobs** | EXP-02, IMP-17, IMP-22 | Run **40 MEFTune** jobs (four ties × two noise schemes × five settings), **three NEFTune** jobs (α = 2.5, 5, 10) and **one plain SFT** job. MEFTune uses the four corners of α ∈ {2.5, 10}, r ∈ {0.01, 1}, plus (5, 0.1). Every job starts at the same base and sees one pass over the same tuning IDs. Publish greedy development grades, denominators, calibration values where applicable, GPU-hours and retry history. |
| **EXP-04 · Freeze recipes and the confirmation analysis** | EXP-03, IMP-18 | Select by verified development accuracy, breaking ties by lower validation NLL then lower GPU-hours. Save per-combination recipes, the overall MEFTune selection and the independent NEFTune selection. Freeze seeds, final checkpoint rule, exposure, decision rule against each baseline, paired uncertainty and multiplicity treatment before opening locked tests. Use development discordance and seed dispersion to check power, simulate interval coverage, and fix any confirmatory noninferiority margin before testing. The downstream entropy-candidate selection tolerance is a separate development decision. |
| **EXP-05 · Train three fresh full-data SFT arms** | EXP-04 | For each paired seed (proposed 11, 23, 47), train plain SFT, tuned NEFTune and tuned MEFTune from the original 4B weights on the full eligible split. Match ordered examples, optimizer-step boundaries and epoch count. Deliver the final exports, retained intermediate checkpoints, actual token counts and resource use per arm. |
| **EXP-06 · Score the checkpoints and decide on expansion** | EXP-05 | Run offline development evaluation at retained steps. Score the original base and prespecified final exports on full GSM8K and separately on MATH-500. Publish per-item outputs, per-seed results, paired effects versus both baselines and intervals under the frozen analysis. Record a decision to expand, revisit SFT or report an inconclusive result. The roadmap's expansion criterion requires a promising gain over **both** baselines across paired seeds. |

## 4. Isolate the SFT effect and test RL initialization

Start these research tickets after a positive EXP-06 decision. The SFT controls and RL preparation can proceed independently. RL always starts from an identified SFT export with its own fresh RL optimizer. [Experiment plan §§4–7](EXPERIMENT_PLAN.md) · [Implementation plan §§5–8](IMPLEMENTATION_PLAN.md)

| Ticket | Needs | Deliverable and acceptance |
|---|---|---|
| **EXP-07 · Isolate the effect of tying** | EXP-06 | Compare the winner to `two_view_untied` at the same data, noise, two-view CE, seeds and exposure, with only λ set to zero. Report paired accuracy and uncertainty. |
| **EXP-08 · Compare SFT at matched compute** | EXP-06 | Train plain SFT on the prescribed repeated stream of the same training pool up to the promoted MEFTune run’s recorded GPU-hours. Add NEFTune if capacity permits. Report held-out scores, additional optimizer steps, repeated tokens and any rounding difference at the compute limit. |
| **EXP-09 · Measure noise attenuation by original length** | EXP-06 | Compare NEFTune and fixed-reference runs at the planned 1K/4K/8K/16K length strata. Report support in each stratum, realized per-token perturbation, prediction disagreement and verified accuracy. Use shared items for perturbation comparisons and label observational differences across problem lengths. |
| **IMP-23 · Restore and curate Nemotron RL prompts** | IMP-07, IMP-08 | Add the RL source/config, pin DAPO and Skywork revisions and verify restoration against the publisher's utility. Check the 7,732 raw IDs and 3,984 placeholders for this release. Store references separately and render tool-free prompts through the generation prefix. Test the inclusive 16,384-input limit and record restoration, grading and overlap exclusions separately. |
| **EXP-10 · Audit the verifier and freeze the RL prompt pool** | EXP-06, IMP-23 | Audit at least 100 stratified problems for extraction, parseability, valid alternatives and false positives. Freeze admissible answer classes, verifier, held-out groups, exclusions by source and the common training prompt manifest. Publish counts after restoration, overlap checks and grading eligibility. |
| **IMP-24 · Wrap verl GRPO and bind learner/rollout roles** | IMP-05, IMP-20, IMP-23 | Implement `VerlTrainer`, one Ray driver, one learner node, two rollout nodes, policy synchronization and dataset-owned reward calls. Accept 16,384 prompt tokens plus 16,384 new tokens per draw. Validate the 32,768-token combined boundary on both learner and rollout paths. Exercise a single-turn mixed-reward group and record version/staleness. |
| **IMP-25 · Preserve all RL rollouts and native state** | IMP-15, IMP-24 | Stream bounded shards to the RL stage's `output/rollouts/` before reward or staleness filtering. Include prompt/sample, batch, group and draw IDs, completion, token counts, stop reason, decoding settings, policy version, reward, verifier status and attempt. Regrade saved draws offline. Verify versioned replay, native optimizer/queue state and full HF policy export. |
| **IMP-26 · Score entropy and pass@k across stages** | IMP-14, IMP-16 | Add exact clean common-prefix entropy at T=1 and one pass@k reducer for saved inference, SFT/RL checkpoint generations and original training groups. One success in four draws gives pass@2 = 0.5. Cover incomplete groups, equal-text independent draws, retried IDs and mixed policy versions. Keep training and held-out denominators distinct. |
| **IMP-27 · Qualify RL recovery and the four-stage job** | IMP-21, IMP-22, IMP-25, IMP-26 | On a verl-compatible release, exercise SFT → inference → RL → inference with committed FSx/S3 handoffs. Kill a rollout node mid-group without warning. Verify full allocation recovery, restore of the correct learner/policy version, exactly-once accepted draws and a stand-alone final policy load. Test both same-stage resume and a separately identified checkpoint branch. |
| **EXP-11 · Run the RL pilot and freeze the comparison budget** | EXP-10, IMP-27 | Use 128 common training prompts, eight draws each, T=1, top-p=1 and the same 16K input/16K output limits for the three SFT initializers. Record truncation, verifier failures and mixed-reward group rates. Freeze a feasible common **cumulative generated-token budget** per run. The roadmap's 72M tokens across nine runs is illustrative. Freeze at least 512 held-out groups with up to 64 shared reference-prefix positions each for clean T=1 entropy. Record any predeclared development tolerance for promoting a separate entropy candidate and its fresh-seed confirmation requirements. |
| **EXP-12 · Compare ordinary RLVR from three SFT initializers** | EXP-11 | Train GRPO from the three final SFT checkpoints per paired seed with matched sampling, prompt order, update settings and actual rollout-token accounting. Save checkpoints near 25/50/75/100% exposure. Report initial accuracy, absolute final accuracy, change, clean entropy and learning curves with paired uncertainty. Distinguish evidence for a better RL initializer from the observed entropy association. |
| **EXP-13 · Run temperature, pass@k and checkpoint-branch ablations** | EXP-12 | Score the same exported base/SFT/RL checkpoints greedily and at T ∈ {0.7, 1.0, 1.3}. Under roadmap §5 use eight independent held-out draws per sampled temperature for pass@1/2/4/8. Separately compare short RL runs from one fixed SFT checkpoint and matched continuation/switch branches from native RL state. Save the parent step, optimizer policy, additional budget and actual temperature. |

## 5. Replicate, compare related methods and test the mechanism

These tickets follow the roadmap's P1–P3 priorities. A P1 comparison or replication may start as soon as its listed dependencies are met. Record the evidence available at submission time even if optional tickets are pending. [Experiment plan §§6–7 and backlog appendix](EXPERIMENT_PLAN.md) · [Mathematical definitions](PROJECT.md)

| Ticket | Needs | Deliverable and acceptance |
|---|---|---|
| **IMP-28 · Implement the R3F SFT control** | IMP-12, EXP-06 | Add a config and reference fixture for clean CE plus clean/noisy symmetric KL. Record adaptations to causal SFT and compare values, view counts and gradients against the pinned method on a small batch. |
| **EXP-14 · Compare R3F with the selected SFT recipe** | EXP-06, IMP-28 | Run the R3F control at matched exposure on the frozen SFT protocol. Report accuracy and cost across paired seeds, tuning budget and the exact objective used. |
| **IMP-29 · Implement a direct entropy-preserving initializer** | IMP-12, EXP-06 | Implement the selected SED-SFT or CurioSFT initializer from its pinned method. Exercise its additional loss or update on a shared batch and record its gradient checks, recipe and any causal-LM adaptations. |
| **EXP-15 · Compare the entropy-preserving initializer under RLVR** | IMP-29, EXP-12 | Score this initializer at the same SFT exposure, then apply the matched GRPO protocol and cumulative rollout-token budget. Report pre-RL entropy and accuracy, absolute final RL accuracy, tuning costs and paired effects against the primary initialization arms. |
| **EXP-16 · Replicate the frozen recipe at 9B** | EXP-06 | Register the 9B model, tokenizer, kernels, resource fit, manifests and locked endpoints. Compare base, plain SFT, NEFTune, paired untied and MEFTune with matched controls. Carry over the frozen 4B settings including numeric λ. Label any retuned 9B study separately. |
| **IMP-30 · Add supplied mixture sources and a nonmath evaluator** | IMP-07, IMP-08, EXP-06 | Once sources are supplied, add source config, adapter, grading protocol and fixture per source. Verify that training and inference require only config changes. Reproduce the selected nonmath evaluator's native scoring and publish per-source provenance and coverage. |
| **EXP-17 · Test task-family and mixture transfer** | IMP-30, EXP-06 | Freeze the supplied SFT/RL mixtures, weights and exposure, including an independent nonmath task. Declare frozen-recipe transfer or a new mixture-specific study. Report source-level results and prespecified aggregation. Any downstream mixture RL comparison also needs EXP-11 and the corresponding qualified reward adapter. |
| **EXP-18 · Test the optional 0.8B model** | EXP-16 | If time permits after 9B, run the frozen-recipe SFT comparison with matched controls on 0.8B and report its own intervals, eligibility and cost. |
| **IMP-31 · Implement additional perturbation and supervision variants** | IMP-10, IMP-12, EXP-06 | Add the matched-energy embedding-relative and coordinate-proportional noise variants and clean/noisy pairing and CE-view switches. Validate predicted energy, mask counts, CE scale and independence on shared fixtures. |
| **EXP-19 · Ablate perturbation direction, masks and branch supervision** | IMP-31, EXP-06 | On shared examples compare the two energy-matched perturbations. In separate contrasts vary one of CE scope, noise scope, tied positions, view pairing or one-/two-branch supervision. Publish realized energy, active denominators and paired outcomes for each contrast. |
| **EXP-20 · Test robustness to wording and value changes** | EXP-06, IMP-08, IMP-16 | Freeze GSM-Symbolic template groups and verified paired perturbations, including answer-changing cases. Grade original and modified problems, report joint correctness and cluster intervals by original problem. |
| **EXP-21 · Assemble the submission evidence** | EXP-06 | At the roadmap’s evidence cutoff, snapshot the completed results, even if optional experiments are still pending. Map each SFT, RL or transfer claim to its executable recipe, checkpoints, split IDs, graders, paired estimates and limitations. Export reproducible tables with seed counts and compute, and label unfinished or inconclusive comparisons explicitly. |
| **EXP-22 · Run the frozen-checkpoint Taylor diagnostic last** | EXP-06, IMP-11 | If compute remains, implement the appendix probe on 64 stratified examples, at least eight independent noise pairs per example and a deterministic zero-noise control. For all four ties compare predicted and observed disagreement across small amplitudes, report uncertainty and breakdown by length or position, and check the centered-logit magnitude/direction decomposition. |
