# MEFTune v1 implementation plan

This document specifies a research framework that runs ordinary SFT, NEFTune, MEFTune, and subsequent RLVR on interchangeable datasets and models. Math is the first workload. The framework must support new domains through adapters and YAML while preserving reproducible comparisons. Everything below describes planned implementation. Library support for a specific combination of model, kernels, packing, checkpoint format, and cluster topology requires a passing integration test against pinned versions.

Read [the project rationale](PROJECT.md) for the scientific definitions and [the experiment roadmap](EXPERIMENT_PLAN.md) for the campaign settings. This plan defines the software and operations needed to execute them. The [ordered ticket backlog](TICKETS.md) lists dependencies and acceptance criteria.

The AWS deployment decision is **standalone EC2 for one GPU host and AWS PCS for multiple hosts**. The detailed deployment plan defines the backend interfaces, regional image contracts, migration rules and acceptance tests. Its CLI examples describe proposed functionality. [EC2 and PCS execution plan](AWS_EXECUTION_PLAN.md)

## 1. The execution contract

Each experiment defines one ordered `stages` list. After Hydra and OmegaConf composition, each item is a complete stage object with a unique `id`, a registered `kind`, named inputs, output contract, resource request and kind-specific settings. The controller executes that list in order. A job can run a single stage, combine different types, or invoke the same type several times under distinct IDs. For example, inference can read a model supplied by Hub ID, local path or S3 URI, and RL can start directly from a compatible external checkpoint. Each stage reads explicitly named artifacts, produces a private workspace, and publishes a manifest. The **controller** owns the experiment on a CPU machine. The **scheduler** allocates resources for each stage. A **distributed launcher** starts the stage’s ranks or rollout services exactly once within its allocation. GPU processes run model operations. The controller can run several experiments and does not hold model weights or relay training batches.

A new stage can start on newly acquired machines. Its named inputs can come from any earlier stage or a configured external source and must be readable independently of those machines. Slurm may assign the same instances to consecutive jobs. Correctness cannot depend on that reuse. This lets us complete SFT, release its GPUs, and later run generation on every checkpoint selected and retained for evaluation. RL rollout inference remains part of RL training and uses its own persistent workers during that stage.

| Workload | Default PCS assignment (see the deployment plan for EC2) | Success artifact |
|---|---|---|
| Resolve config and schedule | On-demand CPU login node, one owner per experiment | Frozen plan, attempt and lineage records |
| Curate and preprocess | CPU queue, scalable to zero | Per-stage/split Parquet, metadata, optional tokenizer cache |
| SFT | All three homogeneous GPU nodes, one DeepSpeed job | Native recovery checkpoints, portable model exports, metrics |
| RLVR | One learner node, two dedicated rollout nodes, one verl driver | Recoverable RL checkpoints, policy exports, rollouts and verifier results |
| Inference | All three GPU nodes in the pilot inference profile | Sharded keyed predictions for each evaluation checkpoint |
| Scoring and reporting | CPU workers where compatible with the scorer | Per-item scores, aggregates and error counts |

## 2. Repository to build

The layout is the implementation target. Dataset-specific and model-specific imports stay in their respective adapters. All infrastructure profiles are optional for a local plan or CPU fixture test.

```text
pyproject.toml                    CLI entry point, core and backend extras
requirements/                     pinned runtime locks for training, rollout and CPU evaluation
containers/                       reproducible GPU/CPU images, CUDA and kernel build records
configs/
  base.yaml                       run-wide storage, tracking, controller and deployment defaults
  deployment/                     physical execution profiles for local CPU, single-host EC2 and PCS
  models/                         model source, tokenizer, chat serialization and capabilities
  datasets/                       one config per source or benchmark, including formatting and grading
  data_mixtures/                  source membership, weights, routing, limits and sampling
  meftune/                        SFT objective presets, token selectors, noise and tie strategies
  stages/                         curate, prepare_sft, sft, rl, infer, evaluate and reusable stage policies
  sweeps/                         Optuna search spaces, trial budgets and selection rules
  experiments/                    ordered jobs that import components and override individual values
src/meftune/
  cli.py                          image build, study, plan, run, submit, status and resume
  configuration/                  typed configs, Hydra composition, validation, hashing
  orchestration/                  plan, stage registry/contracts, controller, retries
  artifacts/                      model resolver, store, manifests, checkpoint publisher
  data_mixture/                   base.py, mixture.py, splitting.py, schema.py,
                                  nemotron_sft_math_v4.py, nemotron_rl_math_v2.py, gsm8k.py, math500.py
  models/                         base.py, qwen35.py, template and tokenizer capabilities
  objectives/                     embedding noise, view construction, ties, masked reductions
  stages/                         curation, token preparation, training, generation, scoring dispatch and reporting
  training/sft/                   SFT stage integration, objective wiring and native checkpoint hooks
  training/rl/                    VerlTrainer wrapper, input mapper, reward and rollout adapters
  inference/                      vLLM generation adapter and prediction shards
  infrastructure/                 image release builder, local, EC2 and PCS launchers, node roles, Spot watcher
  tracking/                       rank-aware metrics, W&B integration, Optuna controller
vendor/trl/                       pinned SFTTrainer source with local edits, upstream license and revision
infra/aws/                        standalone EC2 and PCS profiles, launch templates and storage setup
  images/                         release recipes, per-target AMI manifests and smoke tests
  ec2/, pcs/                      separate provisioning resources and attach-time capability checks
scripts/                          preflight and parity entry points, checkpoint restore drill
run_artifacts/                    ignored local filesystem view of runs
tests/                            unit, adapter, reference parity, distributed, interruption and E2E
```

Keep the seven config groups independently selectable. `base.yaml` is a root file for run-wide defaults, including the W&B project, artifact locations and image release. The stage preset owns its DeepSpeed or verl settings, resource request, decoding parameters and checkpoint cadence as applicable. A reusable checkpoint policy can live in `stages/checkpoint_sweep.yaml` and be imported into the `checkpoints` field of either training stage. Each stage records the effective values. An experiment or sweep can override nested settings without adding a directory or editing Python. Promote a policy to its own group when it acquires independently selected variants across several jobs. Deployment templates and image build recipes live under `infra/aws/`.

The controller uses dependency injection. Hydra selects an adapter class using `_target_`. Use OmegaConf structured dataclasses to validate the settings of that adapter. Choose one construction path per component: a component factory supplies the typed settings and its execution context to the selected adapter. Keep a small registry for public stage kinds and output capabilities. Adding a dataset source requires its adapter, config dataclass and YAML. It must not require changing a dispatch ladder in the pipeline. [Hydra object instantiation](https://hydra.cc/docs/advanced/instantiate_objects/overview/) · [Hydra Defaults List](https://hydra.cc/docs/advanced/defaults_list/)

### Architecture diagrams

**Who runs an experiment.** A stage allocation can finish while CPU workers are still publishing its outputs. The controller schedules a consumer once the required manifest is durable. On a local run the same interfaces use subprocesses and a local artifact store.

```mermaid
flowchart TD
    cli["cli.py"]
    build["infrastructure: image builder"]
    release["Verified regional image release"]
    study["tracking: Optuna study"]
    recipe["Selected SFT recipe manifest"]
    config["configuration: compose and validate"]
    plan["orchestration: build ordered plan"]
    ctl["orchestration: CPU controller and run ledger"]
    launch["Local CPU, EC2 supervisor or PCS Slurm launcher"]
    stage["stages: one logical stage driver"]
    work["Attempt workspace on EBS or shared FSx"]
    pub["artifacts: CPU publisher"]
    store["Durable manifests and objects in S3"]
    metrics["tracking: attempt metrics and W&B"]

    cli -->|image build| build
    build -->|publish once| release
    release -->|pin deployment| config
    cli -->|study| study
    study -->|publish selection| recipe
    recipe -->|pin SFT settings| config
    cli -->|plan, run or submit| config
    study -->|trial overrides| config
    config --> plan
    plan -->|run or submit| ctl
    cli -->|status or resume by run ID| ctl
    ctl -->|stage spec and input references| launch
    launch -->|allocate and start| stage
    stage -->|ranks write disjoint shards| work
    work -->|closed files and inventories| pub
    pub -->|verify then commit| store
    store -->|committed outputs| ctl
    store -->|materialize inputs before launch| work
    work -->|verified input files| stage
    stage -.->|reduced metrics| metrics
    store -.->|development result for trial| study
```

**What a stage calls.** Each stage kind has one handler. Arrows below denote calls within a stage allocation. Data that passes between allocations travels through the manifests in the first diagram. Both offline scoring and rollout rewards reach the same dataset method.

```mermaid
flowchart LR
    curate["stages/curate"]
    prep["stages/prepare_sft"]
    sft["stages/sft"]
    rl["stages/rl"]
    infer["stages/infer"]
    score["stages/evaluate"]
    data["data_mixture: source and mixture adapters"]
    model["models: tokenizer, template and weights"]
    train["training/sft"]
    trl["vendor/trl: SFTTrainer"]
    obj["objectives: views, CE and tie"]
    verl["training/rl: VerlTrainer and reward worker"]
    engine["inference: model requests and output shards"]
    grade["data_mixture: DatasetAdapter.evaluate"]

    curate -->|normalize and route| data
    curate -->|count rendered tokens| model
    prep -->|render structured examples| data
    prep -->|tokenize and mark spans| model
    sft --> train --> trl
    trl -->|configured loss hook| obj
    obj -->|forward noisy views| model
    rl --> verl
    verl -->|load policy from resolved export| model
    verl -->|grade rollout| grade
    infer --> engine -->|load model and tokenizer| model
    score -->|grade saved responses| grade
```

### Interfaces that cross a process boundary

Use the following types in the project interfaces. Python objects such as a tokenizer, an OmegaConf resolver, or a live model are constructed in the process that uses them. The frozen plan and artifact records contain serializable values.

| Type and owner | Required fields and boundary |
|---|---|
| `ExperimentConfig` in `configuration/schema.py` | Typed model/dataset/mixture bindings, shared defaults and the ordered list of fully composed stages. Each stage has an ID, kind, typed settings, input bindings, declared output names and a resource request. Keep component selections and versions in the resolved config. |
| `RunPlan` and `StageSpec` in `orchestration/plan.py` | Store the plan fingerprint, ordered stage specs, resolved component identities, dependency edges and expected output kinds. Each input points to an external binding or an earlier stage ID and output key. The plan can describe a future artifact before its bytes exist. Scheduling state and attempt IDs live in the ledger. |
| `StageContext` and `StageInputs` in `orchestration/contracts.py` | At launch, supply run, stage and attempt IDs, attempt workspace, frozen settings, allocation roles, publication fence and the input map keyed by the names in the stage contract below. Input entries carry pinned config bindings or verified manifest references and their materialized paths. Each distributed process derives its rank from its actual allocation. Workers also receive the stage spec and its named output contract. |
| `ArtifactRef` and `ArtifactManifest` in `artifacts/manifest.py` | A reference identifies a kind, immutable manifest location and digest. The versioned manifest identifies the producer and accepted attempt, logical output key, input digests, config/code fingerprints, files with sizes and checksums, and applicable schema, row counts, model step or policy version. A stage manifest maps public output names to those references. |
| `StageResult` in `orchestration/contracts.py` | The logical driver writes its result to `attempts/<attempt_id>/result.json` after closing its writers. It contains a closed file inventory or committed reference for each declared output, plus final counters. The publisher verifies or commits each entry and commits the stage manifest last. Missing required outputs fail the attempt. A worker exit code alone cannot advance the stage. |

Implement a common `Stage.run(context: StageContext, inputs: StageInputs) -> StageResult` interface. The stage registry maps each `kind` to its typed settings, input/output contract and handler factory. Planning reads this metadata on CPU. At execution the factory injects the configured dataset and model adapters, store and metric sink needed by that stage. Import GPU libraries inside worker entry points. For distributed SFT all ranks enter trainer collectives, and only the global leader emits the logical stage result. For RL the verl driver emits it.

Record a stage attempt as submitted, running, publishing, then succeeded when its stage manifest commits. Configuration and capability errors identify the field and stop the job. An interrupted worker group takes the §7 recovery path. A failed upload retries publication against the same closed inventory while it is available. Reconcile the attempt result, scheduler status and manifests on controller restart so an upload retry does not repeat a training run.

### Module implementation contracts

Paths in this section are relative to `src/meftune/` except where the repository root is identified. The method names describe interfaces to implement in this project.

#### Configuration, scheduling and persistence

| Module and entry points | Implementation and handoff | Acceptance check |
|---|---|---|
| `cli.py` · `main(argv) -> int` | Parse the commands in §3 and forward trailing overrides to configuration. `plan` prints the plan, `submit` returns a run ID after recording the controller submission, and `run` returns the terminal result. `status` and `resume` take a run ID and read durable state. Return a nonzero exit status and the offending config path or run/stage/attempt on failure. | From a CPU-only install, plan a multi-stage job and inspect its data and resource dependencies. A launcher spy records zero submissions during planning. Starting training from a published recipe or inference from a checkpoint issues zero image-build or study calls. |
| `configuration/{schema,compose}.py` · `compose_experiment(name, overrides) -> ExperimentConfig` | Compose the seven Hydra groups in §2, resolve the ordered stage list and validate each item against its kind. Bind each selected adapter class to its config dataclass. Freeze a secret-redacted, canonical representation for hashing and worker startup. Report malformed fields with the stage or dataset ID. | A job using one inference preset twice can override only its second copy. An unknown kind, missing binding or invalid mixture ratio fails before submission. |
| `orchestration/{plan,contracts,controller,ledger}.py` · `build_plan(config) -> RunPlan`, `reconcile(run_id)` | Derive dependencies and capability checks from output names and types. The CPU owner persists submission intent, scheduler handle, attempts, accepted commits and failure causes. On each reconciliation, observe existing jobs, and submit only the next eligible stage. Use a stable submission key and attempt fence. Locally use an atomic single-owner ledger. On AWS use a versioned durable ledger with conditional ownership updates. | Stop the controller between scheduler acceptance and recording the handle. A replacement finds the allocation by its submission key, reattaches and eventually commits the stage once. If scheduler state is ambiguous, keep reconciling under the same key. |
| `infrastructure/{backends,local,ec2_single,slurm,worker,interruptions}.py` · `submit(spec, inputs, attempt) -> JobHandle`, `inspect(handle) -> JobState` | Translate resources into a local CPU subprocess, an EC2 host service unit, or one PCS Slurm allocation. Pass the frozen plan URI and IDs to the worker entry point. Start one torchrun agent per SFT host or one job-scoped Ray cluster with one verl driver. Bind instance/node IDs to attempts. Route a Spot warning to the live owner as a save request. Surface role placement, exit status and Slurm restart count to the controller. | Check process counts and placement. Deliver duplicate warnings and kill one rank without warning. Only one replacement attempt owns writes after Slurm requeues the full group (§7). |
| `infrastructure/images.py` · `build_release(spec) -> ArtifactRef` | Resolve the build inputs and reconcile each component against its release record. Drive the §9 build and smoke tests for missing components, then publish the release manifest once. | Run the same build spec twice with a fixture AWS client. The second invocation returns the same manifest and issues zero new build requests. |
| `artifacts/{manifest,store,resolver,publisher}.py` · `resolve(ref, intent)`, `materialize(ref)`, `commit(inventory, fence) -> ArtifactRef` | Implement local and FSx/S3 stores behind the same interface. Resolve Hub, local and S3 model sources by capabilities and pin their content. Stage immutable input files once per shared cache miss. Verify closed inventories and publish manifests conditionally. A repeated commit with identical content returns the existing reference. A conflicting digest or expired fence cannot replace it. Keep native recovery and portable export commits separate. | Kill the publisher after uploading shards and again after native commit. The first partial upload is invisible to readers. A retry finishes any selected HF export from the same saved step. Offline-load its tokenizer and weights (§7). |
| `tracking/{metrics,wandb,study}.py` · `record(event)`, `flush()`, `run_study(sweep)` | Collect attempt-tagged counters, durations and metric numerators/denominators. The logical writer emits reduced values to local artifacts and W&B project `meftune2`. The CPU study owner issues noise/tie overrides, launches trials via the ordinary experiment path, and reports a committed development result to Optuna once per trial. | Disconnect W&B and retain the local metrics. Replay a result after a controller restart and confirm one completed trial. Verify that per-rank token counts reproduce the serial metric. |

#### Data, model and compute backends

| Module and entry points | Implementation and handoff | Acceptance check |
|---|---|---|
| `data_mixture/{base,schema}.py` and dataset source files · `DatasetAdapter[Settings]` | Implement the §4 methods in each source class. Normalize each row to a stable sample/problem ID, structured prompt or messages, optional demonstration/reference, source revision and split. `render_inputs` returns the task’s structured messages or prescribed raw prompt. `evaluate(records)` returns keyed grades or native aggregation inputs with grading status. The dataset imports its chosen evaluation library. | Route two sources with different graders through one mixture, including identical row IDs in different sources. Scores must join to the correct source and draw. A training-only dataset is usable for SFT and rejected for a required verifier. |
| `data_mixture/{mixture,splitting}.py` · `curate(mixtures, adapters, tokenizer, writer) -> split inventories` | Merge source settings with entry overrides, resolve problem overlap across all requested mixtures and holdouts, assign problem groups to stage/split, filter by rendered token counts and sample to the configured weights and caps. Stream structured rows to typed Parquet writers. Publish membership fingerprints and counts by source and destination. | The §4 routing fixture reproduces its four expected counts and disjoint problem memberships. Changing CPU worker count preserves the sampled IDs and routing. |
| `models/{base,qwen35}.py` · `ModelAdapter` | Given a verified snapshot, expose tokenizer/template loading on CPU, `render` with role/control spans, embedding lookup, a forward accepting perturbed embeddings, and portable export from saved weights. Preserve normal backend hooks when forwarding a distributed model. Report the model’s text-only, packing, kernel and export capabilities to planning. Workers materialize weights only for the role that needs them. | Reload the same export on a fresh worker. Compare token IDs, control spans and fixed-prefix logits. Enable packed execution for a model only after the cross-document isolation check in §5. |
| `objectives/{masks,noise,tying,objective}.py` · `Objective.compute(batch, model)` | Take the prepared IDs, labels, spans, real lengths, boundaries and view RNG state. For a padded batch, IDs, labels and masks have shape `[B,T]`. `NoiseStrategy.apply` takes floating embeddings `[B,T,d]`, a Boolean position mask and a per-view RNG, and returns embeddings of the same dtype and shape. Preserve the unperturbed values outside the mask. `TieStrategy.reduce` supplies a differentiable sum over selected rows and a count from two aligned logit tensors with the same vocabulary axis. Return a differentiable training loss plus detached term totals/counts. Normalize CE and tie over their respective global active tokens, accounting for accumulation and data-parallel gradient averaging exactly once (§5). | With two views, zero noise and zero tie weight, match clean CE gradients. With a nonzero tie, match a dense reference for each of the four losses including a rank with zero eligible ties. |
| `training/sft/{trainer,callbacks}.py` and repository-root `vendor/trl/` · `SFTStageTrainer.run(context, inputs)` | Construct the pinned vendored trainer with typed SFT settings, prepared records, model adapter and objective. Keep TRL label construction, collation, optimizer and DeepSpeed save/restore paths. The patched loss path calls the objective for configured research arms. Save callbacks enqueue the step, expected shard inventory and backend completion information for the CPU publisher (§7). | Run a clean fixture through upstream and vendored trainers, compare labels, gradients and the resumed next update. Replaying a save callback produces one native commit and one selected portable export. |
| `training/rl/{trainer,rewards,rollouts}.py` · `VerlTrainer.run(context, inputs)` | Map curated prompts and a portable starting policy to verl. One driver manages learner and rollout roles. Reward workers call the source dataset’s `evaluate` and return scalar rewards under the configured mapping. Write bounded rollout shards in the RL stage’s `output/rollouts/` with original batch/group/draw IDs before reward or staleness filtering. Preserve native learner and sampler state at checkpoints. | Run a mixed-verdict group, grade its saved completions again offline and compare per-draw outcomes. After interruption a replayed group is identifiable and counted once in the reported token budget and pass@k. |
| `inference/{engine,shards}.py` · `generate(model, requests, decoding) -> iterator of predictions` | Partition by model/export, task, decoding profile and sample shard. Each logical request includes the dataset revision, sample/draw ID and seed. Emit token IDs as available, completion or task-required likelihood, stop reason and timing. Store committed shards under the inference stage. When the dataset selects native harness execution, persist its keyed results for reporting. | Restart with one missing shard. Produce exactly the expected logical request keys, retain distinct draws with identical text, and consume native scores without another model call. |

#### Stage handlers and artifact names

Implement `stages/{curate,prepare_sft,sft,rl,infer,evaluate}.py` against the common stage interface. Handlers bind settings to their backend and name their outputs. A logical name such as `scores` can point to a directory such as `output/item_scores/` through its manifest. The contracts below govern `config://` and `stage://` validation regardless of the stage ID a job chooses.

| Kind and execution owner | Named inputs and implementation | Public outputs and completion check |
|---|---|---|
| `curate` · CPU workers | `mixtures` contains one or more dataset mixtures. Require a named `model` input whenever filtering or sampling uses rendered token counts, so its tokenizer and template enter the curation fingerprint. Call the mixture builder once across the requested destinations. | One key per populated destination, e.g. `sft/train`, `sft/validation`, `rl/train`. The manifest includes membership, provenance and exclusion counts. Fail if a downstream required split is empty. |
| `prepare_sft` · CPU workers | `data` is a curated SFT split and `model` supplies the tokenizer/template. Run the SFT preprocessing path, preserving TRL labels, spans, original lengths, document boundaries and sample IDs. Key its cache by the §4 fingerprint. | Prepared records keyed by split, e.g. `train`. Verify row-to-token mapping and cache fingerprint. The SFT collator owns any enabled packing and uses identical boundaries for both views. |
| `sft` · training ranks and one leader | `model` supplies initial weights and `data` supplies prepared SFT records. Bind objective, optimizer and checkpoint settings, then invoke `SFTStageTrainer`. A resumed attempt also receives a verified compatible native checkpoint. | `final_model` (full HF export), `checkpoint_index`, `metrics`. Index entries distinguish native and portable capabilities and identify selected steps. Stage success waits for the required commits. |
| `rl` · one verl driver per allocation | `model` supplies the initial policy and `data` a curated RL prompt split with verification metadata. Bind resource roles, rollout settings and reward mapping, then invoke `VerlTrainer`. Restore native state on a same-stage resume. | `final_model`, `checkpoint_index`, `rollouts`, `metrics`. The rollout manifest inventories all completed groups, including those excluded from updates, with policy version and attempt lineage. |
| `infer` · allocated inference workers | `models` selects a model binding, portable export or retained exports from a checkpoint index. `tasks` selects pinned dataset protocols and prompt rows. Materialize inputs, enumerate the expected draw keys and dispatch to the inference backend. | `predictions` indexes keyed model outputs or keyed native harness results, tagged by response kind. Record requested and completed counts per profile. Retry missing required shards before completion. |
| `evaluate` · CPU scoring workers for saved responses | `predictions` accepts inference results or a compatible rollout manifest. `tasks` supplies matching protocols and reference rows. Join references by dataset revision and sample ID, preserve each draw’s ID, then grade or consume compatible committed scores and apply the task reducer. | `scores` contains keyed outcomes and grading status. `metrics` contains aggregates, coverage and denominators including pass@k where applicable. Flag missing or ambiguous joins and preserve the protocol’s parse-failure policy. |

For example, an RL stage named `policy` can appear after post-SFT inference and still read `stage://fit/final_model` and `stage://curate/rl/train`. The controller resolves each key through the producing stage’s committed manifest. The RL workers consume verified files on FSx, and the driver exposes its new rollout inventory as `stage://policy/rollouts`. Post-RL inference can read `stage://policy/checkpoint_index`. An offline pass@k job can read the rollout manifest directly and use the recorded rewards or regrade the saved completions.

#### Build sequence and integration checks

1. **Wire a local job before adding GPU dependencies.** Implement configuration, artifact references, the stage registry, controller ledger, local launcher and the stage worker entry point. Drive two fixture handlers through the real CLI. The second reads a committed output from the first. Interrupt between file creation and manifest publication, restart the controller, and verify the consumer sees precisely one accepted result. Exercise missing input, forward reference, wrong artifact kind and stale-attempt writes.
2. **Deliver the CPU data path.** Implement the initial dataset classes, mixture builder, model tokenizer/template interface, curation, SFT preparation and evaluation handlers. Use small pinned rows to prove routing, label alignment and grader dispatch. Package the console entry point in `pyproject.toml` and verify a CPU environment can import and execute these stages with just its declared extras.
3. **Deliver one real checkpoint handoff.** Implement objectives, SFT integration and checkpoint publication. Run plain SFT and a two-view tie on the same 4B base checkpoint. Start a fresh inference process from the committed HF export and score its predictions through its dataset class. Test exact SFT resume separately from inference load. Wire `tracking/study.py` to held-out SFT accuracy. Run the short 4B tuning jobs on the training split and select recipes by their held-out development scores. Once the study publishes the recipes, train all three arms from the original base on the complete eligible training split, then score them. Open RL work once the held-out comparison shows promising gains against standard SFT and tuned NEFTune.
4. **Commission distributed execution.** Bind the same worker interfaces to Slurm, DeepSpeed and verl. The version locks in `requirements/`, image builds in `containers/` and `infra/aws/images/`, and cluster definition in `infra/aws/` produce the release manifest consumed by preflight (§9). Keep GPU kernel and multi-node tests in the relevant stage images. Exercise rollout persistence, node failure, fenced recovery and checkpoint export with the §7 drills.
5. **Verify the experiment path.** Exercise the remaining ordered examples in §3 when their stage backends are qualified. Check W&B attempt lineage, retained checkpoints, inference coverage, rollouts and eval metrics from one run directory. Put repeatable checks in `tests/` and expose the target-stack preflight, trainer parity and restore drills through `scripts/`. The milestone table in §10 identifies which checks apply to the SFT pilot and which qualify the later stack.

## 3. CLI, job composition and validation

Implement `meftune image build --spec PATH`, `meftune plan --experiment NAME`, `meftune run --experiment NAME`, `meftune submit --experiment NAME`, `meftune status RUN_ID`, `meftune resume RUN_ID` and `meftune study --sweep NAME`. Accept trailing Hydra overrides after `--`. `plan` composes `configs/experiments/NAME.yaml`, resolves types, prints the ordered dependency graph, the artifacts it expects and the node roles it will request. It contacts no training scheduler. `run` executes against the configured launcher, and `submit` detaches exactly one controller job. `resume` reconciles scheduler and artifact state before making a new attempt. A launcher dry run prints commands, image digests, required capabilities, and paths.

### Build an image, run a study, or run an experiment

These are three independently invoked CLI workflows. The image release can serve many clusters. A study uses ordinary short training and evaluation jobs internally. A full SFT job consumes the recipe selected by a completed study.

| Planned command | What it owns | What the next job consumes |
|---|---|---|
| `meftune image build --spec infra/aws/images/release.yaml` | Read the regional build spec, build affected CPU/GPU images, run §9 smoke tests and publish a release. Key it by AWS account, region, architecture, base image, recipes and dependency/container inputs. Repeating the command with identical inputs returns the verified release or reconciles an in-progress build. | A release manifest with regional AMI IDs and stage container digests. Pin it via `deployment.image_release` when provisioning the cluster and planning jobs. |
| `meftune study --sweep nemotron_4b` | The on-demand CPU controller opens or resumes the named Optuna study. Submit each planned short SFT and its development evaluation through the same selected deployment backend used for ordinary runs. Publish the selections once the declared comparisons have valid results. | Immutable recipe manifests for the best setting in each noise scheme × tie loss combination, the overall MEFTune selection and the separate NEFTune selection. Print their URIs. |
| `meftune run --experiment NAME` or `meftune submit --experiment NAME` | Compose and execute only the job’s ordered stages. A confirmation SFT stage binds its recipe URI. An inference-only job binds a model or checkpoint index. A same-run resume reads the frozen plan and native checkpoint. | The experiment records the effective settings and recipe digest alongside each trained export. Inference and downstream RL can use that export directly. |

For example, these planned commands build a release, run the 4B study and submit a confirmation job. Pin the release URI printed by the first command in `deployment.image_release` for the cluster and study. Pass the immutable recipe URI printed by the study into each confirmation job.

```sh
meftune image build --spec infra/aws/images/release.yaml
meftune study --sweep nemotron_4b
meftune submit --experiment sft_only -- _fit.recipe_ref=s3://example-bucket/meftune/studies/STUDY_ID/recipes/meftune.json
```

Add a nullable `recipe_ref` to the SFT stage. With a reference, the planner materializes the selected objective, noise scheme, amplitude, tie type, numeric weight and token selectors from the manifest before allocating GPUs. Include its content digest in the frozen stage. Reject an explicit conflicting objective override with the affected field name. With an inline method or study trial, use the effective Hydra objective. A missing referenced release or recipe reports the URI and the CLI workflow that produces it. Training and inference never launch an image build or tuning study implicitly.

### Compose a stage list

A stage preset is a Hydra mapping. Import it under a local name such as `_fit`, override the fields that differ in this job, then place `${_fit}` in `stages`. OmegaConf interpolates the **whole object**. An experiment can also put a complete mapping directly in the list. Imported names serve only during composition. The list alone sets execution order, including when the same preset appears twice. In a derived experiment, writing `stages` replaces the inherited list, so list every stage you intend to run. [Hydra package placement](https://hydra.cc/docs/1.3/advanced/overriding_packages/) · [OmegaConf node interpolation and merging](https://omegaconf.readthedocs.io/en/2.3_branch/usage.html)

Here is the composition portion of `configs/stages/sft.yaml`. Each importing job inherits the method, trainer and resource settings. A plain SFT job can select the `plain_sft` preset in the same `meftune` group. The `inputs` below are required bindings that the experiment supplies before launch.

```yaml
# configs/stages/sft.yaml
defaults:
  - /meftune@objective: meftune
  - /stages@checkpoints: checkpoint_sweep
  - _self_
id: fit
kind: sft
recipe_ref: null
inputs: {model: '???', data: '???'}
outputs: [final_model, checkpoint_index, metrics]
resources: {queue: gpu, nodes: 3}
sft_config: {assistant_only_loss: false, completion_only_loss: false}
```

The examples use `# @package _global_` on the first line of each experiment. The leading `/` selects from the config root. Putting `_self_` last gives the experiment’s field overrides precedence.

```yaml
# @package _global_
# configs/experiments/sft_only.yaml
defaults:
  - /base
  - /models@model: qwen35_4b_base
  - /data_mixtures@mixtures.sft: nemotron_sft
  - /stages@_curate: curate
  - /stages@_prepare: prepare_sft
  - /stages@_fit: sft
  - _self_
_curate: {inputs: {mixtures: ['config://mixtures.sft'], model: 'config://model'}}
_prepare: {inputs: {data: 'stage://curate/sft/train', model: 'config://model'}}
_fit: {inputs: {data: 'stage://prepare/train', model: 'config://model'}}
stages: ['${_curate}', '${_prepare}', '${_fit}']
```

```yaml
# @package _global_
# configs/experiments/rl_only.yaml
defaults:
  - /base
  - /models@model: qwen35_4b_base
  - /data_mixtures@mixtures.rl: nemotron_rl
  - /stages@_curate: curate
  - /stages@_policy: rl
  - _self_
_curate: {inputs: {mixtures: ['config://mixtures.rl'], model: 'config://model'}}
_policy: {inputs: {model: 'config://model', data: 'stage://curate/rl/train'}}
stages: ['${_curate}', '${_policy}']
```

```yaml
# @package _global_
# configs/experiments/evaluate_only.yaml
defaults:
  - /base
  - /models@model: qwen35_4b_base
  - /datasets@panel: gsm8k
  - /stages@_decode: infer
  - /stages@_score: evaluate
  - _self_
_decode: {inputs: {models: 'config://model', tasks: 'config://panel'}}
_score: {inputs: {predictions: 'stage://decode/predictions', tasks: 'config://panel'}}
stages: ['${_decode}', '${_score}']
```

```yaml
# @package _global_
# configs/experiments/sft_evaluate.yaml
defaults:
  - sft_only
  - /stages@_decode_sft: infer
  - /stages@_score_sft: evaluate
  - _self_
_decode_sft:
  id: decode_sft
  inputs: {models: 'stage://fit/checkpoint_index', tasks: 'stage://curate/sft/validation'}
_score_sft:
  id: score_sft
  inputs: {predictions: 'stage://decode_sft/predictions', tasks: 'stage://curate/sft/validation'}
stages: ['${_curate}', '${_prepare}', '${_fit}', '${_decode_sft}', '${_score_sft}']
```

```yaml
# @package _global_
# configs/experiments/sft_rl_evaluate.yaml
defaults:
  - sft_evaluate
  - /data_mixtures@mixtures.rl: nemotron_rl
  - /stages@_policy: rl
  - /stages@_decode_rl: infer
  - _self_
_curate: {inputs: {mixtures: ['config://mixtures.sft', 'config://mixtures.rl']}}
_policy: {inputs: {model: 'stage://fit/final_model', data: 'stage://curate/rl/train'}}
_decode_rl:
  id: decode_rl
  inputs: {models: 'stage://policy/checkpoint_index', tasks: 'stage://curate/sft/validation'}
stages:
  - ${_curate}
  - ${_prepare}
  - ${_fit}
  - ${_decode_sft}
  - ${_score_sft}
  - ${_policy}
  - ${_decode_rl}
  - id: score_rl                    # a complete inline stage uses the same contract
    kind: evaluate
    inputs: {predictions: 'stage://decode_rl/predictions', tasks: 'stage://curate/sft/validation'}
    outputs: [scores, metrics]
    resources: {queue: cpu, nodes: 1}
```

For a one-off, `_decode_rl.resources.nodes=2` changes only post-RL inference. For a baseline, `meftune@_fit.objective=plain_sft` swaps the method selected by the SFT preset. Apply CLI or Optuna overrides at composition time. Resolve `cfg.stages` in the parent config context with `OmegaConf.to_container(cfg.stages, resolve=True, throw_on_missing=True)`, validate each item against its kind’s schema, expand any schema defaults and persist the resulting list in the frozen plan. Keep the named model, dataset and mixture bindings that its input URIs reference. Omit private import aliases from the execution plan. Workers receive their complete stage settings and immutable input manifest references.

All five experiment examples resolved with Hydra 1.3.2 and OmegaConf 2.3.1 using fixture components. The check verified ordered stage objects, artifact references, independent node counts for the two inference stages, the SFT objective swap and the inline scoring stage. Trainer and scheduler integration are covered by the milestones in §10.

`config://model` is the named model binding, with an external `model.source` locator and a model adapter. A binding such as `config://panel` selects a dataset’s frozen evaluation specification. A reference such as `stage://curate/sft/train` resolves through the producing stage’s manifest entry `sft/train`. References can target any earlier stage or a committed, externally supplied artifact. Reject missing references, references to later stages, unsupported model capabilities, duplicate stage IDs, missing checkpoint capabilities and invalid split weights during plan validation. Resolve source revisions before training and store the resolved plan, code SHA, image digests, kernel versions and sampling seeds.

## 4. Dataset adapters, mixtures and preprocessing

`DatasetAdapter[Settings]` exposes `load_source`, `normalize`, `problem_key`, `grading_spec`, `render_inputs` and `evaluate`. A normalized record carries `sample_id`, `problem_id`, source adapter name, upstream dataset/revision/config/split/row ID, license/attribution, source subset, target stage/split, source-native structured messages or prompt/completion, reference/verifier fields, and versioned metadata. Distinguish the row or demonstration ID from the grouped problem ID. The dataset adapter maps a native row to the intended prompt, roles, reasoning and reference fields. The model adapter serializes those roles using its pinned tokenizer and chat template. For a benchmark with an exact plain-text prompt or its own harness template, declare that rendering mode in the dataset YAML and apply it once. For chat evaluation, pass structured messages to the model renderer once. Record both revisions so changes in formatting can be reproduced. Keep evaluation references and grading metadata out of prompts sent to the actor.

**Each dataset implements its own evaluation.** Define the following abstract method on `DatasetAdapter` in `data_mixture/base.py`. Each concrete dataset class overrides it and calls the evaluation library that implements its protocol. The dataset YAML pins the task, extraction rules, metric names and library version. `grading_spec` describes the supported inputs and metrics so the planner can validate a job before allocating workers.

```python
@abstractmethod
def evaluate(self, records: Sequence[EvaluationRecord]) -> Sequence[EvaluationResult]:
    """Score a batch from this dataset using its configured protocol."""
```

An `EvaluationRecord` joins a reference with a model response using dataset, sample and draw IDs, checkpoint or policy version, and decoding profile. Preserve grouped responses when the task scores several draws together. `EvaluationResult` carries the corresponding IDs, named metric values or inputs to the task’s native aggregation, and grading status. Include a per-draw correctness flag when the protocol defines one. A training-only source can declare that it has no grading protocol. It remains usable for SFT, and plan validation catches attempts to schedule scoring or verifiable rewards for it.

- **Symbolic math.** In the Nemotron math subclasses, `evaluate` imports Math-Verify locally, applies the configured extraction to gold and completion, and calls `verify(parsed_gold, parsed_answer)` in that order. Record a prediction parse failure separately from a bad reference. The pilot counts an unparseable completed answer as incorrect and excludes invalid references during curation. [Math-Verify usage](https://github.com/huggingface/Math-Verify#example-usage)
- **GSM8K.** Its dataset class loads the pinned lm-evaluation-harness task and uses its filter, result processing and aggregation. When scoring saved responses, retain the harness document, request order and filter inputs needed to reproduce the native task. For a task that requires log-likelihoods, the inference stage produces those model responses or runs the native harness path once. The scoring stage can consume a native result artifact directly. [Harness task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md)

For a mixed panel, the evaluation stage groups records by dataset config and grading revision, instantiates the same dataset classes used during preparation, and calls `dataset.evaluate(records)` on each group of saved responses. It writes keyed results, applies the dataset’s declared aggregation across shards and computes any prespecified cross-dataset summary. Preserve per-source denominators and use each task’s native reducer for corpus metrics. The inference stage owns checkpoint selection, batching, sampling temperatures and number of draws. Validate these against each dataset’s prompt and decoding protocol. Record a deliberate change as a distinct evaluation setting.

An example mixture imports separately owned dataset configs. In the following shorthand `members` is the composition map and `sources` is the ordered, public list of members and their contribution. The effective source settings are the selected member’s typed config overlaid with entry overrides. A single-source mixture uses the same code path as a many-source mixture. For the first 4B comparison, filter the complete Qwen-rendered SFT example at 16,384 tokens inclusive, preserving its structured messages. Record lengths before padding or packing and an exclusion reason for each overlength UUID. Configure SFT preparation and training to accept the full curated length, and validate that no accepted solution gets truncated. After group assignment, select up to 2,048 distinct problem groups from the training partition for tuning. The study inherits the 16,384-token limit from the parent SFT manifest. Record the parent digest and the ordered tuning example IDs. Use the same full training manifest for all three confirmation arms.

```yaml
# configs/data_mixtures/nemotron_sft.yaml
defaults:
  - /datasets@members.nemotron: nemotron_sft_math_v4
  - _self_
seed: 17
max_samples: null
max_total_tokens: null
max_tokens_per_sample: 16384    # inclusive, full rendered SFT example
sampling: {unit: examples, replacement: false}
sources:
  - member: nemotron
    weight: 1.0
    dataset_path: nvidia/Nemotron-SFT-Math-v4
    hf_split: train
    hf_subset: null
    hf_kwargs: {}
    selector: {subset: cot}
    split: [train, validation]
    split_ratios: [0.90, 0.10]
    stages: sft
```

1. Pin the upstream dataset revision and source options. `hf_split` identifies what to fetch. Destination `split` accepts one label or an ordered list with matching `split_ratios`; `stages` works identically with `stage_ratios`. A scalar assigns all eligible groups to that destination. Lists partition groups, with positive finite ratios totaling one. Apply stage assignment first, then split within each stage using separate seed namespaces. Produce the populated cross-product. Record actual group, row, and token counts since indivisible groups and filtering affect achieved proportions.
2. Normalize and deduplicate before partitioning by stable problem keys. Resolve duplicate questions across source files, alternate SFT traces, supplied stage mixtures and benchmark holdouts. First establish explicit precedence (benchmark holdout, held-out evaluation splits, then training) and report conflicting source assignments. Check normalized exact and near-duplicate candidates and retain an audit sample. Pin and share the final memberships across comparison arms. Preserve excluded IDs and reasons, including unresolved source records.
3. Keep `max_tokens_per_sample` separate from `max_total_tokens` and `max_samples`. A member’s explicit per-sample value overrides the mixture default. Token limits use the actual selected tokenizer and templating fingerprint. For SFT, count the full serialized training sequence. For RL, count the restored question rendered through the assistant generation prefix. Keep verifier-only fields outside the prompt. Read both limits from the RL stage config. For the Nemotron RL recipe, set the rendered prompt limit to 16,384 tokens and the generation limit to 16,384 new tokens per completion. At plan validation, require the rollout engine and learner to support at least the sum of the configured limits (32,768 here). Apply the prompt limit in curation and pass the new-token limit to the decoder. Record overlength prompt exclusions separately from responses that reach their generation limit. Filter overlong rows by default; record quantiles and rejected counts by source, stage and split. When model tokenizers differ, disclose changes in membership or use the common eligible intersection for a matched study.
4. Apply `max_samples` and `max_total_tokens` once to the entire mixture across its destinations. With an example cap, allocate source quotas by normalized weights using largest remainders. Divide each source quota across its eligible stage/split pools according to the requested ratios. Sample deterministically without replacement. Spill a shortage into remaining eligible pools in proportion to their quotas and record the shortfall and actual mix. Sum token costs using the pinned tokenizer and stop at the global cap. Indivisible examples may leave unused tokens. The split unit is a problem group, so multiple distinct traces selected for a group always share one destination. Natural-distribution benchmark and evaluation panels are separately frozen artifacts and do not consume a training mixture's quota. Write each populated destination at `output/<stage>/<split>.parquet` and record counts, token costs and fingerprints in `output/manifest.json`.
5. **NVIDIA SFT.** Select the text-only lower-case `cot` subset, confirm its observed values against the registered release, and exclude any tool calls, tool roles or tool-only examples. Keep assistant `reasoning_content` and final `content` separately. Render them once using the recorded model template, delimiting reasoning as defined by that template, and confirm both segments receive the intended response supervision. Preserve terminal tokens, UUID, expected answer and per-row attribution. Test with a fixture whose long reasoning text differs from its short final answer. Filtering a rendered final-only row would produce misleading length statistics. [SFT source and schema](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4)
6. **NVIDIA RL.** Restore the masked public-source rows using the release’s `fill_placeholders.py` semantics and pin the referenced datasets/revisions. Validate the reconstructed question, expected answer, provenance and counts before sampling. Retain any verifier field as source metadata. For this study use external deterministic gradeable rewards, with parse coverage audited; exclude unsupported verifier cases explicitly from training. Disable model tools, external execution, judge feedback and interactions during generation. [RL source and restoration](https://huggingface.co/datasets/nvidia/Nemotron-RL-Math-v2)

**Multi-source routing fixture.** The example below is a test of the general mixture API. Its first adapter supplies both demonstrations and verifiable references. The second supplies only prompts and references. In the actual initial campaign the two NVIDIA adapters each feed their own single-source mixture. Weights govern the whole mixture. Stage and split ratios govern routing within that source.

```yaml
# Excerpt from a test mixture whose two member configs are already imported
seed: 17
max_samples: 1000
max_tokens_per_sample: 8192
sources:
  - member: worked_problems_fixture
    weight: 0.8
    hf_split: train
    stages: [sft, rl]
    stage_ratios: [0.75, 0.25]
    split: [train, validation]
    split_ratios: [0.9, 0.1]
    max_tokens_per_sample: 4096
  - member: questions_fixture
    weight: 0.2
    hf_split: train
    stages: rl
    split: train
```

With 1,000 eligible, distinct one-row groups available in those proportions, this writes **540 SFT train, 60 SFT validation, 380 RL train, and 20 RL validation** rows. Of the RL train rows, 200 come from the second source. A multi-solution version of the fixture must also prove that no problem ID occurs in two destinations. An adapter declaring only prompt/reference capability cannot be routed to SFT without a demonstration.

The SFT stage owns tokenization and packing rules. Execute the cacheable `prepare_sft` portion on CPU workers before reserving GPUs. Cache token IDs, the upstream CE labels, per-position validity, document boundaries, original lengths, sample-to-token mapping, and template-owned prompt, assistant and available final-answer spans alongside the structured records. Cache keys include sorted membership and content fingerprint, tokenizer revision, special tokens, effective training-template hash, TRL revision, effective assistant/completion loss settings, supervision selector and packing strategy. Preserve auxiliary role spans as project metadata separate from TRL’s reserved mask columns so collecting assistant-only metrics cannot narrow full-sequence CE. Keep canonical structured data available for another model or tokenizer. During training pack a given set of documents once, then create both views over the same boundaries. Distributed sharding is rank-aware and deterministic. Persist enough sampling and pack state to replay from an optimizer-step boundary. [TRL SFTTrainer preprocessing and packing](https://huggingface.co/docs/trl/en/sft_trainer)

Initial source fixtures can pin `nvidia/Nemotron-SFT-Math-v4@6ff59db36a066c3382c1febb8d0b4a87d14320c6` and `nvidia/Nemotron-RL-Math-v2@bef4ee9a513461127229e951ba110c10eb318a0f`. The latter’s raw `data/train.jsonl` contains 7,732 distinct UUIDs, of which 3,984 have empty questions and answers with restoration references (1,398 DAPO and 2,586 Skywork). Check these counts only for this exact revision. Validate restored content and counts separately after acquisition. [Pinned RL release](https://huggingface.co/datasets/nvidia/Nemotron-RL-Math-v2/tree/bef4ee9a513461127229e951ba110c10eb318a0f)

## 5. Models, loss and trainer integration

**Model capabilities.** `ModelAdapter` resolves tokenizer/processor, text-only template, model class, embedding lookup, forward signature, target-head logits, portable export and inference-backend name. Register `Qwen/Qwen3.5-4B-Base` first for the pilot and primary comparisons, followed by 9B-Base for replication. Add 0.8B-Base if time remains after 9B. Pin model, tokenizer and processor revisions. The initial 4B snapshot is `1001bb4d826a52d1f399e183466143f4da7b741b`. Use the official text-only pathway of the selected artifact. When the Hub checkpoint also contains vision components, exclude visual input from prompts and verify compatible text-only training/export/loading across the pinned libraries. Record which parameters participated in training. Choose a documented chat template, or supply a versioned project template when the base tokenizer lacks the desired supervision markers. Save it with every portable export. [4B Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) · [9B Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) · [0.8B Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)

**Hybrid architecture is an explicit compatibility test.** Qwen3.5 mixes full attention and Gated DeltaNet linear-attention blocks. FlashAttention-3 covers supported attention operations on Hopper. DeltaNet has convolution and recurrent state of its own. Resetting position IDs or supplying variable-length boundaries only to the full-attention kernel cannot establish isolation across the entire model. With deterministic execution, compare example B alone against `[A,B]` packed, then replace A with unrelated tokens. Check B’s logits, gradients with respect to A, CE, tie losses and noise magnitude, and compare packed/unpacked gradients with fixed noise. Confirm state resets at both convolutional and recurrent boundaries. Record actual full-attention and linear-attention kernels. Until that passes, ship length-bucketed, dynamically padded independent examples. Keep both paths available by config. Check precision-appropriate tolerances against an unpacked reference, representative long sequences, and at least two ranks. [Qwen3.5 architecture](https://huggingface.co/docs/transformers/en/model_doc/qwen3_5) · [FlashAttention-3](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release)

**SFT implementation.** Keep one maintained copy of Hugging Face TRL’s `SFTTrainer` under `vendor/trl/`. Record the upstream commit and license alongside it. The SFT wrapper in `src/meftune/training/sft/` imports that copy, supplies the objective and calls the normal training and save entry points. Package the vendored module under a project-specific import path so the pinned upstream `trl` dependency remains available for helpers and parity tests. Preserve the existing data preparation, callbacks, optimizer, scheduler, gradient accumulation, DeepSpeed and evaluation support; concentrate changes in view construction, loss and metrics. Vendor or depend on each imported helper at the same revision. Audit each upgrade against the stored patch and upstream parity cases. A callback can observe completed saves and request logging. Differentiable view construction and CE belong in the trainer/model path. [TRL source](https://github.com/huggingface/trl/blob/main/trl/trainer/sft_trainer.py) · [HF Transformers callbacks](https://huggingface.co/docs/transformers/en/main_classes/callback)

Each SFT stage passes `sft_config` to TRL and imports its `objective` from `configs/meftune/`. The method preset sets `objective.num_views` independently of the tying weight. Resolve it from the effective recipe before constructing a training batch’s views. With one view, run the clean or noised input once and return its ordinary CE directly. A positive tying weight requires two views. Store the view count in published recipes so confirmation jobs reproduce the same execution path. The following excerpt shows the effective token selectors on a composed SFT stage. Subsequent selector names are relative to `objective`.

```yaml
# Research defaults. sft_config fields pass through to TRL's SFTConfig.
sft_config:  {assistant_only_loss: false, completion_only_loss: false}
objective:
  supervision: {tokens: all}
  noise:       {tokens: all, exclude_special_tokens: [bos, eos], exclude_template_controls: false}
  tying:       {tokens: all}
```

**TRL owns the base CE labels.** Pass the native flags through before dataset preparation. For the research defaults above, structured examples have full-sequence labels. A job can set `assistant_only_loss: true` alone to supervise assistant tokens in conversational data. Use TRL’s effective training template and its generation spans, including the end-of-turn token exactly when the span covers it. Surface unsupported datasets or missing assistant spans during CPU preparation. With `completion_only_loss: true` on conversational prompt–completion data, the two restrictions intersect. Preserve upstream’s format-dependent behavior when a caller passes `completion_only_loss: null`. [TRL loss options](https://huggingface.co/docs/trl/en/sft_trainer#train-on-assistant-messages-only)

Treat the prepared and collated `labels` as authoritative. Apply any additional `supervision.tokens` filter only to still-valid targets. Here `all` adds no filter and `assistant` uses the same template-defined assistant spans. Preserve supplied ignore labels (`-100`) and target values. Both noisy views share the resulting labels. Pair each target with its preceding logit in the same document, performing the causal shift exactly once. Use the final active target count for CE normalization and supervised accuracy. For pretokenized caches, reuse labels only when their preparation settings match the job.

`Objective.compute(batch, model)` derives the noise and tie masks from document IDs, validity, token IDs and template spans. Only the opt-in `tying.tokens: supervised_predictions` reads the final CE predictor mask. For every noise strategy, intersect the selected region with real positions and remove the configured BOS/EOS IDs. Resolve those names through the pinned tokenizer and model adapter, including any configured end-of-turn ID used as EOS. A missing BOS contributes no positions. Record the resolved IDs in the run manifest. Padding is always excluded by position, including when the exclusion list is empty. Pass the noise mask to `NoiseStrategy.apply` and the tie mask to `TieStrategy.reduce`. The trainer retains ownership of device movement, backward pass and distributed reduction.

During CPU preparation, render a short chat with the *effective* training template for each pinned model and inspect token positions, CE target labels, noise eligibility and tied logit rows side by side. Both views retain the entire sequence and the same attention and document boundaries. Setting a row’s noise to zero preserves its input embedding in each view. Its output logits can still differ because earlier content received different noise.

For template-aware noise, set `noise.exclude_template_controls: true`. The template adapter marks the positions used for fixed role headers, turn delimiters and, where present, inserted reasoning delimiters. Use the positions in the rendered example, including multi-token headers. Ordinary occurrences of role text or quoted markup in message content remain eligible. Carry those positions through tokenization, truncation and packing with the same mapping as the input IDs. Include the template and span-policy revision in caches that store these positions. Apply this exclusion to input noise only. On the same tokenization, toggling it must preserve labels, tie positions, and the per-eligible-token noise scale. Test this with a fixture containing an assistant end-of-turn target and a user message that quotes a role name.

The pinned Qwen3.5-4B-Base template renders `<|im_start|>` and `<|im_end|>` around turns and can insert `<think>` and `</think>` around reasoning. The tokenizer registers the reasoning delimiters as ordinary added tokens. Its EOS and PAD are both `<|endoftext|>`. The stock template has no Jinja generation spans. For assistant-only jobs, verify the effective TRL or project training template yields the intended assistant targets, including the turn terminator when intended. [Qwen base tokenizer and embedded chat template](https://huggingface.co/Qwen/Qwen3.5-4B-Base/blob/1001bb4d826a52d1f399e183466143f4da7b741b/tokenizer_config.json) · [TRL assistant masks](https://huggingface.co/docs/trl/en/sft_trainer#train-on-assistant-messages-only)

- Plain SFT takes a single clean pass; NEFTune takes one independently noised pass. Two-view CE takes independent noisy views through shared weights and averages their full-sequence CEs. MEFTune adds `lambda * tie` to that same two-view baseline. A configured zero tie skips tie computation; backend NEFTune hooks must be disabled when the project injects noise. Preserve the no-noise forward path and test equivalence to upstream. Dropout and data order are matched across arms; if dropout is enabled, record explicitly how view RNG streams are managed.
- Draw uniform coordinate noise with amplitude `alpha / sqrt(L*d)` from *each original example’s real length*, including clean boundary tokens in `L`. Provide fixed reference-length scaling, random direction with norm `rho * stopgrad(||e_t||)`, and optional multiplicative zero-mean unit-variance coordinate noise. Use separate strategy configs and realized per-token RMS diagnostics. Assign every sampled occurrence a global ordinal before sharding. Derive its per-document noise stream from the versioned protocol, seed, sample ID, occurrence ID and view, drawing coordinates in document order. Carry the ID through packing and checkpoint replay so a changed worker or row receives the same perturbation. Selecting fewer input tokens leaves `L` equal to the original document length. Record the selected count and realized noise energy. [Migration and parity tests](AWS_EXECUTION_PLAN.md#comparing-runs-across-deployments)
- With the research defaults, score every real next-token target with a predecessor in the same document, including prompt tokens and EOS. `noise.tokens: all` includes prompt and response content subject to the boundary exclusions. `tying.tokens: all` covers every real logit row, including BOS and EOS. Use document membership and validity for padding exclusion, even when PAD and EOS have the same ID. Never connect two packed documents through a target, attention, or recurrent state.
- Support `prompt`, `assistant` and `final_answer` independently for each selector when the adapter provides the spans. For CE, select the **target** token by role, then shift to its predictor in the same document. For noise and role-based tying, select the embedding or logit row at that token. `tying.tokens: supervised_predictions` instead copies the shifted CE predictor mask. Reject unavailable span types at validation. Normalize CE and tie by their own global active counts. A rank with zero local positions still participates in reduction. An empty global term contributes zero and is logged with its zero count.
- Implement four tie strategies. Use vocabulary-mean squared differences for raw and centered logit L2, centered-logit cosine distance for angular agreement, and JSD for next-token distributions. Compute JSD with FP32 `log_softmax`, `log_m=logaddexp(log_p,log_q)-log(2)`, then half the sum of both probability-weighted log ratios over the vocabulary. Temperature defaults to 1. Average each token cost over active positions globally. Centering occurs separately per position and view. Log the unweighted term, its weighted contribution, branch CEs and true token counts. Compare heterogeneous-rank gradients against a serial reference; weighting rank-local means equally can change the objective when ranks see different numbers of supervised tokens. Include accumulation boundaries and the trainer’s native token normalization in this test.
- Import `configs/meftune/tie_centered_logit_cosine.yaml` into the objective’s `tying` field. All four ties implement `TieStrategy.reduce`. At each selected logit row, cast to FP32 and center each view across the entire vocabulary. For centered vectors `c_i` compute `u_i = c_i / max(‖c_i‖₂, norm_floor)` and the token cost `0.5 * sum_vocab((u_1 - u_2)²)`. Compute the inverse norm as `rsqrt(max(sum_vocab(c_i²), norm_floor²))` so the zero case has a finite backward pass. Above the floor the token cost equals `1 − cosine` and avoids subtracting a dot product near one. Use a vocabulary sum here, then the same global mean over selected rows as the other ties. Set the positive `norm_floor` in the strategy config (proposed `1.0e-6` in centered L2 norm units) and freeze it across trials. This extension assigns zero to identical inputs, including two uniform logit vectors, and 0.5 when one vector is uniform and the other reaches the floor. Keep these rows in the reduction. Record the fraction of selected rows with either norm at or below the floor. Compute normalization with gradients through both views.
- Full-vocabulary tensors for two long reasoning traces can dominate memory. Profile peak memory on 4B first, then on 9B before replication. Profile 0.8B if that study runs. Validate token-chunked FP32 objectives against dense reference for values, gradients and peak allocation. Select the union of required CE and tie rows early and chunk the LM head as needed if the forward API supports it; simply chunking an already-materialized two-view vocabulary tensor will not remove its peak. Under vocabulary sharding, obtain each mean from global sums and the true vocabulary size. For cosine, reduce the centered squared norms globally before normalization, then sum the squared unit-vector differences over all shards with autograd-correct collectives. Exclude any vocabulary padding from these operations. JSD probabilities and log sums also span the full vocabulary. Treat fused CE or logits-free kernels as opt-in only for compatible arms. Keep a small reference implementation to detect numerical drift.

**RLVR.** `VerlTrainer.run(StageContext, inputs)` stages a portable model and prompt Parquet, maps rows into the pinned verl schema (`data_source`, `prompt`, `reward_model.ground_truth`, `extra_info` as supported) and starts one job-scoped driver. The RL recipe uses ordinary GRPO. The verl reward worker routes each completed rollout by dataset config and revision to its `evaluate` method, then maps its declared per-draw verification result to a scalar reward. Validate that each RL source supplies this capability. The worker preserves draw IDs and grading status for replay in offline scoring. Keep SFT noise and tie code out of actor updates and rollout generation. Put learner and rollout nodes in distinct placement pools and synchronize policy versions through the pinned backend. Hardware separation can imply asynchronous sampling; record policy version at generation start/end, update version, staleness distribution, dropped samples and reference-policy settings. Match these settings across all initialization arms, and only claim strict on-policy operation if verified. Log one row per rollout with prompt/sample/group/batch/rollout IDs, tokens, completion, length/termination, policy version, decoding profile and actual rollout temperature, reward components, verifier status, seed and checkpoint. Preserve each completed group before any training-side reward or staleness filter for the pass@k diagnostic in §8. Store bounded shards continuously and tag attempt/version so resubmitted groups can be tracked. Disable agent tool loops. [verl data preparation](https://verl.readthedocs.io/en/latest/preparation/prepare_data.html) · [GRPO](https://verl.readthedocs.io/en/latest/algo/grpo.html) · [separate rollout pools](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)

## 6. Run artifacts and model inputs

```text
run_artifacts/<run_id>/
  config/resolved.yaml               immutable Hydra config and source revisions
  plan.json                         dependencies, stage IDs, expected artifact kinds
  lineage.json                      run and parent IDs, environment, W&B group
  00_curate/{attempts/,output/}      output/{sft,rl}/<split>.parquet and manifest.json
  01_prepare/{attempts/,output/}     tokenized shards, sampling/pack metadata and manifest
  02_fit/{attempts/,output/}         checkpoints/, exports/, metrics/, checkpoint_index.json
  03_policy/{attempts/,output/}      checkpoints/, exports/, rollouts/, metrics/, checkpoint_index.json
  04_decode/{attempts/,output/}      predictions/<checkpoint_id>/<profile>/<task>/<shard>.parquet
  05_score/{attempts/,output/}       item_scores/, aggregates.json, manifest.json
```

Actual stage numbers and IDs follow the resolved order. Mirror persistent output under a configurable S3 prefix; `run_artifacts/` also describes the local materialized filesystem layout. Each artifact records schema version, producer, owning attempt, kind, IDs of inputs, code/config fingerprint, relative object keys, counts/sizes/checksums and completion status. Each item prediction records run, model/export ID, prompt/sample ID, generation parameters, prompt and completion tokens where available, decoded text, finish reason and output count. Avoid putting every prompt or rollout into the W&B metrics stream.

`ModelRef` accepts a Hub identifier (optionally with revision), local path or `s3://` URI. Stage artifact references resolve into the same interface. An HF acquisition pins a full commit SHA and downloads a snapshot. A local plan submitted remotely registers a shared path or uploads a manifest/snapshot before compute placement. Cache downloads once per accessible filesystem with a lock and integrity check. Materialize cloud references to backend-readable local/shared paths. A preexisting HF-format folder or prefix can be imported by verifying the tokenizer/config and complete referenced weight shards, then registering an inventory. A manifest-backed reference can advertise `portable_model`, `sft_resume`, or `rl_resume` capabilities. Keep portable weights, config, tokenizer and any necessary processing/template assets together. [Hub snapshot downloads](https://huggingface.co/docs/huggingface_hub/en/guides/download)

| User intent | Artifact and behavior |
|---|---|
| Start plain SFT from a base model or from another trained model | Any supported portable model. Initialize a fresh optimizer and data cursor. Create a new stage/run lineage. |
| Start regular RLVR from SFT | The final selected portable SFT export plus the separately curated RL prompts and reference/reward config. Initialize a fresh RL stage. |
| Continue an interrupted training stage | The newest committed compatible **native** checkpoint of that stage. Restore optimizer, scheduler, training position, RNG, and backend-specific data state. Preserve logical stage identity. |
| Start a temperature or other ablation branch | Create a new run ID linked to the immutable parent checkpoint, step, overrides, optimizer-state policy, data cursor policy and additional token budget. Fresh RL jobs from an SFT export reset optimizer and rollout state. A mid-RL switch can inherit compatible native state with documented overrides. Drain the parent sampling queue and start new groups under the child settings. |
| Repeat evaluation on a saved model | Any supported portable model, or a checkpoint index whose entries can be exported. Require the frozen suite/decoding fingerprint for exact result reuse. |

The locator and intent are separate settings. HF, local, and S3 can carry full checkpoints or weights depending on their contents. A weights-only artifact cannot recreate optimizer moments or a sampler cursor. Report missing capabilities before allocation. Detect changes in data/tokenizer/objective, tensor partitioning, optimizer/accumulation, engine version and world size. For v1, true resume uses the tested backend-compatible topology; starting from weights on another topology is a new warm-start job unless a supported conversion is separately qualified. Never silently downgrade an interrupted-stage resume into a warm start.

### SFT → inference → RL → inference as an integration test

For the three-node PCS deployment, mount one campaign FSx for Lustre filesystem at a configurable path such as `/shared/meftune` on the PCS login node, CPU publisher and GPU hosts, and bind that same path inside their containers. Let `stage://` references resolve to an S3-committed manifest and a verified copy on FSx. If the files are absent on FSx, CPU workers materialize them once from S3 before requesting the consuming GPU allocation. The CPU controller passes artifact references. Workers read and write the files directly.

For example, run `math-4b-s01` begins with CPU curation and preparation. These stages publish the SFT shards, tokenization metadata, RL prompt Parquet and their S3 manifests. The following four GPU jobs then use the same Slurm cluster and its pool of three compatible nodes:

| GPU stage | Slurm allocation | What workers read on FSx | What they publish |
|---|---|---|---|
| SFT (`fit`) | All three nodes run one DeepSpeed training job. | Pinned base weights, tokenizer and prepared SFT shards. Each data-parallel worker consumes its assigned samples. | Ranks write native shards into one attempt- and step-specific FSx directory. A CPU publisher commits the configured native backups and full HF exports to S3 and updates the checkpoint index. |
| Post-SFT inference (`decode_sft`) | All three nodes run decoding replicas or tensor-parallel groups. | The retained SFT exports from `stage://fit/checkpoint_index`, the prompt panel and decoding profile. | Workers write disjoint prediction shards keyed by checkpoint, profile and sample. The publisher commits the shards and manifest to S3. A CPU scorer consumes that manifest. |
| RLVR (`policy`) | One learner node and two rollout nodes in one coordinated verl allocation. | The designated SFT HF export and `stage://curate/rl/train`. By default use the planned final SFT checkpoint. If selection uses development scores, the CPU selection step publishes the chosen immutable model reference before RL starts. | Policy checkpoints, versioned rollouts and metrics are staged on FSx and committed under the RL stage’s S3 prefix. The rollout nodes generate training samples throughout this allocation. |
| Post-RL inference (`decode_rl`) | All three nodes become decoding workers. | Retained HF policy exports from `stage://policy/checkpoint_index` and the frozen evaluation inputs. | Separate prediction shards and scores go to the post-RL stage’s workspace and S3 manifest. Both evaluations retain their input checkpoint IDs. |

Use this sequence as an integration test. Verify that the two inference stages publish separate manifests, that RL reads the configured SFT checkpoint across the intervening inference stage, and that a retry of post-RL inference preserves the earlier stages’ outputs. Exercise the same controller with standalone inference against an external model and with SFT followed directly by RL.

Each GPU job releases its allocation and stops its processes. The next job starts its own stage container and loads its named inputs. Slurm can reuse idle instances with no reboot, or provision equivalent instances from the pinned AMI after scale-down or interruption. The PCS login node and shared mount span the transitions. FSx copies with matching hashes are reused between stages. A later cluster can also restore the same files from S3. [PCS cluster layout](AWS_EXECUTION_PLAN.md#1-where-each-process-runs)

**When step 1,201 can start.** Suppose the job pins step 1,200 for evaluation. With synchronous native saves, training pauses while all participating ranks snapshot step 1,200, close their shards on FSx and finish the save handoff. The trainer can then start step 1,201. The CPU publisher reads the same files on FSx, verifies and commits the native backup to S3, and independently of the training loop builds, verifies and uploads the full HF export. Recovery can use step 1,200 after the native commit. Offline inference can use it after the HF commit. A qualified asynchronous backend may resume earlier once it owns an immutable copy of all required state. Its write-completion fence still gates publication and release of the GPU hosts. If the backlog fills the reserved staging space, backpressure may delay a later save. If a node dies after step 1,237 and 1,200 is the newest committed native state, the requeued allocation replays 37 steps.

Here are three examples of the planned CLI, using an illustrative S3 bucket:

```sh
meftune status math-4b-s01
meftune resume math-4b-s01
meftune submit --experiment evaluate_only -- model.source=s3://example-bucket/meftune/run_artifacts/math-4b-s01/02_fit/output/exports/step-1200
```

`resume` uses the controller ledger plus the native checkpoint. `evaluate_only` uses exported weights and the evaluation profile, which can be overridden independently. A mounted filesystem path or pinned Hub model can be supplied through the same `model.source` field.

## 7. Checkpoint publication, failure recovery and Spot

A native checkpoint stores the training state needed for a same-stage restart. A checkpoint retained for evaluation or model handoff also gets a complete Hugging Face directory for that exact step. The index links both artifacts to the run, stage, attempt, optimizer step and policy version, and records the selection reason and readiness of each. Freeze the portable checkpoint schedule before training so pending exports are distinguishable from saves intentionally skipped. The GPU allocation may finish before the export queue drains. Stage publication waits for all required commits, including the final full HF export.

A materialized checkpoint looks like this (the stage index resolves the immutable attempt-specific S3 keys):

```text
output/checkpoints/step-1200/        backend-native shards and training state, commit.json
output/exports/step-1200/            HF model directory accepted by from_pretrained
  config.json                       actual trained architecture and vocabulary size
  generation_config.json            generation settings and stop IDs when applicable
  model.safetensors                 or all numbered shards + model.safetensors.index.json
  tokenizer_config.json             and tokenizer.json / vocabulary, merges or model files
  ...                               effective special tokens, chat template, processor assets
output/checkpoint_index.json         native commit, HF export manifest, readiness and hashes
```

Use the model adapter’s full-weight exporter and the pinned tokenizer/processor’s `save_pretrained`. Preserve the effective training template, added tokens, any required model code, and architecture-specific assets in the HF-supported layout. Copy the resolved, secret-redacted experiment config into `meftune/resolved.yaml` under each export for reproducibility. The HF directory must load on its own, including for an RL policy or a run initialized from a local model. If adapter tuning is enabled, qualify a full-weight materialization for the adapter before using that recipe. Validate every weight-index entry and file hash. On a CPU worker with an empty Hub cache, offline-load the exported model and tokenizer/processor, check token IDs and template rendering, and commit the export manifest only on success. Qualify parameter conversion with fixed-prefix logit parity against a same-step backend reference. Keep native optimizer, schedule, RNG and input state for exact resume. [HF model save/load](https://huggingface.co/docs/transformers/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) · [DeepSpeed weight consolidation](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)

**The save callback hands off to one CPU publisher per checkpoint.** In SFT use `TrainerCallback.on_save` gated on the global main process. In RL use the pinned verl driver’s checkpoint callback. The hook executes in the trainer process and enqueues a small durable record containing the checkpoint identity, staged path and expected shard inventory. A CPU queue worker claims it idempotently. With asynchronous saves the notification may arrive before I/O finishes. Wait for backend completion and closed, verified files before committing native state. On native commit, enqueue a full HF export for each selected evaluation or handoff step. Record a recovery-only or staging-only decision for other steps according to the policy below. Parallel CPU workers may serve different checkpoints. On publisher/controller restart, reconcile backend completion records and committed native manifests with the index to recover missed notifications and unfinished exports. A duplicate callback or an export retry must converge on the same artifacts. [HF callbacks](https://huggingface.co/docs/transformers/en/main_classes/callback) · [verl callback timing](https://verl.readthedocs.io/en/latest/advance/checkpoint.html)

1. **Save on an optimizer boundary.** Use Trainer’s checkpoint schedule with `save_only_model=false`; all participating ranks enter the DeepSpeed collective and save native shards to an attempt-specific shared path. Capture Trainer state, optimizer/scheduler, precision scaler where used, per-rank RNG, project noise RNG if stateful, the sampling/pack cursor and source hashes. Ensure the pinned combination resumes without re-skipping or double-skipping input. Persist save intent before calling the backend. After a successful collective save, record completion on shared storage so the publisher can recover a missing notification. Async backends record completion only after their pending writes finish. In DeepSpeed a rank-zero-only call to `save_checkpoint` may hang. [HF Trainer resume](https://huggingface.co/docs/transformers/en/main_classes/trainer) · [DeepSpeed checkpoint and export](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)
2. **Use verl’s native save contract.** Configure full actor model, optimizer and extra state; include any enabled auxiliary learner state. Preserve run topology, policy checkpoint/version, scheduler, RNG, dataloader cursor, and for the separate async trainer the TransferQueue state and its metadata as required by the pinned version. Persist reference-policy provenance. A final actor export alone is suitable for inference. Qualify restore of a partially completed rollout group and idempotent rollout logs. Bitwise replay of asynchronous sampling is a stronger property requiring independent evidence. [verl checkpoint guide](https://verl.readthedocs.io/en/latest/advance/checkpoint.html) · [async dataloader state](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)
3. **Upload already-closed shard files on CPU.** In the AWS shared-filesystem profile, CPU workers read closed files from FSx even after a GPU instance is reclaimed. Select uploads by the checkpoint policy. A direct-upload profile can instead have ranks upload their disjoint closed shards before releasing their only copy. A separate publisher validates required shard count, sizes and integrity hashes, then conditionally creates a small immutable `commit.json` in S3. Each attempt uses a unique prefix. Publish `latest` only if its previous version matches and the new training step advances. An S3 prefix has multiple objects; listability or a movable directory name cannot certify a checkpoint. Do not treat multipart ETags as universal file-content hashes. Bound background uploads and apply controlled backpressure if storage falls behind. Never delete a local or native source still required for undurable recovery, export, or an active read. Stage completion waits for durable manifests. [S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)
4. **Keep recoverability independent of a warning.** Set the periodic native save interval in the stage config and use the same optimizer-step interval across matched arms. Track last durable global step and age, checkpoint stall and upload backlog. Use the backend’s node-local interruption signal or an authorized EventBridge/SQS feed, as specified in the AWS deployment plan. At allocation start record EC2 instance IDs, Slurm nodes/job ID and the active attempt. Match the warning to that mapping, deduplicate by event ID, and coalesce warnings for several nodes in the same attempt. Ignore stale mappings. Persist one save request and its timestamp before acknowledging the message. The SFT leader or verl driver polls that request and coordinates the native save across ranks at the next optimizer boundary if the group is healthy and time permits. A save already underway can satisfy the request. On PCS the warning handler coordinates requeue with Slurm. On standalone EC2 the host supervisor coordinates a safe stop. Capture the outcome even if the deadline expires. EC2’s typical two-minute interruption notice is best effort; the last completed periodic save is the fallback for abrupt loss. [EC2 interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html) · [EventBridge queue targets](https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-targets.html)
5. **Relaunch a coherent worker group.** On PCS, a lost Spot worker can produce `NODE_FAIL`. Reconcile Slurm’s requeue status with the saved attempt receipt. The standalone EC2 controller restores on a replacement host under the EC2 recovery contract in the deployment plan. On PCS, submit fixed-size training with `sbatch --requeue`. On requeue the batch entry point runs again with the same Slurm job ID. Register a fresh attempt for the scheduler restart, fence writes from the expired attempt and retain the stable run/stage ID. Resolve the newest compatible native commit on the accepted lineage. Verify its shard inventory and integrity, recover an earlier verified commit if the newest is unreadable or incomplete, and record the actual restored step. When committed history exists but none can be restored, report a recovery failure. When no save has ever committed, use the stage initialization. Pass the resolved native path explicitly to the SFT or verl resume API before consuming the next batch. A pending HF export can finish on CPU during the restart. For PCS, submit a new job only after the previous allocation and all requeues are terminal. Old ranks lose their publication fence on takeover. [Slurm requeue semantics](https://slurm.schedmd.com/sbatch.html#OPT_requeue) · [Backend recovery contract](AWS_EXECUTION_PLAN.md#5-data-movement-publication-and-failure-recovery)
6. **Test failure cut points.** Kill before native rank completion, midway through upload, after an S3 commit before local acknowledgment, during CPU export, within rollout generation, and after half the eval shards finish. Only a committed compatible manifest may restore. Replaying the controller must not allocate duplicates, regress `latest`, double-count sampled problems or reuse incomplete generations. Attempt-specific logs can retain evidence of replayed work. Confirm export model/tokenizer equality across fresh- and recovered-stage paths and test fresh-generation parity on a fixed prompt.

### Checkpoint upload cadence and storage limits

The checkpoint config controls the local save interval, S3 recovery cadence and portable export cadence independently for each training stage. Preserve the existing all-checkpoints evaluation option. The following example spaces out portable exports while retaining recent recovery checkpoints.

```yaml
# configs/stages/checkpoint_sweep.yaml (imported into the training stage’s checkpoints field)
native:
  s3_every_k_periodic_saves: 1
  s3_keep_last: 2
  pin_steps: []                  # exact-resume or optimizer-preserving branches
hf:
  every_k_periodic_saves: 5
  include_unscheduled_saves: false
  pin_steps: []                  # evaluation, warm-start or downstream handoff
```

Count scheduled optimizer boundaries starting at one within each stage. Anchor the ordinal to the original schedule across retries. Warnings and duplicate callbacks do not advance it. Force native S3 upload on the final step, explicit native pins, selected HF steps and completed interruption-triggered saves. Always export the final model and HF pins, merging overlapping reasons into one save per accepted step. Validate positive strides and a recovery window of at least one. Setting the HF stride to 1 and including unscheduled saves restores full HF export coverage. Setting the *native* stride above 1 additionally cuts native upload traffic, but several FSx saves may then fall between recoverable S3 points. Show that longer potential replay interval when composing the job. Keep the native stride at 1 for the initial Spot pilot.

Offline inference enumerates the entire declared evaluation set. Wait or retry for any missing required export. Keep these HF copies pinned in S3 through evaluation, selection, queued downstream jobs and the configured reproducibility period. Pin the corresponding **native** state in advance for branches that need optimizer or sampler history. Once all copies of an unselected step have expired, later evaluation or branching at that step requires replaying training. Match the evaluation grid across comparison arms.

**Reclaim by artifact and location.** The controller records pins and active reader/writer leases. A cleanup worker rechecks them when claiming a deletion, so a queued evaluation, resume or export cannot race cleanup. Keep hashes, sizes, selection decisions and deletion history in the index after eviction.

| Location | When bytes may be reclaimed |
|---|---|
| FSx staging and per-host scratch | Release the exact staged files after their required S3 commits pass integrity checks and all readers, GPU writers and converters have released them. A re-downloadable source may be evicted while an evaluation remains queued if its S3 copy is pinned. A deliberately local-only save becomes eligible once superseded by a newer durable native commit. Reap incomplete attempts only after fencing them. |
| Native checkpoints in S3 | Per stage lineage, retain the newest two verified recovery commits in the example profile. Rotate older unpinned state only after newer commits are verified and pending conversions or native branch consumers are satisfied. This bounds retained bytes even when every native save is uploaded. |
| Full HF exports in S3 | Retain every selected export until all downstream consumers and retention pins are satisfied. Keep final and explicitly archived models under their configured archive policy. Expire only run-owned eligible versions. In versioned buckets, account for noncurrent versions and set lifecycle rules for eligible prefixes or tags. [S3 version expiration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/DeletingObjectVersions.html) |

**Enforce checkpoint storage limits.** Count native recovery shards and HF exports separately. Include temporary consolidation files, rollouts, predictions and caches in the storage budget. For a 4B-parameter model stored at two bytes per parameter, weights alone are about 8 GB decimal. Across 40 trials with 20 periodic saves each and the final save on the grid, HF weights would occupy about 6.4 TB at stride 1 or 1.28 TB at stride 5, before native state, exceptions and other data. Reserve FSx space for the next distributed save and in-flight conversions, accounting for queued uploads and active readers. Log free space, backlog bytes/age, bytes uploaded/evicted and retained bytes by tier. Reclaim eligible caches first, then throttle new exports or admission of new trials and apply training backpressure if needed. Test a slow publisher, a failed upload and cleanup competing with a queued eval; each required model must still load from S3 on fresh hosts.

### Which workers restart after a failure?

V1 uses fixed-size training groups. Pin the GPU count, distributed world size, ZeRO stage and any configured tensor, pipeline or data parallel partition sizes in the stage manifest. If a required rank exits, propagate the failure to the selected backend. Configure finite collective and launcher timeouts to catch an unreachable peer and tear down the remaining tasks in that attempt. On PCS the controller reconciles the Slurm requeue. On standalone EC2 it reconciles a supervised retry or a replacement host. Each retry initializes fresh process groups. The new stage entry point checks the recorded topology and image release before restoring the newest compatible checkpoint with a complete S3 commit. The healthy machines can be allocated again. If capacity is short, the job waits for the requested shape under its retry policy. If failure precedes the first committed checkpoint, replay from the immutable stage input and initial seed. [DeepSpeed ZeRO partitions](https://deepspeed.readthedocs.io/en/latest/zero3.html) · [Backend recovery contract](AWS_EXECUTION_PLAN.md#5-data-movement-publication-and-failure-recovery)

| Failure | Recovery boundary |
|---|---|
| SFT worker or training collective | Restart all ranks of the affected SFT stage from the same committed optimizer step. Restore optimizer shards, schedule, RNGs and input cursor together. Discard unfinished gradient accumulation. Keep completed preparation stages and other experiments. |
| RL learner, rollout node or job-scoped Ray driver | V1 restarts the full one-learner/two-rollout allocation. Restore the learner and the checkpoint-consistent policy version, prompt cursor and queue state. Reconcile consumption against that restored update boundary. Replay unfinished work with logical group/draw IDs and the correct version, reject late results from the old attempt, and count each accepted group once on the recovered trajectory. Retain abandoned attempt records for audit. [verl checkpoints](https://verl.readthedocs.io/en/latest/advance/checkpoint.html) |
| Independent offline decoding or scoring | Reuse committed output shards and retry missing work. If one replica spans multiple GPUs through tensor parallelism, rebuild that entire replica before retrying its shard. Other independently scheduled replicas can proceed. |
| CPU controller or scheduler head | A replacement controller acquires exclusive ownership of the durable ledger and reconciles scheduler job IDs and stage commits before submitting anything. Reattach to live work if the scheduler survived. If the cluster was lost, fence the old attempt from publishing outputs before launching the affected stages on a replacement cluster. |

Run both warning and no-warning commissioning drills. For the warning path, inject duplicate and late copies of a test event, verify the allocation mapping and check that the group attempts at most one save for that boundary. For the abrupt-loss path, suppress the warning path in an isolated test allocation. Start from a known committed step and terminate one compute instance mid-collective through the test harness. Repeat while a newer native checkpoint is only partially uploaded, and kill an RL rollout node mid-group. Verify that the warning counter stayed zero, Slurm requeued exactly one job, the new attempt regained its original topology, and recovery selected the known committed step. At a scheduled HF export step, exercise a CPU publisher crash after native commit but before HF publication. Redeliver the notification and confirm one complete HF directory for the correct step. Compare the recovered SFT step, next sample IDs, optimizer/schedule state and fixed-probe logits with an uninterrupted control. For RL verify the restored version, group consumption and rollout-token accounting across attempts. Record detection time, replacement capacity wait, load time and the number of optimizer steps or rollout tokens replayed.

## 8. Evaluation, monitoring and Optuna

**Offline generative evaluation.** A checkpoint sweep scheduled after training acquires its own inference allocation when the requested exports are ready. Standalone inference can start from a configured model as soon as its inputs are available. For the first 4B comparison, generate one greedy completion per problem from each trial’s final checkpoint on the Nemotron development panel. Use the same greedy protocol for all three full-budget arms on the locked benchmark. In the later temperature study, enable sampled decoding to produce 25 completions per prompt and checkpoint (one greedy and eight at each of three temperatures). Account for these draws in that study’s inference allocation. One node can host independent replicas or a tensor-parallel model according to memory. Assign independent `(checkpoint, decoding profile, task, sample shard)` units first. Stable sample IDs and seeds allow retries to regenerate only missing units. Choose one model execution path per task. For project-generated outputs, the CPU stage calls the dataset’s `evaluate` method on committed prediction shards. For a native harness run, the dataset supplies the pinned task, the inference allocation runs it once and persists its keyed results, and the reporting stage consumes those results. Both paths record the protocol and checkpoint used. Pin versions, task definitions, chat templates, tokenizer, decoding temperature/top-p, generation cap, stop rules and scoring configuration. Record parse failures and truncated generations separately. Report greedy accuracy and sampled pass@k as separate metrics. [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) · [Math-Verify](https://github.com/huggingface/Math-Verify) · [vLLM parallelism](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)

For a short tuning job based on `sft_evaluate`, set `_decode_sft.inputs.models` to `stage://fit/final_model`. A later checkpoint sweep can use `stage://fit/checkpoint_index`. When `decoding.sampled.enabled` is true, each sampled temperature produces an independent profile. All profiles use the suite’s prompt panel, generation cap and verifier. Give each draw a stable ID and seed within its profile. Use the profile fingerprint in storage keys and retry manifests. Reuse scored draws for every requested k.

```yaml
# configs/stages/infer.yaml (decoding excerpt)
decoding:
  greedy: {enabled: true, draws_per_prompt: 1}
  sampled:
    enabled: false              # enable for the follow-up temperature and pass@k study
    temperatures: [0.7, 1.0, 1.3]
    top_p: 1.0
    draws_per_prompt: 8
    pass_at_k: [1, 2, 4, 8]
```

**Pass@k from dataset results.** Standalone inference, offline base/SFT/RL checkpoint evaluation, and RL training rollouts supply the same record fields: prompt ID, checkpoint or generating policy version, full decoding profile, group and draw IDs, and the binary verification outcome from the dataset protocol. Compute pass@k once from these outcomes in the reporting stage or rollout metrics code. For a prompt with `n` distinct samples and `c` correct, report `1 − C(n−c,k)/C(n,k)` for `1 ≤ k ≤ n`, treating `C(n−c,k)` as zero when `n−c < k`. Average over prompts for held-out metrics. For on-training diagnostics, compute per original prompt group before reward filtering and report the group denominator. Keep policy versions and temperatures separate. Flag trajectories spanning versions and exclude them from fixed-policy estimates. Deduplicate retries by logical draw ID, even if two independent draws contain identical text. Count unparseable completed answers as incorrect under the frozen verifier. Mark missing draws and incomplete groups, recover missing held-out draws where possible, and report completion coverage by profile. Published fixed-size estimates use complete groups. Training diagnostics, held-out sampled pass@1 and greedy accuracy have separate metric names.

**Early visibility.** During training log existing-forward metrics: branch/objective CE and next-token teacher-forced accuracy over all eligible targets, companion assistant-only CE and accuracy on the same forward pass, globally active CE/noise/tie counts, full-distribution entropy at temperature 1 for a fixed sampling of positions, noise energy by document length, tie and common-shift magnitude, cosine floor-hit fraction and centered norm statistics for the cosine arm, gradient norms, optimizer/step time, tokens processed, GPU idle/data wait, storage backlog and checkpoint age. Label noisy-training metrics by branch and mask. Post-SFT entropy claims use identical clean held-out prefixes for every model. On standalone EC2, all eight GPUs train through the final SFT update. After the fit ends, the controller starts the configured generative evaluation on committed portable exports. Each tuning trial gets its final development score before recipe selection. Retain intermediate exports requested by the checkpoint sweep until their scores are committed. Never select a checkpoint or trial using the locked test set. Nonfinite loss or gradients trigger diagnostic capture, a failed attempt or a controlled stop, with recovery only from a verified good checkpoint. A simple threshold in teacher-forced accuracy cannot establish deteriorating generation.

**W&B.** Use `project: meftune2`. Rank-zero or the logical stage driver publishes aggregated metrics and immutable S3 artifact references, with one W&B writer per stage attempt. Use `group=run_id`, stable logical stage IDs, and unique attempt IDs linked by parent attempt, committed checkpoint step and stage/job IDs. Resume a W&B stream by explicit ID for a transient logger reconnect; a new compute attempt can append to a new linked child run to avoid clashing with steps already reported beyond the last durable checkpoint. Retain monotonically increasing W&B history within each attempt and log optimizer step separately. A comparison report resolves lineage and selects the committed attempt’s history for each step. Obtain secrets from the job environment or instance role-backed secret store. Redact them from config dumps. If W&B is unreachable, preserve metrics locally/durably for later synchronization. W&B metadata and run links complement the authoritative artifact store. [W&B SDK init and resume contract](https://github.com/wandb/wandb/blob/main/wandb/sdk/wandb_init.py)

**Why Optuna for v1.** Slurm already schedules each distributed training and evaluation allocation. Optuna’s ask/tell API lets the CPU controller track a trial across those separate jobs and attach the final development score when it arrives. For this prespecified grid, enqueue the exact candidates and give each the same training budget. Store trial state in a persistent database and enforce the study’s concurrency and GPU budget at submission. Ray Tune would be attractive if a persistent Ray cluster owned trial placement or we wanted to change a trial’s hyperparameters during training. Its per-trial resource scheduling adds little to this Slurm-managed screen. Ray remains the execution backend inside the separately scheduled verl stage. [Optuna ask/tell](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/009_ask_and_tell.html) · [Ray Tune trial resources](https://docs.ray.io/en/latest/tune/tutorials/tune-resources.html)

**Study identity and reuse.** Fingerprint the model and tokenizer revisions, dataset mixture and split manifests, screening and planned confirmation protocols, objective implementation and masks, candidate grid, grader and selection rule. Record the trial/run IDs, development metrics, selection scope, calibration ratio and resulting numeric coefficient in each selected recipe. Reinvoking an unchanged study reconciles unfinished trials or returns the published selections. A new confirmation seed or a retry consumes the same coefficients, including `λ`, with calibration disabled. The move from the short screen to its declared full-budget confirmation is part of the same design. A changed mixture or model can start a new study, or the experiment can explicitly reuse the pinned recipe as a transfer test. For the 9B frozen-recipe comparison, record its 4B origin. A retuned 9B result receives its own study identity.

**Trial execution.** One controller owns `ask`/`tell` and a persistent study database. The primary sweep trains 40 short 4B MEFTune jobs (four ties, two noise schemes, five paired strength settings). The same training and development splits serve three short NEFTune trials and one standard SFT run. Select the best MEFTune and NEFTune settings independently by greedy development accuracy and pass the frozen selections into the three-arm full-budget comparison. Each trial yields validated Hydra overrides for noise scheme/strength and tying type/weight, with any approved tying/noise mask dimensions defined in the study. Fixed data, seed schedule, optimizer, model, training budget and RL policy settings stay outside that search. Baselines get appropriate search budgets (single-view NEFTune tunes its noise strength; the paired untied arm uses the candidate MEFTune noise characteristics). Queue trial training, batch independent development evaluations, then `tell` once per trial using a persisted result fingerprint. Name the optimization objective and record development entropy and compute next to it. If testing an entropy-preserving regime, choose a prespecified development accuracy margin and disclose the selection rule. Record failed or preempted trials and applied retry policies; a retry keeps trial parameters and its parent run link. [Optuna ask-and-tell](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/009_ask_and_tell.html)

### Wall time, latency and throughput

Write timestamped events and interval counters to each attempt’s `metrics/` directory and publish stage aggregates to W&B project `meftune2`. Tag with run, stage, attempt, Slurm job/restart, optimizer step or policy version, and checkpoint or batch ID where relevant. Use synchronized UTC timestamps for the cross-host timeline and monotonic clocks for durations on each process. For accelerator timings, sample with CUDA events and collect completed measurements outside the hot path. Record the timing window, units, counts and parallelism so two-view and distributed runs can be compared.

| Scope | Metrics and definitions |
|---|---|
| Run and stage | Submission-to-final-artifact wall time, scheduler queue wait, allocation-to-workers-ready, image pull, input staging, workers-ready-to-first-step or first decode, active compute, and completion-to-publication. Attribute allocated GPU-hours to attempts, including idle and replay. End-to-end elapsed time spans retries and overlapping stages only once. |
| Data and SFT | Preparation examples/s and tokens/s, batch wait, I/O time, forward, backward, communication and optimizer step latency. Track unique supervised targets/s (count a target once across views), physical view tokens/s and padding fraction. Sum counts over distinct data-parallel batches and divide by the elapsed wall time of the shared window. Count actual executed work separately from unique progress after retries. |
| RL and inference | Rollout queue wait, policy-weight sync, prefill, time to first token when exposed, decode time per output token, end-to-end completion latency and verifier time. Record prompt/output lengths, verified groups/s, generated tokens/s and completions/s for each allocation and decoding profile. Mark unsupported engine timings as unavailable. |
| Checkpoint and recovery | GPU save stall, notification-to-publisher start, native upload bytes/s, save-to-native-commit, native-commit-to-HF-ready, export backlog, and age of latest durable native step. Record warning arrival-to-save, failure detection, requeue wait, restore duration, failure-to-first-resumed-update and replayed steps/tokens. A no-warning attempt records a missing warning timestamp. |

Aggregate sampled step and request latencies as p50/p95 with observation counts and record the slowest rank for collective steps. Merge observations or histograms before computing percentiles. Keep overlapping communication and computation timings labeled separately. In the commissioning fixture, reconcile unique tokens, generated tokens, replay, stage wall time and allocated GPU-hours against the sample manifests, scheduler records and attempt events.

## 9. Cluster mechanics and performance

Use one standalone eight-GPU EC2 instance for the active campaign. Prefer `p6-b300.48xlarge`, with `p5en.48xlarge` as fallback. A single host supervisor starts one local GPU launcher for the allocated stage. Bind the registered global batch and the hardware-specific kernel release before training. The multi-node PCS examples below describe a deferred deployment option. [Single-host implementation scope](AWS_EXECUTION_PLAN.md#required-changes-for-the-first-single-host-campaign)

Place GPU hosts in the same Availability Zone with EFA/NCCL and a supported placement group arrangement. Pin the same runtime digest across ranks of a stage and record the compatible host driver and kernel versions. Test NCCL across hosts before a campaign. Use the FSx staging and S3 publication layout in §6 for the three-node campaign and benchmark it in commissioning. Node-local NVMe is a rebuildable cache. Give each instance role scoped reads/writes for its run. Keep HPO or alerting from silently allocating extra nodes beyond the configured cap. Warm capacity can be retained during a campaign when availability or startup time justifies it; record allocated GPU-hours including idle time. [AWS EFA and NCCL](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-start-nccl.html) · [FSx for Lustre](https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html)

Parallelize acquisition, curation, token counting, tokenization, grading and checkpoint conversion on CPU workers. Cache fingerprints across comparable arms. On GPU hosts, set DataLoader worker counts **per rank** against each host’s CPU budget, pin host memory, prefetch batches, and enable persistent workers when supported. Prevent nested tokenizer/BLAS thread pools from oversubscribing the node. With dynamic padding bucket examples by length and balance tokens per rank. With packing use the verified document-boundary path. In the normal stage logs, record useful response tokens/s, physical tokens/s, unique source tokens, padded fraction, forward/backward time, generation tokens/s, candidate group time, device memory, and data/weight-sync/verification waits. Avoid forcing a GPU synchronization each step solely for instrumentation. Separate compute-matched runs from same-examples runs in reports. [HF Trainer options](https://huggingface.co/docs/transformers/en/main_classes/trainer)

### Which AWS storage the nodes see

EC2 root volumes hold the OS and runtime. On standalone EC2, the controller, CPU publisher and ranks use a separately retained data EBS volume. On PCS the login node, publisher and workers mount the same external FSx filesystem. S3 holds the committed portable artifacts for either backend. Size conversion scratch independently and maintain separate policies for workspace eviction and S3 retention. [Storage contracts](AWS_EXECUTION_PLAN.md#5-data-movement-publication-and-failure-recovery)

An external FSx filesystem can outlive multiple clusters. For cluster-managed storage, set its deletion policy deliberately and verify required S3 commits before teardown. Provisioned SSD/HDD FSx is billed for provisioned capacity while it exists. Removing staging files frees space for the next run. Budget the filesystem’s lifetime as well as its size. [FSx for Lustre pricing](https://aws.amazon.com/fsx/lustre/pricing/)

### Reusable images and model caches

During a PCS sweep, keep the CPU login node available and let the GPU group scale to zero between allocations. On EC2 a prebuilt host can run successive stages or be stopped between jobs after state is durable. Record ownership, volume retention, idle time and the disposition of resources at teardown.

| Reusable asset | What we build or stage | When it changes |
|---|---|---|
| Regional AMIs | Publish a standalone GPU AMI with both stage runtimes and separately qualified PCS login, CPU and GPU images. Pin the driver, node agent where applicable, libraries, storage clients and runtime digests. | Rebuild an affected role for a host dependency, security update, GPU architecture or PCS scheduler version change. |
| Stage containers in Amazon ECR | A CPU image runs the controller, preparation and scoring. GPU images contain the tested PyTorch/CUDA user-space stack and stage dependencies: DeepSpeed, vendored TRL and prebuilt FlashAttention-3 for SFT, and compatible verl, Ray and inference libraries for RL and decoding. Build for the target GPU architecture. Keep the project code in a final layer so a loss change reuses the dependency layers. | Publish new stage image digests when code or dependency locks change. A change to an experiment YAML alone reuses the same images. |
| Models, tokenizers and prepared data | A CPU staging job resolves the input model once under the §6 model reference rules and records a verified S3 snapshot manifest. Key Hub snapshots by full revision, other inputs by content manifest, and tokenized data by the §4 preparation fingerprint. Before scheduling GPUs, hydrate the selected inputs on the campaign’s shared filesystem when one is configured. | A new model revision, checkpoint or data fingerprint creates a new artifact. Independent clusters can remount an externally managed cache or repopulate it from S3. |

Build and qualify releases once per target and region. Keep build permissions separate from permission to launch an existing approved AMI or submit to a provisioned cluster. A release manifest binds the regional AMI, host role, CPU/GPU application digests, supported hardware and smoke evidence. Exercising the target backend on a fresh host verifies the release. Pin the release for replacements and rollback. [Release and provisioning contracts](AWS_EXECUTION_PLAN.md#4-release-provisioning-and-permissions)

At stage start, resolve or pull the selected container once per host and local cache miss. For a repeated campaign, the GPU AMI can preload the dominant dependency layers on its root volume if measurements justify the larger snapshot. The stage entry point mounts the verified model path and launches all local ranks against it. Use one staging process per shared cache miss, or one per host when copying to local NVMe. Verify the staged files and publish readiness atomically so other ranks cannot read a partial snapshot. Each cold host still needs to boot and load weights into memory. Include package installation and extension compilation in the release build. Measure any unavoidable runtime kernel warm-up separately. [PCS login-node storage](https://docs.aws.amazon.com/pcs/latest/userguide/working-with_login-nodes_compute-node-group-for-login.html)

Commission the release on fresh hosts. Time capacity wait, boot-to-Slurm-ready, container pull, model staging and time to first optimizer step or decoded token separately. Replay with a warm shared cache and again on a replacement worker with empty local storage. Check that the same release can run a real FA3 forward/backward, a multi-host NCCL/EFA collective and a verl rollout using the committed snapshot without contacting the Hub or installing packages. Record persistent cache cost alongside GPU startup time before deciding which layers or model files to keep warm between campaigns.

## 10. Delivery order and verification

For the first scientific result, deliver the SFT portions of curation, model loading, training, HPO, checkpoint export, inference and scoring, with the infrastructure checks applicable to the chosen allocation. Run the three-way 4B comparison in §4 of the [experiment roadmap](EXPERIMENT_PLAN.md). Defer RL-specific curation, verl commissioning, mechanism studies and scale-up until that comparison warrants expansion. Small tensor tests for loss and mask correctness belong to the initial implementation. The 64-example frozen-model study is a separate backlog experiment.

| Milestone | Deliver and demonstrate before promoting |
|---|---|
| 1. Contracts and local driver | Compose the five example jobs through the CLI. Assert that each resolved `stages` entry is a complete object, a derived job can replace the list, and an override to the second inference stage leaves the first at its configured value. Validate inline and imported stages identically, exercise dataset-owned evaluation and raw versus chat prompt rendering, resolve dry-run resources, type-check component configs, acquire a pinned model fixture, and exercise local/S3-location model resolution via a test store. Start, stop and resume the controller without resubmitting active work. |
| 2. Curation and provenance | Frozen dataset fixtures cover COT/TIR, distinct reasoning/final segments, masked RL restoration, duplicate groups across stages, scalar/list ratios, weights, token cap overrides and exhaustion. For the first 4B SFT config, accept an intact 16,384-token row and reject a 16,385-token row. For RL, accept a 16,384-token prompt including the generation prefix, reject one of 16,385 tokens, and verify a full 16,384-token response to the accepted prompt fits through rollout and learner scoring. Reject a 32,767-token backend context for this recipe. Inspect Parquet schema, counts, stable IDs and data leakage audit. |
| 3. Scientific primitives | Finite-difference or dense reference tests verify noise covariance/scaling and quadratic small-noise behavior, relative scaling, identical/no-noise views, raw/centered identity, shift-invariant centered/JSD, JSD symmetry/zero and numerical stability. Check cosine symmetry, zero for identical logits, invariance to separate offsets and positive rescaling above the floor, cost 2 for opposite centered vectors, and finite gradients at uniform and near-uniform logits. Compare values and both-branch gradients with a dense FP64 reference, including masked rows and unequal vocabulary shards. Verify the centered L2 magnitude/direction decomposition and the cosine small-noise prediction on nondegenerate rows. On `[BOS, question, answer, EOS, PAD]` verify that only question and answer receive noise, CE scores question, answer and EOS, and tying uses all four real positions. Repeat with PAD sharing the EOS ID, then clear the BOS/EOS exclusions and verify that only real positions become noise-eligible. Override each selector alone, check `supervised_predictions` and verify identical default CE targets across `plain_sft`, `neftune_sft`, `two_view_untied` and the MEFTune arms. Repeat on packed documents and under uneven rank and accumulation masks. |
| 4. Build and reuse the image release | Invoke `image build` on a regional spec, verify the §9 smoke tests, then provision a second cluster from the same published release. Confirm that both clusters use the pinned AMIs and container digests and that the second launch issued zero build requests. |
| 5. Trainer backend | Pin library revisions and test the release’s dependency locks. Instrument one training microbatch with activation-checkpoint recomputation disabled. Verify one logical view and zero tie calls for both `plain_sft` and `neftune_sft`, with zero and one noise applications respectively. Verify two views and zero tie calls for `two_view_untied`. Compare the vendored trainer’s single-view zero-noise metrics, gradients and checkpoint to upstream. With dropout, noise and tying disabled, verify both one- and two-view paths against pinned TRL for each assistant flag value. Compare exact labels, shifted target counts, CE and gradients on multi-turn chats and conversational prompt–completion data with completion-only on and off. Include supplied ignore labels, EOS/PAD sharing an ID, and end-of-turn tokens inside and outside the template’s generation span. Flip the assistant flag alone and verify noise and default tie positions are identical for identical tokenizations. Prove parity for unpadded and padded runs, then qualify packing in the actual Qwen hybrid stack. Verify tokenizer padding/EOS/response masks, gradient recomputation, both-branch gradients, actual FA3 routing and DeltaNet kernel behavior. |
| 6. One real stage handoff | Save native and full HF Qwen checkpoints at two distinct steps. Reload both HF directories offline and check their step-specific logits and matching template/token IDs. Load a new SFT run from portable weights, resume the interrupted SFT trajectory from native state, and generate with the identical checkpoint in the separate inference process. Match prompt IDs, template and clean logits within calibrated precision tolerances. |
| First 4B SFT result | Run the target-data study, then invoke it again and verify that it returns the published recipes with zero new trials. Train standard SFT, NEFTune and MEFTune on the same full eligible training manifest with matched exposure and paired seeds. Verify its digest against the intended full split before launch. Check that every seed for a tuned arm recorded the same recipe digest and numeric coefficients and skipped calibration. Report both final accuracy differences, their uncertainty and measured GPU-hours. Use the decision rule in the experiment roadmap before scheduling follow-ups. |
| 7. Follow-up RL and evaluation | Run a small tool-free single-turn GRPO fixture with mixed verifier outcomes; verify policy versions, IDs and external scores. Score a fixture with four draws and one success: pass@1 = 0.25, pass@2 = 0.5, pass@4 = 1. Test mixed temperatures and policy versions, incomplete groups, retried draw IDs, and equal-text independent draws. Verify a branch has distinct lineage and a resume preserves logical identity. Recover native RL state and export the final policy. Route a mixed-source shard to two dataset classes and verify that every draw maps back to its original ID. Compare per-draw grades for identical Nemotron responses from the verl worker and offline stage. Check GSM8K filter outputs and final metrics against a native harness run on the same responses. Verify that consuming native scores performs zero additional model calls. Inspect missing, duplicate and failed-extraction counts. |
| 8. Multi-node commissioning | Test two-host NCCL/DeepSpeed first, then 3-node SFT and the 1+2 learner/rollout allocation. Confirm one driver, rank counts, distributed denominators, local CPU utilization, W&B lineage and correct no-switch GPU placement. Run the SFT and RL interruption drills in §7 on the pinned image release, restart the controller without duplicating a job, and reproduce the separate-job checkpoint sweep on fresh hosts. |
| 9. Follow-up research runs | After the first three-arm 4B comparison supports expansion, register the follow-up manifests and budgets, then run the planned controls, RLVR comparisons and replication studies. The experiment roadmap defines the scientific comparison and expansion criteria. |

The release criterion is an independent engineer starting from an empty local cache and running the same job configuration against the same committed input manifests. A successful local fixture establishes contracts. The hybrid-model, multi-node, Spot-recovery and verl rollout gates require actual target-stack evidence before their corresponding configurations are advertised as supported.
