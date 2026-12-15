# Measured λ ranges for Nemotron SFT

The [December 15 results snapshot](2026-12-15/README.md) includes the matched runs, checkpoint evaluations, raw predictions, judge verdicts and reference-parsing audit.

The [analysis of the original MEFTune sweeps](LEGACY_SWEEPS.md) records the weights that ran on Alpaca and Nemotron, their accuracy and entropy, and how the old loss-value calibration compares with our gradient calibration.

The [proposed 25k-example sweep](../SWEEP_25K.md) uses these measurements to select three noise levels, test tying at a fixed noise level, and price the matched controls on one eight-B300 host.

The [experiment results workbook](../../../outputs/01a275b3-433d-7b92-9a48-0f563f359961/Experiment%20results.xlsx) records completed training runs, development and public benchmark scores, and the calibration measurements. The Evaluations tab joins scores by training run and optimizer step. Generation budget, benchmark, scorer and population label the columns. Correct counts and denominators follow the score columns. A regrade of saved predictions appears beside the other scores for its checkpoint. The publisher keeps the individual measurements and protocol notes in the hidden Evaluation records tab.

On 14 December 2026, eight B300 GPUs calibrated 72 configurations on the original pinned Qwen3.5 base checkpoints. Each GPU independently handled three cells per model. Each cell used eight ordered training examples, with no optimizer updates. The same examples rendered to 7,874, 1,390, 5,132, 3,975, 7,027, 2,393, 2,723 and 11,562 tokens on each model. Their token IDs matched across the three tokenizers. We used two independently noised views with seed 17, BF16, the production attention kernels, 128-row output-head chunks and non-reentrant decoder-layer recomputation in evaluation mode.

For each example we measured the gradient norms of the mean supervised loss and the mean unweighted tying loss with respect to the output weight. Each cell’s conversion factor is the median of the eight CE-to-tie norm ratios. Multiplying the factor by the target starting ratio gives λ. The measured ratios vary by example, sometimes substantially. These tables describe the starting checkpoints. Predicting accuracy or choosing the winner requires training and development evaluation.

| Model | Output and input embeddings | λ at 10% for centered logit L2 | λ at 10% for JSD |
|---|---|---:|---:|
| 0.8B | Shared | 2.03174 | 33.94588 |
| 4B | Shared | 0.15018 | 40.67824 |
| 9B | Separate | 829.25641 | 493.11958 |

This example fixes NEFTune noise and α = 5. The gradient on a shared parameter includes its use at the input embeddings. The 9B output-only weight lacks that path, so a matched ratio has a different interpretation across these architectures. For 4B centered L2, the earlier inline result was 0.15024649 and the standalone result was 0.15018220 (0.043% difference).

- [Measured conversions and λ ranges](lambda_ranges.csv) cover all 72 cells at target gradient ratios of 1%, 10%, 25%, 50% and 100%.
- [Achieved gradient ratios](all_gradient_ratios.csv) give the minimum, median and maximum across the eight calibration examples for each of the 360 settings. For 4B with NEFTune noise at α = 5, targeting 25% and 50% with centered logit L2 gives λ = 0.37546 and 0.75091. The observed medians are 25.43% and 50.86%. For JSD the weights are 101.69560 and 203.39120, with observed medians of 26.89% and 53.79%. At the 25% JSD target the individual examples span 9.72% to 558.84%, so a target describes a typical starting example.
- [Scheduled pairs and achieved gradient ratios](scheduled_gradient_ratios.csv) show the observed minimum, median and maximum across the eight examples. The schedule selects 1% and 100% at α = 2.5 and 10, and 10% at α = 5. Plain SFT and one-view NEFTune require no tying weight.
- The [4B](qwen35_4b_base_sweep.json), [9B](qwen35_9b_base_sweep.json) and [0.8B](qwen35_08b_base_sweep.json) grids contain the exact per-trial weights and source revisions. The three grids are available for separate Optuna studies. Only 4B is scheduled for the initial training campaign.
- The raw per-example measurements, sample IDs and CUDA allocation high-water marks are archived under `s3://refiner-rlvr-bucket/meftune2/b300-50k-20261214/separate-v1/calibration/`. Each model’s grid includes a digest over its 24 measurement files in cell order.

To reproduce the tables on a CPU, download the archived calibration directory and run the following from the repository root.

```sh
python -m research.nemotron_4b.calibration_tables \
  --config configs/sweeps/nemotron_calibration.yaml \
  --measurements /path/to/calibration \
  --output research/nemotron_4b/results
```
