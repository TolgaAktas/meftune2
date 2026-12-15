# MEFTune results through December 15, 2026

Four matched runs completed one pass over the same 50,000 Nemotron examples using Qwen3.5-4B-Base, global batch 224 and a 16,384-token training context. The table reports the final checkpoint, step 224. The NEFTune α=2.5 run was interrupted around step 112. The α=10 run had not started.

| Training arm | Nemotron correct / answered | Nemotron correct / 512 | GSM8K flexible numeric | MATH-500 | Final training entropy (nats/token) |
|---|---:|---:|---:|---:|---:|
| Plain SFT | 161/251 | 161/512 | 1,180/1,319 | 448/500 | 0.486294 |
| NEFTune α=5 | 153/247 | 153/512 | — | — | 0.486321 |
| MEFTune JSD α=5, λ=40.67824 | 159/255 | 159/512 | 1,183/1,319 | 434/500 | 0.484680 |
| MEFTune raw logit L2 α=5, λ=0.11928 | 150/243 | 150/512 | 1,181/1,319 | 430/500 | 0.486338 |

The Nemotron column uses final answers from greedy decoding at 16,384 new tokens, judged by Claude Fable 5.2 at xhigh. GSM8K uses the same saved generations for the strict and flexible numeric extraction metrics. A dash indicates a missing public benchmark result in this snapshot. Training entropy is the logged final-window measurement. Clean-prefix entropy retention and downstream RLVR require separate measurements. [Matched results CSV, including strict GSM8K](matched-results.csv) · [Experiment workbook](../../../../outputs/01a275b3-433d-7b92-9a48-0f563f359961/Experiment%20results.xlsx)

## Scoring checks

Minerva's Math-Verify metric accepted 450 of the plain checkpoint's 500 MATH-500 predictions. It agreed with the published scorer on 498 individual problems. On the 251 plain-SFT Nemotron final responses, all returned a candidate parse and 55 reference strings returned an empty parse. The reference-only repair recovered symbolic objects for 11 labels and added two matches for plain SFT. Across the four checkpoints, the five added matches came from two distinct questions, all agreeing with their saved Claude verdicts. These replays use the existing generations. [Minerva replay](minerva-replay.json) · [Per-label audit](nemotron-reference-audit.json) · [Audit code](../../audit_reference_parsing.py)

## Downloadable records

Each gzip-compressed tar archive can be extracted independently. The inventory gives the SHA-256 digest and uncompressed length of every member. [Archive inventory](inventory.json) · [Archive checksums](SHA256SUMS)

| Archive | Contents |
|---|---|
| [Campaign results](cloud.tar.gz) | S3-backed training metrics and histories, raw prediction shards, per-sample scores, public benchmark rescoring, stage manifests, and checkpoint file inventories. Paths start at the campaign's runs directory. Weight and optimizer payloads are stored in S3. |
| [Predictions and readers](predictions.tar.gz) | Nemotron completions with problem IDs, the plain-SFT 16k/32k paired export, HTML readers, and the public evaluation panel. |
| [Claude judgments](judgments.tar.gz) | Six completed judge panels with row-level answers and judgments, configuration, and aggregate metrics for the available scorers and generation budgets. |
| [Measurements and audits](measurements.tar.gz) | Calibration cells, training and hardware timing, GPU telemetry, inference and scorer checks, Minerva replay rows, and historical queue snapshots. A queue snapshot reflects its recording time. |
| [W&B export](tracking.tar.gz) | Numeric summaries and history rows returned by W&B for 34 project runs, including pilots, interrupted runs and test runs. Three runs returned an empty history. |

To verify all archives, run `shasum -a 256 -c SHA256SUMS` in this directory. To replay the reference audit from a clone, extract `judgments.tar.gz` at the repository root. Pass its `run_artifacts/claude-judge/16k-5fa01e0b455c5189acd1/scores.jsonl` file as the baseline. The audit specifies the Math-Verify and ANTLR versions used in the replay.

The estimated GPU compute cost for the two eight-B300 Spot sessions was $1,034 for 19.06 instance-hours. This estimate uses EC2 lifecycle times and historical Spot prices. Storage, CPU builders and judge API charges are separate. [Cost breakdown](gpu-compute.csv)

## Data attribution

The Nemotron questions and reference answers come from NVIDIA's dataset. The source index maps each of the 512 panel IDs to its original record, attribution, URL and license where available. This project selected the panel, generated completions and added scores. Retain each source record's CC BY 4.0 or CC BY-SA 4.0 terms when reusing those materials. [Per-question source index](nemotron-sources.jsonl) · [Nemotron-SFT-Math-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

The public benchmark panel uses OpenAI's GSM8K and the HuggingFaceH4 MATH-500 subset of Hendrycks et al.'s MATH benchmark. Dataset notices are included with the snapshot. [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [GSM8K notice](attribution/GSM8K-LICENSE.txt) · [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) · [MATH notice](attribution/MATH-LICENSE.txt)
