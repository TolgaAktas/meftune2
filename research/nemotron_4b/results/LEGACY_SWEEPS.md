# What the original MEFTune sweeps tell us about noise and tying strength

The old project found a tradeoff worth testing on Nemotron. At fixed noise strength, stronger hidden-state L2 tying raised training entropy across three Alpaca runs. Accuracy peaked at the weakest of the three settings. The setting transferred to Nemotron still trailed plain SFT. Our experiment uses a different base model, ties vocabulary logits and calibrates weights from gradients, so the old results suggest comparisons to run rather than numerical weights to adopt. The tables below transcribe the original project's reports at commit `b2a3b3c`. [Old sweep and selection results](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/ONBOARDING.md#L275-L345)

## How much noise reaches a Nemotron token?

The old long-form recipe changed the noise rule as well as its multiplier. Our length-scaled noise draws each embedding coordinate uniformly from ±α/√(Ld), where L is the rendered document length and d is the embedding width. The root-mean-square (RMS) length of the noise vector added to one eligible token in one view is **α/√(3L)**. A four-times-longer example gets half the perturbation per token. The old fixed-reference recipe used **α = 10 and L_ref = 512**, giving **0.2552** at every document length. The values below use the first 25,000 examples in the frozen Nemotron tuning order, totaling 121,891,938 tokens. [Current noise implementation](../../../src/meftune/objectives/noise.py) · [Frozen tuning membership](../memberships/tune.parquet) · [Old noise calculation](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/noise-geometry-experiments.md#L26-L38)

| Document length | One-view RMS at α = 5 | One-view RMS at α = 10 | Length-scaled α needed to reach 0.2552 |
|---|---:|---:|---:|
| 1,238 (10th percentile of examples) | 0.0820 | 0.1641 | 15.5 |
| 3,497 (median example) | 0.0488 | 0.0976 | 26.1 |
| 7,448 (median length seen by a token) | 0.0334 | 0.0669 | 38.1 |
| 13,499 (95th percentile of examples) | 0.0248 | 0.0497 | 51.3 |
| 16,384 (configured cap) | 0.0226 | 0.0451 | 56.6 |

Two checks connect those units to our actual runs.

- **Realized perturbation during training.** Across the full 50k membership the formula predicts a pooled token RMS of 0.04133 at α = 5 before masking and rounding. Both completed 4B runs, NEFTune α = 5 and MEFTune JSD α = 5, logged **0.04134**. For each final training attempt, sum the squared perturbations after BF16 addition and divide by the sum of noised coordinates over all 23 logging windows through step 224. Multiply that ratio by the embedding width (2,560) before taking the square root. [Training metrics](../../../src/meftune/training/sft/metrics.py) · [Registered run IDs](../sft_queue.yaml)
- **Size relative to a clean embedding.** We sampled 4,096 token positions uniformly without replacement from the 25k prefix (NumPy default RNG, seed 17), excluded the three end-of-text and chat boundary IDs 248044–248046, and retained 4,093 positions. For each, we divided the predicted per-token RMS by the L2 norm of its actual base embedding in Qwen3.5-4B-Base revision `1001bb4d826a52d1f399e183466143f4da7b741b`. Under length scaling the median ratio was **4.9% at α = 5**, **9.7% at α = 10**, and **29.2% at α = 30**. The legacy fixed-reference rule would give **36.9%** on these same positions. The middle 80% spanned **3.3–8.7%** at α = 5, **19.5–52.3%** at α = 30, and **30.2–44.4%** under the legacy rule. These ratios describe input perturbations at initialization. [Pinned base model](https://huggingface.co/Qwen/Qwen3.5-4B-Base/tree/1001bb4d826a52d1f399e183466143f4da7b741b)

**Proposed range check.** On the same 25k Nemotron examples, use length-scaled α ∈ {5, 15, 30} and one fixed-reference anchor (α = 10 at reference 512, or equivalently α = 14.14 at our reference 1,024). Length-scaled α ≈ 31 matches the old pooled RMS on this corpus, while still perturbing shorter documents more and longer documents less. Use the same tying loss and λ for an α comparison, then vary λ at a fixed α to measure the effect of tying. Include a two-noisy-view, λ = 0 control at the shortlisted α. Keep α = 5 as the low anchor and compare final benchmark accuracy, answer coverage and entropy. The old NEFTune-only 20k experiment reported MATH-500 scores of 77.8% with length scaling and 76.6% with fixed-reference scaling. Stronger delivered noise deserves a test in the paired method, but its benefit remains an empirical question. [Current sweep settings](../../../configs/sweeps/nemotron_4b.yaml) · [Configured reference length](../../../configs/sweeps/nemotron_calibration.yaml) · [Old scaling comparison](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/ONBOARDING.md#L376-L388)

## Where changing only the weight made a difference

The old team trained Qwen3-4B-Base on Alpaca for three epochs. These are seed-0 runs evaluated on the same 300 questions drawn from the **GSM8K training split**. The two-view control used the same noise and two-branch cross-entropy as the tied model. The column labeled entropy is the old project's logged training metric. [Run configuration](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/configs/p1a-matrix.yaml) · [Measurements](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/ONBOARDING.md#L289-L345)

| Training method | Noise α | Tying weight | Dev correct out of 300 | Dev accuracy | Training entropy |
|---|---:|---:|---:|---:|---:|
| Plain SFT | 0 | 0 | 232 | 77.33% | 0.78 |
| NEFTune | 5 | 0 | 220 | 73.33% | 0.83 |
| Two noisy views, CE only | 5 | 0 | 232 | 77.33% | 0.83 |
| Hidden-state L2 | 5 | 43 | 242 | 80.67% | 0.86 |
| Hidden-state L2 | 5 | 145 | 241 | 80.33% | 0.93 |
| Hidden-state L2 | 5 | 432 | 232 | 77.33% | 1.04 |
| Hidden-state L2 | 10 | 36 | 235 | 78.33% | 0.91 |
| Hidden-state L2 | 2.5 | 580 | 219 | 73.00% | 1.43 |

Counts are reconstructed from the reported percentages and denominator. At α = 5, weights 43 and 145 finished **one correct answer apart**. Increasing the weight again to 432 brought accuracy back to the two-view control, even as entropy continued to rise. The final two settings and the α = 5, weight-145 setting had nearly equal products of weight × α², yet accuracy ranged from 73.00% to 80.33%. The product alone cannot select a recipe. The tied runs used a single seed. Across three seeds, NEFTune ranged from 73.33% to 81.67%, and the untied two-view control ranged from 66.33% to 78.33%. [Seed results](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/ONBOARDING.md#L357-L371)

## What actually ran on Nemotron

The 16K-v2 comparison used the same reported one-pass Nemotron recipe and final step 162. The tied arms used noise with α = 10 and a fixed reference length of 512. They applied tying on completion positions. These scores are the old project's full GSM8K and MATH-500 benchmark results. [Training and evaluation protocol](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/results/16kv2-benchmarks.md#L3-L31) · [L2 config](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/configs/method/meftune_16k.yaml) · [JSD config](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/configs/method/meftune_jsd_16k.yaml)

| Final 16K-v2 checkpoint | Tying weight | GSM8K | MATH-500 | Training entropy |
|---|---:|---:|---:|---:|
| Plain SFT | 0 | 86.96% | 76.40% | 0.566 |
| Hidden-state L2 | 90 | 76.12% | 69.60% | 0.620 |
| Output JSD | 2,240 | 77.10% | 67.00% | 0.483 |

The old JSD run had **lower** entropy than plain SFT despite a large numerical weight. The old L2 run had higher entropy and lower benchmark accuracy. The relative contribution of each tie also changed over training. The report gives weighted tie loss divided by CE falling from about 0.35 to 0.004 for hidden-state L2 and from 0.23 to 0.045 for JSD. [Entropy and loss trajectories](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/results/16kv2-benchmarks.md#L137-L158)

In the later transfer experiment, a Nemotron probe produced weights **59** and **196** for nominal 3% and 10% loss-value ratios. The **196** retrain reached **79.00% GSM8K and 71.00% MATH-500**. The **59** retrain was cancelled. The 20k-example NEFTune result sometimes cited alongside these runs used **three passes**. It cannot isolate the effect of the method against the one-pass SFT run. [Recalibration](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/ONBOARDING.md#L421-L437) · [Result and cancellation](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/ONBOARDING.md#L507-L520)

Two other values in the old files have different evidentiary status. The Alpaca JSD weight of approximately **1,640** came from a calibration probe. The early Nemotron JSD weight of **1,770** was used in an aborted run whose BF16 divergence became negative. The reported final JSD run used FP32 divergence and weight **2,240**. An earlier long-form hidden-state L2 run did train with α = 5 and weight **30**. At matched step 348, only 1.8% of its MATH-500 generations terminated within the 16K budget, compared with 39.4% under plain SFT. That makes answer coverage and stopping behavior material to interpreting accuracy. [Probe estimates](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/ONBOARDING.md#L275-L287) · [JSD precision correction](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/configs/method/meftune_jsd_16k.yaml#L26-L40) · [Earlier L2 evaluation](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/results/A1-benchmarks.md#L74-L96)

## What to carry into the current sweep

- **Calibrate in the units of the current loss.** The old project's “10%” meant choosing a weight so that the scalar quantity λ × tie loss was about 10% of CE during a probe. Our “10%” uses the ratio of gradient norms on the output weight at the starting checkpoint. The old L2 averaged squared differences over hidden features. Our raw L2 averages them over vocabulary logits. Both changes affect the numerical λ. [Old calibration code](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/src/meftune/probes.py#L119-L135) · [Old L2](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/src/meftune/losses.py#L209-L235) · [Current L2](../../../src/meftune/objectives/tying.py) · [Current calibration](README.md)
- **Isolate λ on Nemotron.** A concrete comparison for Qwen3.5-4B-Base is raw-logit L2 at α = 5 with λ = 0.1193 and 0.5964, plus a paired-view λ = 0 control. The two nonzero values correspond to our 10% and 50% starting gradient targets. Train every arm from the same base on the same ordered examples, with the same budget, schedule and seed. If the screen uses 20k examples, repeat the 0.1193 reference at 20k as well. Report answered-only accuracy, coverage and entropy together. [Measured candidate weights](all_gradient_ratios.csv) · [Current registered runs](../sft_queue.yaml)
- **Verify the shortlist at the intended training budget.** In the old quarter-length screen, the α = 10, weight-36 arm went from last at 56.33% to third at 78.33% after full training. That establishes a ranking reversal on the old task. It gives us a reason to check whether the 20k finalists keep their order at 50k on Nemotron. [Early-screen results](https://github.com/TolgaAktas/meftune/blob/b2a3b3c94fd1026c8489be7daf52294574532465/docs/ONBOARDING.md#L347-L355)
