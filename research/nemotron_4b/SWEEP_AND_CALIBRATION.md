# Choosing MEFTune’s noise strength and tying weight

Research note · 14 December 2026 · Qwen3.5-4B on Nemotron SFT Math

**MEFTune adds two hyperparameters to supervised fine-tuning (SFT), α and λ.** The original sweep chose α directly and calculated λ from a requested starting gradient ratio, *r*. With the same number of candidate pairs, choosing λ directly requires exactly the same number of SFT fits. Calibration gives the original design a common starting scale across losses at the cost of a pre-training measurement. In the first fit, a 192.5 GiB per-GPU memory reading coincided with that measurement. Typical usage later in the fit was about 42 GiB per GPU.

## What one trial actually trains

Take one text example and add independent random noise to two copies of its input embeddings. **α** controls the amplitude of that noise. The model predicts the next tokens from each copy. Cross-entropy (CE) rewards predicting the correct tokens. A second loss, the **tie**, measures how differently the model responded to the two copies. Training minimizes

$$
L = \underbrace{\tfrac12(\mathrm{CE}_1 + \mathrm{CE}_2)}_{C}
    + \lambda\,\underbrace{T(\text{view}_1,\text{view}_2)}_{\text{tie}}.
$$

**λ** multiplies the tie on every training step. Centered logit L2 measures squared differences between output scores after subtracting each view’s mean score. Jensen–Shannon divergence (JSD) measures disagreement between the predicted probability distributions. These definitions give different numerical scales and gradients. A λ that materially changes training for L2 could have a much smaller effect for JSD, or vice versa. [Objective implementation](../../src/meftune/objectives/objective.py) · [Tie definitions](../../src/meftune/objectives/tying.py)

## Why introduce a third symbol?

Suppose we want the tie to exert about one tenth as much initial influence as CE. Our calibration measures the magnitude of each loss’s gradient on the model’s output weight matrix, which maps the final hidden representation to vocabulary scores. Call those magnitudes $g_C$ and $g_T$. Multiplying the tie by λ makes its gradient magnitude $\lambda g_T$. On one batch,

$$
r = \frac{\lambda g_T}{g_C}
\qquad\Longleftrightarrow\qquad
\lambda = r\,\frac{g_C}{g_T}.
$$

A request for **r = 0.10** therefore means “aim for one tenth of the CE gradient magnitude at the output head at startup.” It says nothing about the fraction of the scalar loss due to tying, the direction of the two gradients, or the ratio later in training.

In trial 011 we chose NEFTune-style noise at **α = 5**, centered logit L2, and **r = 0.10**. On the first calibration example, the recorded gradient norms were 1.163 for CE and 1.019 for the tie. That example alone suggested λ = 0.114. The second example gave 2.376 and 0.254, suggesting λ = 0.936. The code took the median of the eight suggested weights and obtained **λ = 0.15024648896410836**. With that single coefficient, the eight measured ratios ranged from **1.6% to 24.2%**. This illustrates how approximate “10%” is even at startup. [Calibration implementation](../../src/meftune/training/sft/calibration.py)

Those eight measurements used training examples, made zero optimizer updates, and produced no accuracy score. The model then trained with that one λ for **50,000 examples and 2,084 optimizer steps**. Giving a direct-weight trial the same α, λ, loss and noise scheme specifies the same training objective. The completed fit can serve as an observation at that exact pair, with its calibration history recorded. [SFT stage](../../src/meftune/stages/sft.py) · [Trial 011 fit](https://forge.coreweave.com/wandb/tolgaaktas/meftune2/runs/study-6e3d64369321-011-fit-68b285b4deb442a2b0b9fd14c9dae006-r0)

## What changes the compute bill?

| Design | Before a fresh paired fit | What the SFT comparison answers |
|---|---|---|
| Choose α and a single fixed r | Measure gradients and calculate λ for that α and loss | Which settings perform best at this one intended starting ratio? |
| Sweep pairs of α and r | Calculate λ for each registered pair | Which of the tested starting ratios and noise strengths leads to the best score? |
| Sweep pairs of α and λ | Supply the two numbers directly | Which tested noise strength and numerical tie weight leads to the best score? |

The registered Optuna study queues **five** `(α, r)` pairs per loss and noise scheme. They are `(2.5, .01)`, `(2.5, 1)`, `(5, .1)`, `(10, .01)`, and `(10, 1)`. Across two noise schemes and four ties, this is **40 paired fits**. One standard SFT fit and three one-view NEFTune fits bring the total to **44**. Each paired fit runs its eight calibration batches inside that job. The development comparison uses verified answer accuracy, then validation negative log-likelihood and GPU-hours to break ties. [Registered sweep](../../configs/sweeps/nemotron_4b.yaml) · [Protocol](protocol.yaml) · [Optuna controller and recipe selection](../../src/meftune/studies/optimize.py)

**Recommendation for review.** Keep five explicit `(α, λ)` pairs per loss and noise scheme if the budget is 44 fits. L2 and JSD can use different λ values within that budget. The argument for calibration is that a common r might help avoid a whole grid of ineffectually small weights for one loss. We have no measured saving or accuracy gain from that choice. The argument for a direct grid is that its coefficient is explicit, its pre-fit measurement disappears, and development accuracy answers the research question. Running *both* grids would spend extra compute on potentially equivalent settings. The checked-in study at the time of this note uses the ratio design.

## Where the GPU memory went in trial 011

The fit used eight B300 GPUs with DeepSpeed ZeRO-2, one example per GPU per microbatch, three accumulation rounds, and a 16,384-token limit. The plot shows device memory in use on each GPU. Points are W&B observations about 15 seconds apart. The dashed line marks the time rank zero wrote the eight-batch calibration result. [Trial 011 W&B System metrics](https://forge.coreweave.com/wandb/tolgaaktas/meftune2/runs/study-6e3d64369321-011-fit-68b285b4deb442a2b0b9fd14c9dae006-r0)

![Device memory rose to 192.5 GiB on all eight GPUs 31 seconds into startup, then fell to 18–24 GiB by the next sample. The calibration result was written at 33 seconds.](trial_011_startup_memory.png)

| Time from start of fit tracking | Measured per-GPU memory |
|---|---|
| 15.6 seconds | 112.4 GiB on all eight GPUs |
| 30.6 seconds | 192.5 GiB on all eight, about 72% of the 268.6 GiB visible per device |
| 32.8 seconds | Calibration result written. No memory sample at this instant. |
| 45.6 seconds | 17.8–23.6 GiB across the eight GPUs |
| After minute two, through the audited first 1,850 steps | 42.4 GiB median and 44.4 GiB at the 95th percentile across GPU readings |

**Why a scalar can coincide with a large spike.** Storing λ takes negligible space. Measuring it takes tensor memory. Before the regular training loop, each rank runs the same calibration examples through both noisy views with gradients enabled. For each batch, the code asks for the CE gradient on the full output matrix, retains the computation graph, then asks for the tie gradient. It converts each gradient to FP32 to measure its norm. Saved forward-pass tensors and gradient buffers can therefore consume GPU memory even though the optimizer never takes a step. With a direct λ, MEFTune still computes both views and backpropagates their combined objective during training. It can skip the separate startup measurements. [Calibration routine](../../src/meftune/training/sft/calibration.py) · [Regular training loss](../../src/meftune/training/sft/trainer.py)

**What the recording establishes.** The peak sample was taken at 13:37:39 UTC, about two seconds before the calibration file was written. The telemetry gives total device memory at sampling instants. It cannot attribute a specific number of GiB to calibration, and it can miss short-lived training peaks. Subtracting 42.4 from 192.5 would therefore overstate what we know about reclaimable memory. The sixfold ratio of device capacity to median usage also cannot establish that a sixfold batch increase will fit.

To isolate the cost, compare two short runs on the same hardware, startup examples and subsequent long batches. Set one to the original r and the other to its already known λ. Record peak allocated and reserved CUDA memory per rank separately for startup and training, plus wall time and useful tokens per second. That comparison would measure the memory and time saved by skipping calibration without paying for a second 50,000-example fit.

## Why W&B also shows a “rescore” for this checkpoint

Trial 011’s fit completed before the original decoding stage failed. The evaluator had used the base model’s end-of-text token for stopping. In a synthetic test with the trained checkpoint, the model emitted the chat template’s end-of-assistant-turn marker at generated token 47, and the original evaluator continued for eight more tokens. The corrected evaluator stopped at token 47. Reading text from a later turn could change the extracted answer and hence the score. [Decoder correction](../../src/meftune/stages/infer.py)

The W&B run ending in `-011-rescore-turn-v1` loads trial 011’s final checkpoint, generates answers again on the same 512 development prompts with the corrected stopping rule, and passes those answers to the grader. It uses GPU time for decoding and contributes **zero additional SFT fits** to the sweep. Comparing candidates requires using that same stopping rule for all of them. [Evaluation run](https://forge.coreweave.com/wandb/tolgaaktas/meftune2/runs/pipeline-study-6e3d64369321-011-rescore-turn-v1)
