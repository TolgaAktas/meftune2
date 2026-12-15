# MEFTune

MEFTune is a proposed drop-in objective for supervised fine-tuning (SFT) of autoregressive language models. Give the model the same training example twice, add independently sampled noise to the input embeddings, compute ordinary next-token cross-entropy on each view, and charge an additional loss when their outputs disagree. Both views use the same model weights. The resulting checkpoint serves and generates in the usual way.

We want answers to two questions of equal importance.

1. **Does explicit agreement improve SFT?** At the same data exposure, does tying improve the clean model’s held-out task performance beyond ordinary SFT, noisy SFT, and two noisy views trained together without the tie? Does the improvement justify the additional training compute?
2. **Does agreement produce a better starting policy for reinforcement learning with verifiable rewards (RLVR)?** Can a model retain comparable SFT performance and greater useful uncertainty, then attain higher verified accuracy after the same RL budget?

The first feasibility test uses 4B tool-free math SFT. Math gives us long supervised responses and answers we can often check automatically. Tune MEFTune and NEFTune independently on short runs drawn from a common training subset. Once the recipes are fixed, train all three methods from the same base checkpoint on the full eligible SFT training split, then compare held-out accuracy. A promising held-out improvement over both baselines opens the RLVR, ablation and scale-up studies. The frozen-checkpoint Taylor probe sits last in the backlog. Positive math results would establish evidence in that setting. A general-purpose SFT claim requires replication across model families and additional tasks such as verifiable instruction following and structured extraction. This document describes hypotheses and proposed tests. The [experimentation plan](EXPERIMENT_PLAN.md) defines the comparisons and decision rules. The [implementation plan](IMPLEMENTATION_PLAN.md) specifies the reproducible pipeline.

## Where the idea comes from

**Tied-Augment** trains on two augmented views of an image, supervises the classification task, and controls how similar the representations from the two views become. Table 9 provides a particularly relevant control. On ImageNet, two views with different RandAugment policies reached 78.5% accuracy and the tied method reached 79.6%. This distinction matters for our study because additional views already change the training signal. The appendix analyzes squared feature distance under small Gaussian input noise and relates it to the feature map’s input Jacobian. Extending that argument to language requires defining a view, aligning the two predictions at each position, and deciding what aspect of the prediction should agree. [Tied-Augment, §§3, 5 and appendix](https://proceedings.mlr.press/v202/kurtulus23a/kurtulus23a.pdf)

**NEFTune** supplies a text-compatible augmentation. It adds independent uniform noise to embedding coordinates during SFT. Its scaling accounts for the example length and embedding dimension. On LLaMA-2-7B trained on Alpaca, the authors reported an AlpacaEval win rate of 64.69% with noisy embeddings and 29.79% with ordinary SFT. They investigated output length, human preferences and embedding-neighbor changes. Their appendix compares sequence lengths of 512 and 1,024 on ShareGPT. These findings motivate testing perturbations at longer contexts, measuring verified outcomes, and explicitly separating the benefit of noise from the benefit of agreement. Two embedding views keep exactly the same tokens and labels. Robustness to a *reworded prompt* remains a separate test. [NEFTune, Algorithm 1, §5 and Appendix A.2](https://arxiv.org/pdf/2310.05914)

**The closest prior methods narrow the contribution.** R3F already applies random embedding perturbations and penalizes symmetric KL divergence between clean and noisy predictions. R-Drop uses two dropout realizations and penalizes divergence between their outputs. SymNoise uses opposing embedding perturbations during instruction tuning. In reasoning models, CurioSFT and SED-SFT explicitly study how SFT can preserve exploration for subsequent RL. The contribution to test here is the effect of coupling **independent embedding views** through specified output distances, at measured compute cost, on both clean SFT performance and downstream RLVR. A stronger claim needs a head-to-head comparison with the relevant alternatives. [R3F, Eq. 3](https://arxiv.org/pdf/2008.03156) · [R-Drop](https://arxiv.org/abs/2106.14448) · [SymNoise](https://arxiv.org/abs/2312.01523) · [CurioSFT](https://arxiv.org/abs/2602.02244) · [SED-SFT](https://aclanthology.org/2026.acl-short.54/)

## One SFT example, two views

Write a tokenized example as an embedding matrix $E$ with $L$ real tokens and width $d$. Draw independent, zero-mean perturbations $\delta_1,\delta_2$ under a chosen noise scheme. Run $E+\delta_1$ and $E+\delta_2$ through the same causal model with teacher forcing. During training both views see the same gold prefix, so their next-token scores are aligned even if their unconstrained generations would have diverged.

The two views align token for token. Three independent selectors control supervision, embedding noise, and tying. All default to `all`. For CE, $M$ contains positions whose next token is real and belongs to the same document. This supervises the system text, user prompt, assistant reasoning, final answer and template tokens. Embedding noise applies across the full sequence by default, with BOS and EOS embeddings kept clean and padding always excluded. This perturbs both prompt and response content while preserving boundary markers in both views. For tying, $A$ contains every real output position, including the last one in each document. Its logits are available even when there is no next target. The coefficient $\lambda$ weights the tie, and $z_{it}$ is the vocabulary score vector at position $t$ in view $i$.

$$
\mathcal L =
\tfrac12\left[\operatorname{CE}_M(z_1,y)+\operatorname{CE}_M(z_2,y)\right]
+\lambda\,\frac{1}{|A|}\sum_{t\in A} D(z_{1t},z_{2t}).
$$

For `[BOS, question, answer, EOS, PAD]`, only the embeddings of `question` and `answer` receive noise. Tying uses all four real logit rows, from BOS through EOS. CE has three targets, `question` from `BOS`, `answer` from `question`, and `EOS` from `answer`. A role selector can restrict any operation to `prompt`, `assistant`, or `final_answer` when those spans are available. Set `tying.tokens: supervised_predictions` to use exactly the logits that enter CE. Padding and transitions between packed documents never supply targets.

For example, two views of “A box holds 7 pens. How many pens are in 3 boxes?” have identical token IDs and answer targets. The CE term scores each next token in the question and the worked answer from its preceding tokens. The tie term can be large even when both views select the same most likely token, because their remaining scores can differ. A changed question about *4 boxes* has a different target. Its answer should change. Evaluating both a rewording and an answer-changing edit tests whether the learned invariance is useful.

### Four ways to measure disagreement

For one prediction position let $V$ be the vocabulary size, $\Delta z=z_1-z_2$, and $p_i=\operatorname{softmax}(z_i)$ at temperature 1. SFT uses the supplied next token at every supervised position. A decoding temperature has no effect on these updates. A temperature inside CE or JSD would change the loss itself. Both stay at 1 for the main experiment. Scaling raw or centered logits by $1/T$ simply scales their L2 tie by $1/T^2$.

| Measure | Definition | What it preserves across views |
|---|---|---|
| Raw logit L2 | $\lVert\Delta z\rVert_2^2/V$ | The numerical score for each vocabulary entry, including a shared offset |
| Centered logit L2 | $\lVert\Delta z-\overline{\Delta z}\,\mathbf1\rVert_2^2/V$ | Differences between vocabulary scores |
| Centered logit cosine | $1-c_1^\top c_2/(\lVert c_1\rVert_2\lVert c_2\rVert_2)$, with $c_i=z_i-\bar z_i\mathbf1$ and both norms above the floor | The direction of the centered vocabulary scores, allowing a different overall scale in each view |
| Jensen–Shannon divergence (JSD) | $\tfrac12\mathrm{KL}(p_1\Vert m)+\tfrac12\mathrm{KL}(p_2\Vert m)$, where $m=(p_1+p_2)/2$ | The predictive distribution, weighted by the probabilities of its outcomes |

Raw L2 equals centered L2 **plus the squared mean logit difference** exactly. Logits $[2,0]$ and $[5,3]$ produce identical probabilities. Their raw mean squared difference is 9, and their centered distance and JSD are both zero. Reporting the common-shift term tells us directly which part of the raw loss the centered variant removes. To compute JSD in log space, use log-softmax for each view and form the log of the arithmetic mixture with elementwise `logaddexp(logp1, logp2) - log(2)`. Natural logs express the result in nats, bounded between 0 and $\log 2$.

For logits $[1,0,-1]$ and $[4,0,-4]$, centered cosine costs zero while the top-token probability rises from 66.5% to 98.2%. The tie permits changes in confidence in either direction. The trainer uses half the squared distance between normalized centered vectors and floors each norm before division so uniform logits have a defined cost. [Trainer definition](IMPLEMENTATION_PLAN.md#5-models-loss-and-trainer-integration)

Hidden-state L2 asks which internal representations should remain stable and introduces a layer choice. Probability L2 measures squared *absolute* changes in probability and further suppresses changes to unlikely tokens. Both are legitimate distances. The four output losses let us distinguish common shifts, changes in score scale and direction, and probability-weighted changes at the same model interface.

## What the Taylor expansion establishes

Freeze the checkpoint and one teacher-forced prefix. Treat the real embeddings in that example as a vector $x$. The following expansions concern movement in **input embeddings** with model weights fixed. Let $\Sigma$ be the covariance of one view’s perturbation, conditional on the example. We use the small-noise approximation where the maps are sufficiently smooth and keep other randomness fixed when measuring its accuracy.

### What noise alone does to supervised loss

For clean CE $\ell(x)$, centered noise cancels the linear term on average. The leading correction is

$$
\mathbb E[\ell(x+\delta)]-\ell(x)
\;\approx\;\tfrac12\operatorname{tr}(H_\ell\Sigma).
$$

“Correction” means the **difference between the average noisy CE and the clean CE**. It is a theoretical quantity. The actual trainer can calculate CE directly on the noisy input. For intuition, take one input displacement and also look at its opposite. If clean CE is 1.00 and the two perturbed losses are 1.03 and 0.99, their average is 1.01. The pair contributes a positive change of 0.01. A linear slope alone would give matching increases and decreases. Curvature determines the leading imbalance.

The curvature of CE with respect to embeddings can have either sign. For isotropic noise, equal upward and downward curvatures on different axes can cancel in the trace. A saddle with principal curvatures $+100$ and $-100$ has the same zero second-order correction as a locally level surface under that noise. A negative trace lowers average noisy CE relative to clean CE to leading order. Inferring unstable optimization, lower seed variance for a competitor, or more peaked next-token probabilities requires other evidence.

### What the tie adds

Let $J=\partial z/\partial x$ be the input Jacobian of the next-token logits. To first order, the logit difference between the two views is $J(\delta_1-\delta_2)$. The independent draws give $\operatorname{Cov}(\delta_1-\delta_2)=2\Sigma$. Define $K=J\Sigma J^\top$, the locally predicted logit covariance for one view, $P=I-\mathbf1\mathbf1^\top/V$, the operator that removes the vocabulary mean, and $F=\operatorname{diag}(p)-pp^\top$ for the clean probabilities $p$. Then the respective expected ties at that position are

$$
\mathbb E D_{\rm raw}\approx \tfrac{2}{V}\operatorname{tr}(K),
\qquad
\mathbb E D_{\rm centered}\approx \tfrac{2}{V}\operatorname{tr}(PKP),
\qquad
\mathbb E D_{\rm JSD}\approx \tfrac14\operatorname{tr}(FK).
$$

For the cosine tie let $r=\lVert Pz\rVert_2$ at the clean output and $v=Pz/r$. Above the norm floor, the derivative of the centered unit vector with respect to logits is $(P-vv^\top)/r$. This projects out the common offset and the clean logit direction. The two independent input perturbations and the half-squared distance between unit vectors give

$$
\mathbb E D_{\rm cos}\approx \frac{\operatorname{tr}((P-vv^\top)K)}{r^2}.
$$

The L2 expressions follow by squaring the linearized output differences. For JSD, the leading term for nearby distributions is $\tfrac18\sum_j(\Delta p_j)^2/p_j$. Applying the softmax derivative gives $\tfrac18\Delta z^\top F\Delta z$ in logit space. All four leading terms are nonnegative. They penalize sensitivity to the perturbation directions selected by $\Sigma$. The training objective still contains the noisy CE contribution. Adding a tie gives an additional pressure whose strength and effect on clean accuracy must be measured. [Tied-Augment, Gaussian-noise analysis](https://proceedings.mlr.press/v202/kurtulus23a/kurtulus23a.pdf) · [Local geometry of JSD](https://arxiv.org/abs/quant-ph/0407147)

One consequence holds even for large perturbations. If the two logit vectors are independent draws from the same distribution at the fixed prefix, $\mathbb E\|z_1-z_2\|^2=2\operatorname{tr}(\operatorname{Cov}(z\mid x))$. This is the variance of the logits as the view changes. Taylor’s approximation connects it to local input sensitivity. On a frozen checkpoint, doubling a sufficiently small noise amplitude should approximately quadruple the average tie. Measuring the ratio across amplitudes and context lengths shows where the local explanation remains accurate.

Consider an unlikely candidate answer at a single next-token position. For a small increase $s$ to its logit, holding the other logits fixed, its probability $p$ changes by approximately $p(1-p)s$. Raw logit MSE charges $s^2/V$. The local JSD contribution for the whole distribution is $p(1-p)s^2/8$. As $p$ approaches zero, these pressures can differ markedly. This gives us a concrete diagnostic. On held-out prefixes, compare disagreement over plausible next tokens with disagreement over the low-probability tail, recording the total common-shift contribution separately. Compare the result with answer accuracy to see which changes actually mattered for prediction.

### Input sharpness and output entropy

Consider two models that each return a constant distribution throughout a small neighborhood of a prefix. One returns $[0.99,0.01]$, the other $[0.50,0.50]$. Each has zero local input curvature of CE and zero disagreement between views when its probabilities and logits stay constant. Their clean next-token entropies are about 0.056 and 0.693 nats. In one case the next token is nearly determined, in the other it is maximally uncertain. Consequently, a falling tie loss by itself gives no direction for entropy change. Measure entropy on **the same clean prefixes at temperature 1** across checkpoints. Entropy on a model’s own generated prefixes is a useful additional statistic with a different distribution of contexts.

## Which embedding perturbations to test

Noise distributions specify how large the displacement is and which directions it takes. Define token noise energy as $\mathbb E\|\delta_t\|^2$. The first three schemes below distinguish example length and embedding norm. The fourth isolates direction with a matched-energy control.

| Scheme | Perturbation at an eligible token | Expected energy at that token |
|---|---|---|
| NEFTune | Independent $U[-1,1]$ coordinates times $\alpha/\sqrt{Ld}$ | $\alpha^2/(3L)$ |
| Fixed reference length | Same uniform coordinates times $\alpha/\sqrt{L_{\rm ref}d}$ | $\alpha^2/(3L_{\rm ref})$ |
| Embedding-relative | $\rho\lVert e_t\rVert u$, for a uniformly random unit vector $u$ | $\rho^2\lVert e_t\rVert^2$ |
| Coordinate-proportional | $\delta_{tj}=\rho e_{tj}\xi_{tj}$, with independent centered unit-variance draws | $\rho^2\lVert e_t\rVert^2$ |

With NEFTune scaling, an example of $L$ real tokens and $m$ noise-eligible positions receives expected total energy $m\alpha^2/(3L)$. The original full-example value $\alpha^2/3$ follows when $m=L$. Excluded positions receive exactly zero noise. As length grows sixteenfold, the per-eligible-token root-mean-square magnitude falls fourfold. Fixed-reference noise keeps that magnitude stable while total energy grows with the number of eligible tokens. Whether a late prediction becomes correspondingly less perturbed under NEFTune is an empirical question because it depends on many preceding tokens. Use each original document’s real length inside a packed batch. Otherwise, the augmentation can change simply because an unrelated example shares the pack. [NEFTune, Algorithm 1 and accompanying footnote](https://arxiv.org/pdf/2310.05914)

Embedding-relative noise spreads energy evenly across directions. Coordinate-proportional noise allocates more to embedding coordinates of larger magnitude. Detach embedding-dependent scaling factors so that the gradient through the noise generator is held fixed across these comparisons. Calibrate schemes at a common reference length and report the realized perturbation norms by length and token embedding norm.

The amplitude $\alpha$ (or $\rho$) sets the perturbation magnitude. The coefficient $\lambda$ weights the resulting disagreement in training. Locally the tie contribution scales with $\lambda\alpha^2$ for fixed geometry, but $\alpha$ also changes the input to CE. Jointly tune the two with equal opportunities across losses. The distinct reductions for logit MSE, centered cosine and JSD make a numerically identical $\lambda$ a poor definition of equal regularization. Measure tie magnitude and tie-to-CE gradient norm on shared probes.

## How the two claims could succeed or fail

**SFT.** The untouched base checkpoint establishes an evaluation reference. Ordinary SFT establishes the practical training baseline. One-view NEFTune tests noise alone. Two independent noisy views with averaged CE and zero tying weight control for the additional view and its gradient. Pair that run with MEFTune on the same initialization, training examples, sequence limits, token budget, and schedule. Report measured GPU time separately and compare against using the extra compute for ordinary SFT. A gain over ordinary SFT that disappears against the untied two-view control supports a benefit of the two-view recipe while leaving the incremental tying claim unresolved.

**RLVR.** Initialize otherwise matched GRPO jobs from ordinary SFT, NEFTune and MEFTune. Choose checkpoints on development data and report the paired SFT and post-RL differences with uncertainty. A formal claim of comparable SFT accuracy requires an acceptable loss margin fixed before confirmation. Hold the RL prompt pool, verifier, sampling and cumulative generated-token budget fixed across initializers. Allow up to 16,384 rendered prompt tokens and 16,384 new tokens per rollout. For independent draws from one prompt with binary success probability $q$, the probability that a group of $G$ draws contains both a success and a failure is $1-q^G-(1-q)^G$. Such groups offer a relative reward signal. A policy can have high token entropy while assigning negligible probability to any correct solution. Record verified pass@1, sampled pass@k, mixed-reward groups and learning curves versus rollout tokens, along with entropy. Compare **absolute final RL accuracy** and improvement over each initialization. A checkpoint that makes a larger gain from a weaker starting point can still finish below the baseline. [DeepSeekMath, GRPO](https://arxiv.org/abs/2402.03300)

There are several scientifically useful outcomes. If the tie reduces local sensitivity but leaves SFT and RL performance comparable, report a measurable change in learned behavior with an unresolved task benefit. If clean SFT improves and the RL runs converge to comparable scores, the standalone SFT claim can stand on its own. If comparable SFT checkpoints differ in final RL performance, report their pre-RL entropy, verified sample diversity and rollout lengths to investigate why. An association across checkpoints motivates a mechanism experiment, for example comparing against a direct entropy-preserving SFT method trained on the same examples. It cannot establish entropy as the cause of a subsequent gain by itself.

The first 4B comparison trains on tool-free chain-of-thought examples from Nemotron-SFT-Math-v4 whose full rendered conversation fits within 16,384 tokens. Curation drops longer rows before packing. Select the recipes once in an Optuna study using held-out Nemotron accuracy. Every confirmation seed for a given method uses the same saved noise and tying settings. Compare the resulting final checkpoints by greedy accuracy on GSM8K. For the later RL study, restore the masked public-source records in Nemotron-RL-Math-v2 before filtering. Enforce separation of problem families across training and held-out evaluations. The verifier reads completed outputs externally. The model receives no tool calls, code execution, or judge feedback during generation. In the follow-up decoding study, evaluate the selected base, SFT and RL checkpoints greedily and with independent samples at temperatures 0.7, 1.0 and 1.3. One set of verified completions per prompt and temperature supplies all supported pass@k values. Report RL training-prompt pass@k separately from held-out performance. Track length and answer-extraction failures, and test paired rewordings and answer-changing problem variants. [SFT dataset](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4) · [RL dataset and restoration instructions](https://huggingface.co/datasets/nvidia/Nemotron-RL-Math-v2) · [Math-Verify](https://github.com/huggingface/Math-Verify) · [Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)

Start with the Qwen3.5 4B base checkpoint for the pilot and primary comparisons, then replicate at 9B. If time remains, repeat the comparison at 0.8B. OLMo 3 7B is a candidate for a separate cross-family study. A cross-family result tests model dependence, and a non-math result tests task dependence. Neither substitutes for the other. The experiment document identifies the minimum comparisons needed before the January 14 abstract and January 22, 2027 paper deadlines, both 11:59 p.m. Anywhere on Earth. [4B Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) · [9B Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) · [0.8B Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) · [OLMo 3 7B](https://huggingface.co/allenai/Olmo-3-1025-7B) · [ICML 2027 call](https://icml.cc/Conferences/2027/CallForPapers)
