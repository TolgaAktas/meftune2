# 4B batch measurements on one eight-GPU B300 instance

The fastest of the six configurations tested used **3 examples per GPU, one accumulation step and 24 examples per optimizer update**. Length grouping sorts a window spanning eight optimizer updates by example length and shuffles the complete updates. At global batch 24 this is a 192-example window. The previous configuration used one example per GPU and accumulated three times. Both process the 50,000 examples in 2,084 updates per epoch.

## Useful training tokens per second

Each timing used the same 288 intact examples and 1,433,209 non-padding input tokens from the registered tuning roster, after one untimed optimizer update. The two independently noised views share the same source tokens, which count once in the useful-token rate. Trials used Qwen3.5-4B-Base, BF16, eight B300 GPUs, DeepSpeed ZeRO-2, FlashAttention 4, NEFTune noise at α = 5 and centered logit L2 at λ = 0.1501821961. Other tying losses share the capacity check below. Checkpoint publication, evaluation and model startup fall outside these timings.

| Examples per GPU | Accumulation | Examples per update | Length grouping | Useful tokens/s | Padding positions | Peak device GiB |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 3 | 24 | Original order | 24,117 | 0 | 48.25 |
| 3 | 1 | 24 | Original order | 18,206 | 1,006,154 | 70.93 |
| 18 | 1 | 144 | Original order | 16,455 | 2,493,437 | 265.82 |
| 1 | 3 | 24 | Grouped | 38,459 | 0 | 48.25 |
| **3** | **1** | **24** | **Grouped** | **43,074** | **31,817** | **71.23** |
| 18 | 1 | 144 | Grouped | 25,133 | 131,909 | 235.28 |

Length grouping alone improved throughput with one example per GPU. Each rank had zero padding in that configuration. Bringing the lengths processed by the eight ranks closer together is consistent with that result. At three examples per GPU, grouping also removed 97% of the padding observed in original order. The selected configuration improved useful-token throughput by 1.79× over the original batch of one. These are short timings on one panel with a single run per configuration. They do not establish an end-to-end speedup for an entire fit.

## Memory at the context limit

The capacity test used two optimizer updates with intact 16,384-token inputs on every GPU. With JSD, 18 examples per GPU used 242.95 GiB (90.75%), 19 used 255.26 GiB (95.35%) and 20 used 267.57 GiB (99.95%). Batches of 24 and 32 ran out of memory. Raw logit L2, centered logit L2 and centered cosine also passed at 18 with a 5% device reserve. The peak estimate adds the allocator’s maximum reserved memory to the non-PyTorch device memory observed at the end of the run, taking the maximum across ranks.

The original-order batch of 18 reached 99.3% on variable-length examples. Selection therefore checks the memory margin on both the context-limit test and the mixed-length timing. The 4B hardware results apply to this release and these model, optimizer and context settings.

The raw measurements and the SHA-256 hashes of the six speed trials are in `s3://refiner-rlvr-bucket/meftune2/b300-50k-20261214/separate-v1/batch-4b/qualified-batch.json` and its sibling files. [W&B batch qualification](https://forge.coreweave.com/wandb/tolgaaktas/meftune2/runs/batch-735a7f72af2e639e)

## Plain SFT on eight B300 GPUs

On December 14, 2026, the plain Qwen3.5-4B-Base benchmark targeted a peak of 260 decimal GB per GPU. It used one clean view, BF16, ZeRO-2, FlashAttention 4, one accumulation step and length grouping over eight optimizer updates. The mixed-length timings used the same 576 examples containing 2,963,899 input tokens after a separate warmup update. The full-length tests ran two optimizer updates with 16,384 tokens in every sequence on every rank. Each peak combines the PyTorch allocator high-water mark and the observed non-PyTorch usage. [W&B measurement record](https://forge.coreweave.com/wandb/tolgaaktas/meftune2/runs/plain-batch-check-4b-50k-b300-v1)

| Workload | Examples/GPU | Global batch | Peak across ranks, decimal GB (min–max) | Useful tokens/s |
|---|---:|---:|---:|---:|
| Mixed-length timing | 6 | 48 | 75.2–85.5 | 77,436 |
| Mixed-length timing | 12 | 96 | 105.3–137.4 | 75,553 |
| Full-length capacity | 23 | 184 | 220.6–221.4 | 90,066 |
| Full-length capacity | 28 | 224 | 261.9–262.7 | 89,669 |

The 50,000-example benchmark selected **28 examples per GPU** on memory grounds. The busiest rank used 91.4% of CUDA-visible capacity in the full-length test. The registered roster contains 243,957,025 input tokens and yields 224 optimizer updates at this batch. To reproduce the batch, override `_fit.sft_config.per_device_train_batch_size=28` and `deployment.ec2.effective_batch_examples=224` in `registered_plain_sft`. Compare end-to-end training throughput on the mixed-length workload before using the full-length rates to estimate cost. [W&B benchmark pipeline](https://forge.coreweave.com/wandb/tolgaaktas/meftune2/runs/pipeline-plain-sft-qwen35-4b-nemotron-50k-b224-v1)
