# Generative evaluation engine

Post-training checkpoint evaluations use offline vLLM 0.35.0. On an eight-GPU host, each rank loads one replica of the same checkpoint on its GPU. It feeds the replica a queue of independent math prompts. When one answer finishes, vLLM can admit another prompt from the queue. Each rank closes its engine before opening the next checkpoint. The controller grades the completed prediction artifact through the existing dataset adapter.

## Evidence for engine selection

Pie published these measurements for Qwen3.5-9B on one B200 with 180 GB. The first column is steady-state output speed for one request. The second is peak aggregate output speed as concurrency increases. The inputs were 512 random tokens, the outputs were 256 tokens, and decoding was greedy. The single-request benchmark credits the faster standard or speculative run when available. [Results](https://pie-project.org/benchmarks/performance) · [Workload definitions](https://pie-project.org/benchmarks/methodology/test-conditions)

| Candidate | One request, output tokens/s | Batched, output tokens/s |
| --- | ---: | ---: |
| vLLM | 248 | 22,510 |
| SGLang | 280 | 20,434 |
| TensorRT-LLM | 275 | 10,027 |

vLLM led these three candidates in batched decode. Its Python API also accepts the exported checkpoint directory, tokenized prompts and individual sampling parameters in one call. The publisher also reports 284 single-request and 23,777 batched tokens/s for its own Pie engine. SGLang is the closest of the other two candidates if long math completions give a different ranking. A separate 2023 vLLM study reported 14–24× the throughput of Hugging Face Transformers for one completion per request on LLaMA-7B/A10G and LLaMA-13B/A100 using ShareGPT lengths. Estimating the speedup for our Qwen3.5-4B checkpoint on B300 requires a matched run with our prompts and stopping rules. [Offline vLLM API](https://docs.vllm.ai/en/stable/api/vllm/entrypoints/llm/) · [HF comparison](https://vllm.ai/blog/2023-06-20-vllm)

## Configuration and run contract

- Configure the existing `infer` stage in `configs/stages/infer.yaml`. The defaults submit up to 64 requests per shard with up to 32 active sequences per GPU and a GPU memory fraction of 0.85. Smaller panels distribute their shards across available ranks. The engine chooses its native attention backend. Set `max_model_len` to bound the context reserved for an evaluation. A request must fit the prompt and its full output budget.
- The GPU image builds an independent inference environment in `/opt/meftune-vllm`. Its CUDA 13.2 stack requires a compatible host driver. On a separately provisioned host, point `MEFTUNE_VLLM_PYTHON` or the stage's `engine_python` to an interpreter with the pinned vLLM release. A CPU run needs the platform's vLLM CPU build. [Release wheels](https://wheels.vllm.ai/0.35.0/)
- The application tokenizer renders the checkpoint chat template once per request and passes exact input token IDs to the engine. Checkpoint EOS IDs apply to all requests. A distinct assistant terminator applies to chat requests. The dataset can specify stop strings. Each draw keeps its keyed seed, temperature and top-p. The engine consumes the checkpoint's repetition penalty and sampled top-k and min-p settings. Different kernels and random number generators can produce different outputs with the same seed. Use the same engine release and configuration across all arms.
- Prediction records retain the source, problem, sample, draw and checkpoint IDs, completion, token counts and finish reason. The manifest identifies the engine configuration. Stage counters include elapsed seconds, newly completed requests per second, newly generated output tokens per second and rows reused on retry. The end-to-end throughput includes startup, prefill, decoding, synchronization and writing the shards. Per-shard timings in the manifest cover the generation call. The pipeline publishes the counters to its configured W&B run.
- For a B300 comparison, use the same frozen panel, checkpoint, bfloat16 weights, prompt token IDs, generation cap, stop rules and GPU count. Compare wall time, generated tokens, completed problems per second, fraction hitting the length limit, and paired grades. Reuse the corrected assistant-turn stop rule for every candidate. A decoder that continues after the assistant turn performs a different workload.

To exercise a real GPU checkpoint on an available host, set `MEFTUNE_TEST_VLLM_MODEL` to the local model directory and run `python -m unittest discover -s tests -p test_vllm_engine.py`. This opt-in check sends the same chat prompt twice in one batch and checks both results. The offline SFT pipeline smoke test also accepts `MEFTUNE_TEST_CPU_VLLM_PYTHON` to train, export, decode and grade a tiny Llama using native vLLM. The macOS CPU wheel lacks a BF16 convolution operation for hybrid Qwen3.5. The GPU check covers that architecture when pointed at a Qwen checkpoint.
