#!/usr/bin/env bash
# Isolate the pinned NeMo judge and the dependencies used by its text inference path.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
runtime="$repo/run_artifacts/claude-judge/runtime"
revision=b123c1ac994f105a0624c099725229bfd1fd19d8
mkdir -p "$(dirname "$runtime")"
if [[ ! -x "$runtime/bin/python" ]]; then
  uv venv --python 3.12 "$runtime"
fi
uv pip install --python "$runtime/bin/python" --no-deps \
  "nemo-skills @ git+https://github.com/NVIDIA-NeMo/Skills.git@$revision"
uv pip install --python "$runtime/bin/python" \
  'litellm[caching]==1.84.10' 'mcp<2' 'hydra-core==1.3.2' 'math-verify[antlr4-9-3]==0.9.0' \
  'transformers==5.14.1' 'anthropic==2.21.0' rich tqdm requests
LITELLM_LOCAL_MODEL_COST_MAP=True "$runtime/bin/python" -m nemo_skills.inference.llm_math_judge --help >/dev/null
