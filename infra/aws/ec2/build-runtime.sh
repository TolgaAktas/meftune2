#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  b300) target=blackwell ;;
  p5en) target=hopper ;;
  *) echo "usage: $0 b300|p5en" >&2; exit 2 ;;
esac
root=$(git rev-parse --show-toplevel)
revision=$(git -C "$root" rev-parse HEAD)
base=$(git -C "$root" show "$revision:infra/aws/images/release.yaml" | awk '$1=="gpu_base:" {print $2}')
[[ $base == *@sha256:* ]]
# Supply only committed build inputs. The archive excludes credentials, caches and run artifacts.
git -C "$root" archive "$revision" pyproject.toml configs src vendor infra/aws/images research/nemotron_4b |
  docker buildx build --load --platform linux/amd64 --build-arg "BASE=$base" --build-arg ROLE=gpu \
    --build-arg "GPU_TARGET=$target" --label "org.opencontainers.image.revision=$revision" \
    -t "meftune-$1:$revision" -f infra/aws/images/Dockerfile -
docker image inspect "meftune-$1:$revision" --format '{{.Id}}'
