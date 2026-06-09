#!/usr/bin/env bash
# Bring up the autoresearch experiment on pve-gpu01's RTX 3090 (CT 108, docker).
#
# Prereqs: pve-gpu01 powered on, WireGuard tunnel up on this Mac ("Boti" profile,
#          scutil --nc start "Boti"), then:  ./scripts/pve-gpu-autoresearch.sh
#
# Runs autoresearch in a docker container inside CT 108 (which already has GPU
# passthrough + nvidia container runtime, proven by ollama/immich-ml). Work area
# persists on the host ZFS dataset at /mnt/ml-data/autoresearch.
set -euo pipefail

PVE=root@10.8.0.101
CT=108

echo "=== 1. Host checks (Proxmox) ==="
ssh -o ConnectTimeout=10 "$PVE" "
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
  pct status $CT | grep -q running || pct start $CT
  mkdir -p /mnt/ml-data/autoresearch
"

echo "=== 2. Container bring-up (inside CT $CT, via docker) ==="
ssh "$PVE" "pct exec $CT -- bash -s" << 'CTEOF'
set -euo pipefail
docker rm -f autoresearch 2>/dev/null || true
# pytorch image with CUDA; /mnt/ml-data is bind-mounted from the PVE host into CT 108
docker run -d --name autoresearch --gpus all \
  -v /mnt/ml-data/autoresearch:/work \
  -w /work \
  pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel \
  sleep infinity
docker exec autoresearch bash -c '
  set -e
  apt-get update -qq && apt-get install -y -qq git curl > /dev/null
  command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh)
  export PATH=$HOME/.local/bin:$PATH
  [ -d autoresearch ] || git clone --depth 1 https://github.com/karpathy/autoresearch
  cd autoresearch && uv sync
  nvidia-smi --query-gpu=name --format=csv,noheader
  echo "CONTAINER READY"
'
CTEOF

echo "=== 3. Smoke test: data prep + one 5-min baseline run ==="
ssh "$PVE" "pct exec $CT -- docker exec autoresearch bash -c '
  export PATH=\$HOME/.local/bin:\$PATH && cd /work/autoresearch &&
  uv run prepare.py && timeout 900 uv run train.py | tail -15
'"

echo ""
echo "Done. Next steps:"
echo "  - Stage A adaptation (enwik9 data, K-slice eval): see EXPERIMENTS.md"
echo "  - Drive the loop: ssh $PVE 'pct exec $CT -- docker exec -it autoresearch bash'"
