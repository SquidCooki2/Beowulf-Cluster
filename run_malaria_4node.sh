#!/usr/bin/env bash
# ==============================================================================
# Run the NIH Malaria (MobileNetV2) job on the 4-node heterogeneous cluster
# Execute from Head Node: prodesk2 (192.168.1.12)
# Usage:
#   bash run_malaria_4node.sh                  # Train (10 epochs, FLOPS partition)
#   bash run_malaria_4node.sh --mode infer     # Run pipelined inference benchmark
#   bash run_malaria_4node.sh --epochs 5       # Override any run_stage.py flags
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec bash "${SCRIPT_DIR}/launch_cluster_4node.sh" \
    --model malaria_mobilenet \
    --mode train \
    --epochs 10 \
    --partition flops \
    --data-dir /shared/data \
    --run-id malaria-4node \
    --platform-label 4node-hetero \
    "$@"
