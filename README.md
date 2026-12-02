# Beowulf Cluster: Heterogeneous Distributed Engine

A Beowulf cluster: defined as a parallel-processing computer cluster built from inexpensive, commodity-grade hardware

This repository contains the codebase and orchestration tools for a Beowulf Cluster designed for distributed deep learning training and inference. The cluster is being expanded to a heterogeneous 4-node setup consisting of 3 HP ProDesk 400 G5 PCs and 1 laptop. The laptop's hardware specifications are pending.

## Current Cluster Hardware

The original cluster consisted of 2 Lenovo ThinkCentre M900 PCs and 3 HP ProDesk 400 G5 PCs. Both ThinkCentre M900s failed and were removed from service, leaving the 3 HP ProDesk nodes as the active cluster.

RAM was salvaged from the ThinkCentres, and one 8 GB RAM stick was successfully added to one of the HP ProDesk nodes.

A laptop is being added as the fourth node to introduce a different hardware platform alongside the three ProDesks. Its model, CPU, RAM, and other specifications will be documented once available.

The existing three-node setup uses `config_3node.json` and `launch_cluster_3node.sh`. The four-node launcher includes the ThinkPad as the fourth worker. The original five-node configuration and launcher remain in the repository for reference.

## Write-ups coming soon!
We are in the process of development, so full write-ups will come soon!

---

## Repository Structure

```
.
├── config_3node.json       # Existing 3-node ProDesk configuration
├── config.json             # Original 5-node cluster configuration
├── requirements.txt        # Python dependencies (torch, transformers, datasets, pyzmq, torchvision, numpy)
├── network/
│   ├── __init__.py
│   └── transceiver.py      # Non-blocking point-to-point ZeroMQ tensor transport
├── engine/
│   ├── __init__.py
│   ├── partitioner.py      # FLOPS-weighted heterogeneous layer partitioner
│   ├── scheduler.py        # 1F1B state machine (Warmup -> 1F1B Steady State -> Cooldown)
│   ├── runner.py           # Real-data training / inference loops for one stage
│   └── inference.py        # Pipelined forward-only inference with end-to-end acks
├── models/
│   ├── __init__.py
│   ├── registry.py          # Model name -> stages, input shape, loss, dataset
│   ├── stage_utils.py       # Splits a model into N sequential stages
│   ├── malaria_mobilenet.py # Pretrained MobileNetV2 (malaria cells) sliced into stages
│   └── scienceqa_smolvlm.py # SmolVLM-256M Vision-Language Model sliced into stages
├── data/
│   ├── __init__.py
│   ├── malaria.py           # NIH Malaria dataset loader (shared fixed split)
│   └── scienceqa.py         # ScienceQA multimodal dataset loader (shared fixed split)
├── training/
│   └── train_local.py      # Single-device trainer (HPC GPU/CPU node / laptop)
├── benchmark/
│   ├── metrics.py          # Shared timing / system-info / JSON helpers
│   ├── infer_local.py      # Inference benchmark for the HPC side
│   ├── launch_local.py     # Run all engine stages on one machine (dev / smoke tests)
│   └── compare.py          # Merge engine + HPC results into a table, speedups and plot
├── hpc/
│   ├── benchmark_gpu.slurm # HPC GPU benchmark job (train + inference)
│   ├── benchmark_cpu.slurm # HPC CPU-only benchmark job (train + inference)
│   ├── run_benchmark.sh    # Shared job body
│   └── submit_gpu_job.slurm # Plain training job (no benchmark JSON/inference)
├── run_stage.py            # Main node daemon executed on each physical machine (--mode synthetic|train|infer)
├── launch_cluster_3node.sh # Launch the existing 3-node ProDesk setup over SSH (forwards args)
├── launch_cluster.sh       # Original 5-node SSH launcher
└── docs/                   # Cluster setup (cluster_setup.md), HPC guide, and research blueprints
```
---

## Train MobileNet on four nodes

From prodesk2, run either command from the shared checkout. Use distinct run IDs to keep results from both strategies.

```bash
bash launch_cluster_4node.sh --mode train --parallelism pipeline --run-id mobilenet-pipeline
bash launch_cluster_4node.sh --mode train --parallelism data --run-id mobilenet-data
```

The CLI overrides `parallelism` in `config_4node.json` (default `pipeline`). Pipeline training divides the model into stages and takes one optimizer step per eight microbatches of four images. Data training uses Gloo and one full MobileNet per node. With global `batch_size: 32`, each worker processes eight different images before the synchronized Adam update. Keep the two global batch sizes equal for comparisons. Data mode requires a global batch divisible by the worker count and the same dataset on all workers (default `/shared/data`). The rendezvous uses the first node's IP and `ddp_port` (default 29500).

Data mode writes cluster metrics to `results/<run-id>/train.json` and the full model to `weights/model.pt`. Pass that weights directory to another MobileNet data-mode run to initialize from those weights with a fresh optimizer. Pipeline runs use per-stage checkpoints. Data mode currently supports MobileNet training only.

## Profile four-node training splits

Run from `prodesk2` with the shared environment, ScienceQA dataset, and pretrained
SmolVLM cache prepared as described in `docs/hpc_setup_and_benchmarking.md`.
The four-node launcher forwards these options to every stage. In `config_4node.json`,
keep `micro_batch_size` at 4 and `num_microbatches` at 8 for both runs (32 examples
per optimizer update). Use fresh run IDs to avoid mixing old and new stage reports.

```bash
bash launch_cluster_4node.sh --mode profile --model scienceqa_smolvlm \
  --layer-counts 7 9 8 6 --profile-warmup-steps 2 --profile-steps 10 \
  --data-dir /shared/data --run-id profile-smolvlm-baseline

bash launch_cluster_4node.sh --mode profile --model scienceqa_smolvlm \
  --layer-counts 6 10 8 6 --profile-warmup-steps 2 --profile-steps 10 \
  --data-dir /shared/data --run-id profile-smolvlm-candidate

python3 -m benchmark.compare_profiles \
  results/profile-smolvlm-baseline results/profile-smolvlm-candidate
```

The recorded `[7, 9, 8, 6]` split is the baseline. `[6, 10, 8, 6]` is a candidate
to measure. Explicit counts override automatic partition selection and also work
with `--mode train`. SmolVLM counts must sum to 30. For MobileNetV2, use
`--model malaria_mobilenet` and counts summing to 19, for example `--layer-counts 5 5 5 4`.

Profile mode performs real training updates, with two warmup steps and ten measured
steps by default. It cycles through deterministic training epochs if necessary.
It skips validation, test evaluation, and checkpoint writes. Each stage writes
`profile_stage<N>.json`. Timings are totals over measured steps, with forward,
backward (including loss), optimizer (including gradient reset), batch preparation,
serialization plus send, receive waiting, and deserialization reported separately.
Transfer counters exclude synchronization and warmup. Peak RSS is the process
lifetime peak, including model and data loading. Stage 0 measures examples/second
through a final completion handshake after every stage's optimizer has finished;
this includes handshake overhead. Warmup completion is synchronized before timing.

The comparison rejects incomplete runs or different training settings, software,
node order, hardware, and thread settings. Keep datasets and starting weights
identical between runs. It ranks measured throughput and suggests an adjacent
one-layer move using stage compute totals. This suggestion requires another run;
it does not predict a speedup. Repeat runs to assess noise before choosing a split.

For a local smoke test, create a small temporary `malaria_128.npz` containing `x`
(uint8 images shaped `[N, 128, 128, 3]`) and `y` (int64 class labels), then run:

```bash
python3 -m benchmark.launch_local --config config_4node.json -- \
  --mode profile --model malaria_mobilenet --no-pretrained --threads 1 \
  --layer-counts 5 5 5 4 --profile-warmup-steps 1 --profile-steps 2 \
  --data-dir /tmp/beowulf-fixture --results-dir /tmp/beowulf-profile --run-id smoke
python3 -m benchmark.compare_profiles /tmp/beowulf-profile/smoke
```

Use at least 40 fixture samples to provide one complete training batch. Local
fixture timings only verify the reporting workflow.
