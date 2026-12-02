# Four-Node MobileNetV2 Data-Parallel Training Report

Results from running the new synchronous CPU data-parallel training path (`engine/data_parallel.py`, commit `ba66026` plus Gloo interface auto-detection fix) on the 4-node heterogeneous Beowulf cluster from head node `prodesk2`, compared against the existing 4-node 1F1B pipeline-parallel and HPC baselines.

---

## 1. Environment, Hardware, and Configuration

- **Git checkout**: `/shared/pipe1f1b` on branch `pranav-optimizations` (base commit `ba66026`, with automatic `GLOO_SOCKET_IFNAME` binding added to `engine/data_parallel.py`).
- **Interpreter & packages**: `/shared/venv/bin/python3` — Python `3.12.3`, `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `numpy 2.5.4`.
- **Dataset**: `/shared/data/malaria_128.npz` (`27,558` total images: `22,046` train / `22,016` used per epoch across `688` global steps, `2,756` val, `2,756` test).
- **Fixed hyperparameters** (`config_4node.json`): `model=malaria_mobilenet` (MobileNetV2, pretrained ImageNet weights), `batch_size=32` (`local_batch_size=8` per worker in data-parallel; `micro_batch_size=4 × 8` microbatches in pipeline-parallel), `optimizer=Adam`, `lr=0.0001`, `seed=0`, `dtype=float32`.
- **Distributed backend**: PyTorch `DistributedDataParallel` over `gloo` (`tcp://192.168.1.12:29500`).

| Rank | Host | IP | NIC (Gloo) | CPU | Logical Cores | `torch_threads` |
| :---: | --- | --- | --- | --- | :---: | :---: |
| 0 | `prodesk2` | `192.168.1.12` | `enp2s0` | Intel Core i5-9500T @ 2.20GHz | 6 | 6 |
| 1 | `prodesk1` | `192.168.1.11` | `enp2s0` | Intel Core i5-9500T @ 2.20GHz | 6 | 6 |
| 2 | `prodesk3` | `192.168.1.13` | `enp2s0` | Intel Core i5-9500T @ 2.20GHz | 6 | 6 |
| 3 | `thinkpad1` | `192.168.1.14` | `enp0s31f6` | Intel Core i5-8265U @ 1.60GHz | 8 | 4 |

---

## 2. Commands Executed (from `/shared/pipe1f1b`)

### 1-epoch smoke verification (`--limit 128`, 3 global steps)

```bash
bash launch_cluster_4node.sh --mode train --parallelism data \
  --limit 128 --epochs 1 --data-dir /shared/data --run-id mobilenet-data-smoke
```

Result: completed cleanly across all 4 nodes (`76.5 images/s`, `val_acc=0.6154`, `peak_rss_mb=1854.3 MB`).

### Full-dataset 3-epoch benchmark (`engine-malaria-4node-data`)

```bash
bash launch_cluster_4node.sh --mode train --parallelism data \
  --epochs 3 --data-dir /shared/data --run-id engine-malaria-4node-data
```

Artifacts saved:
- Metrics JSON: `results/engine-malaria-4node-data/train.json`
- Trained full model weights (on cluster `/shared/pipe1f1b`): `results/engine-malaria-4node-data/weights/model.pt`

---

## 3. Per-Epoch Results (`engine-malaria-4node-data`)

| Epoch | Train Time (s) | Val Time (s) | Total Epoch (s) | Train Throughput (img/s) | Train Loss | Val Loss | Val Acc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 158.67 | 3.55 | 162.21 | 138.75 | 0.1362 | 0.1091 | 0.9630 |
| 2 | 157.37 | 3.51 | 160.88 | 139.90 | 0.1023 | 0.1072 | 0.9663 |
| 3 | 162.92 | 3.48 | 166.39 | 135.14 | 0.0914 | 0.0901 | **0.9713** |
| **Mean** | **159.65** | **3.51** | **163.16** | **137.93** | — | — | — |

- **Final test set (`n=2,756`)**: accuracy **`0.9699`** (`96.99%`), loss **`0.0968`**.
- **Time to 95% validation accuracy target**: **`162.2 s`** (reached on Epoch 1 at `96.30%`).
- **Max peak RSS across all 4 workers**: **`1921.5 MB`**.

---

## 4. Comparison vs. 4-Node Pipeline Parallelism & Baselines

All MobileNetV2 runs use the identical dataset split, `batch_size=32`, `lr=0.0001`, `seed=0`, and pretrained ImageNet initialization.

| Run / Strategy | Hardware | Epochs | Mean `train_s` | Mean `val_s` | Mean `s/epoch` | Mean Train `img/s` | Time to 95% Val Acc | Best Val Acc | Test Acc | Peak RSS (MB) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-node Data-Parallel (`engine-malaria-4node-data`)** | 3× ProDesk + 1× ThinkPad | 3 | **159.65** | **3.51** | **163.16** | **137.93** | **162.2 s** | **0.9713** | **0.9699** | 1921.5 (max across nodes) |
| 4-node Pipeline FLOPS (`engine-malaria-4node-flops`, `[5,5,5,4]`) — Ep 1–3 | 3× ProDesk + 1× ThinkPad | 3 (of 10) | 167.16 | 11.71 | 178.87 | 131.71 | 179.8 s | 0.9670 | — | 2009.3 (stage 0) / 381.9 (stage 3) |
| 4-node Pipeline FLOPS (`engine-malaria-4node-flops`, `[5,5,5,4]`) — All 10 | 3× ProDesk + 1× ThinkPad | 10 | 166.88 | 11.71 | 178.59 | 131.93 | 179.8 s | 0.9699 | 0.9695 | 2009.3 (stage 0) / 381.9 (stage 3) |
| 4-node Pipeline Static (`engine-malaria-4node-static`) | 3× ProDesk + 1× ThinkPad | 2 | 168.17 | 11.87 | 180.04 | 130.92 | 181.2 s | 0.9644 | 0.9684 | 376.9 (stage 3) |
| 3-node Pipeline (`engine-malaria-3node`) | 3× ProDesk | 10 | — | — | 208.0 | 113.2 | 211 s | 0.9724 | 0.9608 | — |
| HPC CPU (`hpc-cpu-malaria_mobilenet-26226`) | Xeon Gold 6154 (8 threads) | 10 | 132.30 | 6.83 | 139.13 | 166.39 | 138.1 s | 0.9742 | 0.9688 | 3045.7 |
| HPC GPU (`hpc-cuda-malaria_mobilenet-26225`) | GTX 1080 Ti | 10 | — | — | 26.7 | 873.6 | 26 s | 0.9728 | 0.9499 | — |

### Key Takeaways

1. **Faster training and validation than 4-node 1F1B pipeline parallelism**:
   - **Training throughput**: `+4.5%` faster than the 10-epoch FLOPS-weighted pipeline mean (`137.93` vs `131.93 img/s`, and `+4.7%` vs pipeline epochs 1–3).
   - **Validation time**: `3.33×` faster (`3.51 s` vs `11.71 s`) because validation is sharded across all 4 replicas in parallel rather than streamed through a 4-stage pipeline.
   - **Total wall-clock time per epoch**: `8.6%` faster (`163.16 s` vs `178.59 s`, saving `15.4 s/epoch`).
   - **Time to 95% target accuracy**: `9.8%` faster (`162.2 s` vs `179.8 s`).
2. **Matching/stronger accuracy in 3 epochs**:
   - Reached `0.9713` validation accuracy and `0.9699` test accuracy in 3 epochs, matching the 10-epoch pipeline test accuracy (`0.9695`) and slightly exceeding the 10-epoch HPC CPU test accuracy (`0.9688`).
3. **Memory vs. model-size trade-off**:
   - In data-parallel mode, every node holds the full dataset array and full MobileNetV2 replica (`1921.5 MB` max RSS across nodes). In pipeline mode, only stage 0 loads the dataset (`2009.3 MB`), while stages 1–3 stay around `382 MB`. For small CNNs like MobileNetV2 (~2.2M parameters, ~8.8 MB fp32), data parallelism fits comfortably in RAM and outperforms pipeline parallelism; for larger models (e.g., SmolVLM-256M) or memory-constrained workers, pipeline parallelism remains essential.
4. **Heterogeneous straggler effect**:
   - Because synchronous DDP assigns an equal `local_batch_size=8` to all 4 workers, each step barrier is paced by the slower `thinkpad1` (i5-8265U, 4 torch threads) alongside Gloo gradient all-reduce over 1 Gbps Ethernet. Uneven microbatch/batch weighting across workers or gradient compression could unlock further gains in data-parallel mode.

---

## 5. Operational Fix Applied During Execution

During the initial smoke test, PyTorch's Gloo backend failed `connectFullMesh` with `SO_ERROR: Connection refused, remote=[127.0.1.1]:...` because Ubuntu's `/etc/hosts` maps local hostnames to `127.0.1.1` when `GLOO_SOCKET_IFNAME` is unset. Because the ProDesk nodes use `enp2s0` while `thinkpad1` uses `enp0s31f6`, a single hardcoded interface name cannot work cluster-wide.

**Fix in `engine/data_parallel.py`**: Added `_interface_for_ip(ip)` to resolve each rank's configured `192.168.1.x` IP to its local NIC via `ip -o -4 addr show` and set `GLOO_SOCKET_IFNAME` automatically (unless already provided in the environment) before `dist.init_process_group("gloo", ...)`.
