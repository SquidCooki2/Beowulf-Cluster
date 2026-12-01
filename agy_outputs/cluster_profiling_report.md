# Four-Node CPU Training Profiling Report

Results from carrying out the short profiling workflow in `docs/cluster_profiling_handoff.md` on the 4-node Beowulf cluster from head node `prodesk2`. No code edits were made, and all existing checkpoints and prior benchmark results were preserved.

---

## 1. Commit, Environment, and Cluster Hardware

- **Git checkout**: `/shared/pipe1f1b` on branch `pranav-optimizations`, commit **`1fd4137`** (`Add short training profiler and cluster experiment handoff`).
  - Pre-switch `/shared/pipe1f1b/results/summary.md` and `git diff` patch were backed up before switching from `main` (`b87501b`) to `pranav-optimizations` (`1fd4137`), and all existing `results/engine-*/weights/*` checkpoints remain untouched.
- **Interpreter & packages (all 4 nodes)**: `/shared/venv/bin/python3` — Python `3.12.3`, `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `numpy 2.5.4`, `zmq 27.3.0`, `transformers 5.24.0`, `datasets 5.2.0`.
- **Fixed training settings** (`config_4node.json`): `micro_batch_size=4`, `num_microbatches=8`, `batch_size=32`, `lr=0.0001`, `seed=0`, `optimizer=Adam`, `dtype=float32`, `pretrained=true`, `/shared/data` (`scienceqa_128.npz`: 8,265 train samples; `malaria_128.npz`: 27,558 total), `HF_HOME=/shared/hf_cache`, `TORCH_HOME=/shared/torch_cache`.

| Stage | Host | IP | CPU | Logical Cores | `torch_threads` | RAM (Total / Avail) |
| --- | --- | --- | --- | :---: | :---: | --- |
| 0 | `prodesk2` | `192.168.1.12` | Intel Core i5-9500T @ 2.20GHz | 6 | 6 | 7.6 GiB / 6.8 GiB |
| 1 | `prodesk1` | `192.168.1.11` | Intel Core i5-9500T @ 2.20GHz | 6 | 6 | 15 GiB / 14 GiB |
| 2 | `prodesk3` | `192.168.1.13` | Intel Core i5-9500T @ 2.20GHz | 6 | 6 | 15 GiB / 14 GiB |
| 3 | `thinkpad1` | `192.168.1.14` | Intel Core i5-8265U @ 1.60GHz | 8 | 4 | 15 GiB / 14 GiB |

*(Measurements show both `prodesk1` and `prodesk3` have 15 GiB / 16 GB RAM, while `prodesk2` has 7.6 GiB / 8 GB.)*

---

## 2. Commands Executed (from `/shared/pipe1f1b`)

### SmolVLM smoke verification (1 warmup, 1 measured step — excluded from ranking)

```bash
bash launch_cluster_4node.sh --mode profile --model scienceqa_smolvlm \
  --layer-counts 7 9 8 6 --profile-warmup-steps 1 --profile-steps 1 \
  --data-dir /shared/data --run-id profile-smolvlm-smoke

/shared/venv/bin/python3 -m benchmark.compare_profiles results/profile-smolvlm-smoke
```

### SmolVLM measured runs (2 warmup, 10 measured steps = 320 examples/run; 3 reps each)

```bash
# Baseline [7, 9, 8, 6]: profile-smolvlm-baseline, -r2, -r3
bash launch_cluster_4node.sh --mode profile --model scienceqa_smolvlm \
  --layer-counts 7 9 8 6 --profile-warmup-steps 2 --profile-steps 10 \
  --data-dir /shared/data --run-id <RUN_ID>

# Candidate [6, 10, 8, 6]: profile-smolvlm-candidate, -r2, -r3
bash launch_cluster_4node.sh --mode profile --model scienceqa_smolvlm \
  --layer-counts 6 10 8 6 --profile-warmup-steps 2 --profile-steps 10 \
  --data-dir /shared/data --run-id <RUN_ID>

# Follow-up suggested split [5, 11, 8, 6]: profile-smolvlm-5-11-8-6, -r2, -r3
bash launch_cluster_4node.sh --mode profile --model scienceqa_smolvlm \
  --layer-counts 5 11 8 6 --profile-warmup-steps 2 --profile-steps 10 \
  --data-dir /shared/data --run-id <RUN_ID>

/shared/venv/bin/python3 -m benchmark.compare_profiles \
  results/profile-smolvlm-baseline \
  results/profile-smolvlm-baseline-r2 \
  results/profile-smolvlm-baseline-r3 \
  results/profile-smolvlm-candidate \
  results/profile-smolvlm-candidate-r2 \
  results/profile-smolvlm-candidate-r3 \
  results/profile-smolvlm-5-11-8-6 \
  results/profile-smolvlm-5-11-8-6-r2 \
  results/profile-smolvlm-5-11-8-6-r3
```

### MobileNetV2 follow-up (2 warmup, 10 measured steps = 320 examples/run; 3 reps each)

```bash
# Baseline [5, 5, 5, 4]: profile-mobilenet-baseline, -r2, -r3
bash launch_cluster_4node.sh --mode profile --model malaria_mobilenet \
  --layer-counts 5 5 5 4 --profile-warmup-steps 2 --profile-steps 10 \
  --data-dir /shared/data --run-id <RUN_ID>

# Candidate [4, 6, 5, 4]: profile-mobilenet-candidate, -r2, -r3
bash launch_cluster_4node.sh --mode profile --model malaria_mobilenet \
  --layer-counts 4 6 5 4 --profile-warmup-steps 2 --profile-steps 10 \
  --data-dir /shared/data --run-id <RUN_ID>

/shared/venv/bin/python3 -m benchmark.compare_profiles \
  results/profile-mobilenet-baseline \
  results/profile-mobilenet-baseline-r2 \
  results/profile-mobilenet-baseline-r3 \
  results/profile-mobilenet-candidate \
  results/profile-mobilenet-candidate-r2 \
  results/profile-mobilenet-candidate-r3
```

---

## 3. Throughput Comparison

### SmolVLM-256M (`scienceqa_smolvlm`, 2 warmup + 10 measured steps)

| Configuration | Split | Individual Runs (`examples/s`) | Mean ± SD | Median | Mean Elapsed | vs. Baseline (Mean / Median) |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| Baseline | `[7, 9, 8, 6]` | `9.110`, `9.147`, `9.143` | **9.133 ± 0.020** | **9.143** | 35.036 s | — |
| Candidate | `[6, 10, 8, 6]` | `9.052`, `9.710`, `9.473` | **9.412 ± 0.333** | **9.473** | 34.029 s | **+3.0% / +3.6%** |
| Follow-up | `[5, 11, 8, 6]` | `9.466`, `9.666`, `9.583` | **9.572 ± 0.100** | **9.583** | 33.434 s | **+4.8% / +4.8%** |

*(Smoke verification `profile-smolvlm-smoke` with 1 warmup + 1 measured step recorded `9.014 examples/s`, excluded from ranking.)*

### MobileNetV2 Follow-up (`malaria_mobilenet`, 2 warmup + 10 measured steps)

| Configuration | Split | Individual Runs (`examples/s`) | Mean ± SD | Median | Mean Elapsed | vs. Baseline (Mean / Median) |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| Baseline | `[5, 5, 5, 4]` | `134.101`, `130.478`, `130.334` | **131.638 ± 2.135** | **130.478** | 2.431 s | — |
| Candidate | `[4, 6, 5, 4]` | `133.672`, `130.039`, `135.891` | **133.201 ± 2.954** | **133.672** | 2.403 s | **+1.2% / +2.4%** (within noise) |

---

## 4. Per-Stage Timing, Transfer, and Memory Breakdown (Means Over 3 Runs)

### SmolVLM-256M (totals over 10 measured steps = 80 microbatches)

| Split | Stage (Host) | Layers | Fwd (s) | Bwd (s) | Opt (s) | Compute (s) | Prep (s) | Send (s) | Recv Wait (s) | Deser (s) | Tx / Rx (MiB) | Peak RSS (MB) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `[7, 9, 8, 6]` | 0 (`prodesk2`) | 7 | 15.541 | 13.583 | 3.036 | **32.160** | 0.046 | 0.0301 | 2.770 | 0.0085 | 45.00 / 45.00 | 3110.6 |
| | 1 (`prodesk1`) | 9 | 7.650 | 10.453 | 0.863 | 18.965 | 0.000 | 0.0638 | 15.519 | 0.0207 | 90.01 / 90.00 | 2028.7 |
| | 2 (`prodesk3`) | 8 | 6.186 | 9.530 | 0.858 | 16.574 | 0.000 | 0.0621 | 17.771 | 0.0205 | 90.01 / 90.00 | 1834.7 |
| | 3 (`thinkpad1`) | 6 | 5.866 | 9.532 | 0.577 | 15.975 | 0.003 | 0.0185 | 18.238 | 0.0116 | 45.00 / 45.00 | 1831.1 |
| `[6, 10, 8, 6]` | 0 (`prodesk2`) | 6 | 14.842 | 12.750 | 2.924 | **30.516** | 0.038 | 0.0323 | 3.414 | 0.0108 | 45.00 / 45.00 | 3018.9 |
| | 1 (`prodesk1`) | 10 | 7.411 | 11.378 | 0.920 | 19.708 | 0.000 | 0.0631 | 13.848 | 0.0191 | 90.01 / 90.00 | 2114.0 |
| | 2 (`prodesk3`) | 8 | 6.067 | 9.619 | 0.850 | 16.536 | 0.000 | 0.0630 | 16.861 | 0.0194 | 90.01 / 90.00 | 1837.5 |
| | 3 (`thinkpad1`) | 6 | 5.668 | 9.498 | 0.582 | 15.748 | 0.001 | 0.0183 | 17.521 | 0.0116 | 45.00 / 45.00 | 1830.9 |
| `[5, 11, 8, 6]` | 0 (`prodesk2`) | 5 | 14.394 | 12.090 | 2.791 | **29.274** | 0.038 | 0.0311 | 4.065 | 0.0111 | 45.00 / 45.00 | 2921.3 |
| | 1 (`prodesk1`) | 11 | 7.470 | 12.200 | 1.044 | 20.715 | 0.000 | 0.0568 | 12.246 | 0.0173 | 90.01 / 90.00 | 2200.4 |
| | 2 (`prodesk3`) | 8 | 5.989 | 9.684 | 0.863 | 16.536 | 0.000 | 0.0649 | 16.235 | 0.0200 | 90.01 / 90.00 | 1833.0 |
| | 3 (`thinkpad1`) | 6 | 5.674 | 9.458 | 0.582 | 15.715 | 0.003 | 0.0183 | 16.878 | 0.0116 | 45.00 / 45.00 | 1830.8 |

### MobileNetV2 (totals over 10 measured steps = 80 microbatches)

| Split | Stage (Host) | Blocks | Fwd (s) | Bwd (s) | Opt (s) | Compute (s) | Prep (s) | Send (s) | Recv Wait (s) | Deser (s) | Tx / Rx (MiB) | Peak RSS (MB) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `[5, 5, 5, 4]` | 0 (`prodesk2`) | 5 | 1.151 | 1.131 | 0.008 | **2.290** | 0.040 | 0.0185 | 0.057 | 0.0045 | 10.00 / 10.00 | 1866.9 |
| | 1 (`prodesk1`) | 5 | 0.402 | 0.433 | 0.013 | 0.848 | 0.000 | 0.0242 | 1.519 | 0.0091 | 15.01 / 15.00 | 393.2 |
| | 2 (`prodesk3`) | 5 | 0.435 | 0.505 | 0.020 | 0.959 | 0.000 | 0.0246 | 1.401 | 0.0082 | 8.13 / 8.12 | 376.0 |
| | 3 (`thinkpad1`) | 4 | 0.381 | 0.498 | 0.036 | 0.915 | 0.000 | 0.0090 | 1.464 | 0.0052 | 3.13 / 3.12 | 370.5 |
| `[4, 6, 5, 4]` | 0 (`prodesk2`) | 4 | 1.035 | 1.037 | 0.007 | **2.079** | 0.039 | 0.0305 | 0.232 | 0.0069 | **30.00 / 30.00** | 1843.8 |
| | 1 (`prodesk1`) | 6 | 0.506 | 0.609 | 0.017 | 1.133 | 0.000 | 0.0336 | 1.196 | 0.0104 | **35.01 / 35.00** | 420.9 |
| | 2 (`prodesk3`) | 5 | 0.432 | 0.505 | 0.020 | 0.956 | 0.000 | 0.0264 | 1.373 | 0.0089 | 8.13 / 8.12 | 376.0 |
| | 3 (`thinkpad1`) | 4 | 0.352 | 0.460 | 0.036 | 0.847 | 0.000 | 0.0085 | 1.505 | 0.0050 | 3.13 / 3.12 | 371.1 |

---

## 5. Interpretation, Bottleneck, and Limitations

- **Did the SmolVLM candidate improve throughput?**
  - **Yes, modestly — and moving a second layer improved it further and more consistently.** Moving from `[7, 9, 8, 6]` to `[6, 10, 8, 6]` improved mean throughput by **+3.0%** (`9.133 → 9.412 ex/s`) and median by **+3.6%** (`9.143 → 9.473 ex/s`), though the first repetition of `[6, 10, 8, 6]` experienced a transient slowdown (`9.052 ex/s`, where Stage 0/1 backward and Stage 0 `recv_wait_s` spiked). The follow-up split `[5, 11, 8, 6]` suggested by `benchmark.compare_profiles` achieved **+4.8%** mean and median speedup (`9.572 ± 0.100 ex/s`, median `9.583`), with all 3 repetitions (`9.466–9.666`) cleanly above all 3 baseline repetitions (`9.110–9.147`).
- **Which stage remains the bottleneck?**
  - **Stage 0 (`prodesk2`) remains the dominant compute bottleneck** across all tested splits on both models:
    - On SmolVLM `[5, 11, 8, 6]`, Stage 0 compute is still **29.27 s** vs. **20.72 s** (Stage 1), **16.54 s** (Stage 2), and **15.72 s** (Stage 3) because Stage 0 bears the fixed overhead of the frozen SigLIP vision encoder, connector, token embeddings, and Adam updates on the `49,152 × 576` embedding table (`optimizer_s ≈ 2.8–3.0 s` vs. `0.6–1.0 s` on worker stages). `compare_profiles` next suggests `[4, 12, 8, 6]`.
    - As layers move off Stage 0 on SmolVLM, Stage 0's `recv_wait_s` increases (`2.77 s → 3.41 s → 4.07 s`) even though transfer volume stays fixed at `45.00 MiB/link/direction` and send/deserialization stay negligible (`<0.07 s`). In synchronous 1F1B (p=4, M=8), shortening Stage 0's warmup forwards while lengthening Stage 1's forward+backward widens the per-step warmup/drain wait at Stage 0, partially offsetting Stage 0's compute reduction.
    - On MobileNetV2, Stage 0 compute dropped from `2.290 s` to `2.079 s` (`[5, 5, 5, 4] → [4, 6, 5, 4]`), still `1.8×` heavier than Stage 1 (`1.133 s`), **but moving block 4 across a spatial downsampling boundary tripled Stage 0↔1 transfer volume** (`10.00 → 30.00 MiB`), raising Stage 0 `recv_wait_s` (`0.057 → 0.232 s`) and keeping net throughput gain small (`131.64 → 133.20 ex/s`, overlapping across repetitions).
- **Failures, resolutions, and caveats**:
  - Preflight resolved two environment issues: `/shared` NFS mount on `prodesk3` and `thinkpad1` (mounted by user) and updating `/shared/pipe1f1b` from `main` (`b87501b`) to `pranav-optimizations` (`1fd4137`).
  - No execution failures occurred during any profiling run; every run directory contains exactly four valid `profile_stage{0..3}.json` reports and zero checkpoints or eval artifacts.
  - Short profile throughput includes Stage 0's final completion-handshake overhead, peak RSS is process-lifetime peak (including model/data load), and short throughput improvements do not establish convergence, accuracy, or full-epoch speedups (full training requires separate approval).

---

## 6. Report Paths on Cluster (`/shared/pipe1f1b/results/`)

Each directory below contains `profile_stage0.json`, `profile_stage1.json`, `profile_stage2.json`, and `profile_stage3.json`:

- `/shared/pipe1f1b/results/profile-smolvlm-smoke/` *(1w+1m smoke test, excluded from ranking)*
- `/shared/pipe1f1b/results/profile-smolvlm-baseline/`
- `/shared/pipe1f1b/results/profile-smolvlm-baseline-r2/`
- `/shared/pipe1f1b/results/profile-smolvlm-baseline-r3/`
- `/shared/pipe1f1b/results/profile-smolvlm-candidate/`
- `/shared/pipe1f1b/results/profile-smolvlm-candidate-r2/`
- `/shared/pipe1f1b/results/profile-smolvlm-candidate-r3/`
- `/shared/pipe1f1b/results/profile-smolvlm-5-11-8-6/`
- `/shared/pipe1f1b/results/profile-smolvlm-5-11-8-6-r2/`
- `/shared/pipe1f1b/results/profile-smolvlm-5-11-8-6-r3/`
- `/shared/pipe1f1b/results/profile-mobilenet-baseline/`
- `/shared/pipe1f1b/results/profile-mobilenet-baseline-r2/`
- `/shared/pipe1f1b/results/profile-mobilenet-baseline-r3/`
- `/shared/pipe1f1b/results/profile-mobilenet-candidate/`
- `/shared/pipe1f1b/results/profile-mobilenet-candidate-r2/`
- `/shared/pipe1f1b/results/profile-mobilenet-candidate-r3/`
