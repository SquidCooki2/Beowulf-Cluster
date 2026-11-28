# Agent Contribution Guidelines

Instructions for AI coding agents working in the `Beowulf-Cluster` repository.

---

## 1. Repository Architecture & Ownership

| Directory / File | Purpose |
| :--- | :--- |
| `engine/` | `HeteroPartitioner` (`partitioner.py`), `Pipeline1F1BScheduler` (`scheduler.py`), `runner.py`, `inference.py` |
| `network/` | `TensorTransceiver` (`transceiver.py`) — ZeroMQ `PUSH`/`PULL` transport & byte/wait instrumentation |
| `models/` | `registry.py` (`ModelSpec`), `stage_utils.py`, `malaria_mobilenet.py`, `scienceqa_smolvlm.py` |
| `data/` | Fixed, seeded dataset loaders (`malaria.py`, `scienceqa.py`) |
| `benchmark/` | `metrics.py`, `infer_local.py`, `launch_local.py`, `compare.py` |
| `hpc/` | UNC Charlotte Slurm scripts (`benchmark_cpu.slurm`, `benchmark_gpu.slurm`, `run_benchmark.sh`) |
| `paper/` | IEEE conference paper (`main.tex`, `references.bib`, `README.md`) |
| `run_stage.py` | Main per-node stage daemon (`--mode synthetic|train|infer`) |
| `launch_cluster.sh` | SSH bootstrap launching worker stages `N-1 -> 1` then Stage `0` |

---

## 2. Engineering Rules

1. **Preserve Experimental Fairness**:
   - All platforms (`engine`, `hpc-cpu`, `hpc-cuda`) must share the exact same model definitions (`models/registry.py`), dataset splits/seeds (`data/`), and training recipe (`batch_size=32`, `lr=1e-4`).
   - Never alter `FrozenBatchNorm2d` in `malaria_mobilenet.py` without accounting for `micro_batch_size=4` instability.
2. **Keep `TensorTransceiver` Instrumentation Intact**:
   - Preserve `recv_wait_s`, `send_s`, `bytes_sent`, and `bytes_recv` counters.
   - `gather_cluster_gflops()` must reset transceiver counters after startup handshake so calibration time is excluded from epoch metrics.
3. **Zero Fabricated Metrics in `paper/` or `results/`**:
   - Never estimate, interpolate, or invent benchmark numbers, hardware specs, or timings.
   - Only insert values directly observed in `results/**/*.json`, `benchmark/compare.py` output, or user-provided hardware sheets. Leave `\gap{ID: description}` for anything unmeasured.
4. **Do Not Commit Heavy Artifacts**:
   - Keep `data/`, `output/`, `.torch_cache/`, and compiled PDFs out of Git commits (respect `.gitignore`).
5. **Security & Cluster Hygiene**:
   - Do not expose ZeroMQ ports (`5550–5564`) or NFS `/shared` beyond `10.0.0.0/24`.
   - Use `json` + contiguous NumPy byte buffers for tensor serialization—never `pickle`.

---

## 3. Verification Before Finishing

- **Local Smoke Test** (all stages on one machine):
  ```bash
  python -m benchmark.launch_local --mode synthetic
  ```
- **Benchmark Aggregation**:
  ```bash
  python -m benchmark.compare --results-dir results --target-acc 0.95
  ```
- **Paper Gap Audit** (PowerShell):
  ```powershell
  Select-String -Path paper\main.tex -Pattern '\\gap\{[^}]+\}' -AllMatches | ForEach-Object { $_.Matches.Value } | Sort-Object -Unique
  ```
