# Beowulf-Cluster Agent Backlog

Tracks remaining engineering tasks, benchmark runs, and paper deliverables. Update status (`[ ]` -> `[x]`) as work lands.

---

## P0 — Remaining Benchmark & Cluster Runs (Paper Blockers)

- [ ] **HPC Baselines for `scienceqa_smolvlm`**
  - Run `MODEL=scienceqa_smolvlm sbatch hpc/benchmark_cpu.slurm`
  - Run `MODEL=scienceqa_smolvlm sbatch hpc/benchmark_gpu.slurm`
  - Sync `results/hpc-cpu-scienceqa_smolvlm-*` and `results/hpc-cuda-scienceqa_smolvlm-*`
- [ ] **4-Node Heterogeneous ("Ramshackle") Cluster Runs** (`3x HP ProDesk 400 G5` + `1x Lenovo ThinkPad i5-8265U`)
  - [ ] `malaria_mobilenet` train + infer with `--partition flops`
  - [ ] `malaria_mobilenet` train (or epoch) with `--partition static` (ablation for Table II / Table V)
  - [ ] `scienceqa_smolvlm` train + infer with `--partition flops`
  - [ ] `scienceqa_smolvlm` train (or epoch) with `--partition static` (ablation for Table II / Table V)
- [ ] **Physical Hardware, Power & E-Waste Measurements**
  - [ ] Record `lscpu` core/thread count for the Lenovo ThinkPad (`HW-7`)
  - [ ] Record HPC node RAM sizes (`HW-13`, `HW-18`) from Slurm job logs
  - [ ] Measure wall power (Watts) under load for ProDesks, ThinkPad, and HPC nodes (`ENG-1`..`ENG-4`)
  - [ ] Weigh repurposed chassis for e-waste diverted (`EW-1`..`EW-3`) and record estimated refurb cost (`HW-5`, `HW-10`)

---

## P1 — Paper Completion (`paper/`)

- [ ] **Populate Remaining `\gap{...}` Markers in `paper/main.tex`**
  - Tables I–V (`PART-4..9`, `TR-7..12`, `TR-31..48`, `INF-6..10`, `INF-26..40`, `COM-4..9`, `ENG-*`, `EW-*`)
  - Abstract (`ABS-1..4`), Conclusion (`CONC-1`), and Author/Affiliation block
- [ ] **Generate Figures (`paper/figures/`)**
  - [ ] `fig1_topology` — `10.0.0.0/24` cluster topology (3 ProDesks + ThinkPad + Ansible + NFS) & 1F1B timeline
  - [ ] `fig2_flops_partition` — Measured GFLOPS vs. allocated layers (static vs. FLOPS-weighted)
  - [ ] `fig3_convergence` — Validation accuracy & training loss vs. wall-clock time
  - [ ] `fig4_speedup` — Normalized throughput speedup from `benchmark/compare.py`
  - [ ] `fig5_breakdown` — Per-stage time breakdown (compute vs. `send_s` vs. `recv_wait_s`)
  - [ ] `fig6_memory_energy` — Per-stage `peak_rss_mb` ($O(p)$ bound) & Wh/epoch comparison
- [ ] **Compile & Proofread** in Overleaf / `pdflatex` + `bibtex` (target: 6–8 pages `IEEEtran`)

---

## P2 — Infrastructure & Engineering Improvements

- [ ] **Ansible Playbooks**: Add `ansible/` inventory and playbooks for idempotent node provisioning (OS updates, `ufw` `10.0.0.0/24` rules, `ed25519` SSH, NFS `/shared`, CPU PyTorch + `requirements.txt`).
- [ ] **Activation Compression**: Support optional `bfloat16` / `float16` or INT8 quantization in `network/transceiver.py` to cut Gigabit Ethernet payload size on transformer stages.
- [ ] **Mid-Epoch Checkpointing**: Periodically persist stage weights and optimizer state to `/shared` for fault tolerance on aging hardware.
- [ ] **Dynamic Re-Calibration**: Periodic GFLOPS re-profiling in `engine/partitioner.py` to handle thermal throttling on laptops.
