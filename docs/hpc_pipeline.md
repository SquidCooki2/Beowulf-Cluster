# CPU pipeline on Slurm

This workflow runs one existing ZeroMQ/1F1B stage per physical CPU node, using Slurm without MPI. Both registered models are supported. Submit from the repository root on shared storage.

## Prepare once

Check your site's CPU partition, allocation limits, and environment modules. The job intentionally has no partition directive. Set `CONDA_MODULE` (default `anaconda3`) and `CONDA_ENV` (default `beowulf`), or use `SKIP_ENV_SETUP=1` with an already activated environment exported to workers.

Install the repository requirements into that environment. Prepare the packed dataset and pretrained model caches using the existing HPC setup guide. All nodes must see the same repository, environment, dataset, and caches. Compute jobs use offline HuggingFace access; MobileNet weights must already exist in `TORCH_HOME` to avoid a download attempt.

```bash
mkdir -p data .torch_cache .hf_cache
# Substitute your actual CPU partition for CPU_PARTITION below.
MODE=synthetic sbatch --partition=CPU_PARTITION --time=00:10:00 hpc/pipeline_cpu.slurm --no-pretrained
MODE=synthetic sbatch --partition=CPU_PARTITION --nodes=4 --time=00:10:00 hpc/pipeline_cpu.slurm --no-pretrained
EPOCHS=1 sbatch --partition=CPU_PARTITION --time=00:30:00 hpc/pipeline_cpu.slurm --limit 256
```

Synthetic malaria runs need no pretrained weights. ScienceQA can require cached architecture/tokenizer resources even with `--no-pretrained`; prepare its cache first.

## Training

```bash
sbatch --partition=CPU_PARTITION hpc/pipeline_cpu.slurm
sbatch --partition=CPU_PARTITION --nodes=4 hpc/pipeline_cpu.slurm
MODEL=scienceqa_smolvlm sbatch --partition=CPU_PARTITION --nodes=3 hpc/pipeline_cpu.slurm
```

Defaults: 3 nodes, 8 cores/task, 32 GB/node, 24 hours, malaria, 10 epochs, seed 0, batch 32 (8 micro-batches of 4), Adam learning rate 1e-4. Override resources with `sbatch` flags. Request exclusive nodes with `--exclusive` when permitted to reduce interference; record the allocation policy when reporting results.

Environment options: `MODEL`, `MODE` (`train`, `synthetic`, `profile`), `EPOCHS`, `SEED`, `RUN_ID`, `DATA_DIR`, `RESULTS_DIR`, `TORCH_HOME`, `HF_HOME`, `CONDA_MODULE`, `CONDA_ENV`, `SKIP_ENV_SETUP`. Script arguments: `--limit N`, `--no-pretrained`. Train mode automatically runs inference with its saved partition and weights. Existing run directories are rejected.

Results default to `results/hpc-cpu-pipeline-<N>node-<model>-<jobid>/`. The directory contains generated configuration, launch manifest, per-node preflight records, per-stage logs and metrics, and weights. The batch log is `slurm-pipeline_cpu-<jobid>.out` in the submission directory.

## Validation and comparison

Confirm 3 or 4 distinct hostnames in preflight records and successful Slurm completion. Training must produce one training JSON and checkpoint per stage; inference must produce one inference JSON per stage. Inspect saved `weights/partition.json` for the actual adaptive split. A nonzero task exit terminates peers; unreachable sockets can wait until the job time limit, so use short smoke allocations first. Compute hostnames must resolve to mutually reachable TCP interfaces; ports 5550–5553 and 5560–5563 must be available. Concurrent jobs on shared nodes can collide on those ports; use exclusive allocation where possible.

For cluster failure validation, run a short test with a deliberately invalid worker dependency/path and confirm the job fails without proceeding to training. Actual network and rank placement validation requires the cluster.

Compare like node counts and models in separate result directories using `python -m benchmark.compare --results-dir <comparison-directory> --baseline <Beowulf-platform-label>`. Keep exactly one baseline per report because the existing tool selects one matching baseline. Repeat each configuration at least three times and summarize spread separately; the tool does not aggregate repetitions.

Keep datasets, initialization, seed schedules, optimizer and micro-batch recipe matched. Both platforms use adaptive FLOPS partitioning, so actual layer boundaries can differ. Report those boundaries, CPU models, core allocations and network differences. Single-node HPC jobs remain available as supplementary baselines.
