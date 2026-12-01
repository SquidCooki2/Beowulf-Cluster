# Four-node CPU training profiler handoff

## Task for agy

Read this document and `.agent/CONTRIBUTING.md`, inspect the implementation, then
verify and run the short profiling experiment below on the Ubuntu Server cluster.
The user has authorized smoke tests and short profiles. Obtain approval before
launching full training jobs. Preserve existing edits and benchmark results.
Diagnose recoverable failures and continue the short experiment when possible.

## Research goal

This capstone project investigates whether measured CPU training times can guide
layer splits that improve throughput over the existing GFLOPS-based partitioner.
The presentation deadline makes short experiments the priority. The workloads are
SmolVLM-256M on ScienceQA and MobileNetV2 on malaria images. Begin with SmolVLM.

The engine already implements synchronous 1F1B microbatch pipeline training.
The experiment changes partition boundaries while holding batch settings fixed.
Keep eight microbatches of four, giving 32 examples per optimizer update.

Compare the recorded SmolVLM split `[7, 9, 8, 6]` with `[6, 10, 8, 6]`.
The candidate moves one decoder layer from stage 0 to stage 1. Stage 0 also runs
the vision encoder, connector, and token embeddings. Existing receive-wait logs
motivate investigating stage 0, but do not establish the cause of idle time.

## Repository and implementation

Repository is `https://github.com/SquidCooki2/Beowulf-Cluster`.
Use branch `pranav-optimizations` and shared checkout `/shared/pipe1f1b`.

Inspect these files before running anything:

- `run_stage.py` for profile mode and explicit split options.
- `engine/partitioner.py` for the existing GFLOPS allocator.
- `engine/scheduler.py` for the 1F1B scheduler and compute timers.
- `engine/runner.py` for short profiles, synchronization, and reports.
- `network/transceiver.py` for transfer counters and deserialization timing.
- `benchmark/compare_profiles.py` for compatibility checks and ranking.
- `launch_cluster_4node.sh`, `config_4node.json`, and `README.md`.
- `docs/hpc_setup_and_benchmarking.md` for dataset and model cache preparation.

The local Mac implementation added `--mode profile`, `--layer-counts`,
`--profile-warmup-steps` (default 2), and `--profile-steps` (default 10).
Profile mode performs real forward, backward, and optimizer work, then exits
without validation, test evaluation, or checkpoint writes. Explicit layer counts
also work in normal training and bypass synthetic matrix-multiplication allocation.
The default automatic partition behavior is retained for other invocations.

Each stage writes `profile_stage<N>.json`. Stage 0 measures end-to-end throughput
through a final handshake confirming all stages completed optimizer work.
The comparison command is `python3 -m benchmark.compare_profiles`.

At handoff creation, the profiler edits and this document are uncommitted in the
Mac checkout. They must be committed and pushed before the cluster can fetch them.
Verify the remote branch actually contains the implementation. If it does not,
report that the Mac changes must be published first.

An earlier implementation in a separate Codex cloud checkout was reverted.
Its commit `d532db5`, cloud path `/workspace/work/beowulf`, and reported successful
tests do not validate the Mac implementation. The Mac implementation passed
Python syntax checks, comparison tests with temporary JSON fixtures, and
`git diff --check`. Multiprocess training remains unverified because Mac Python
lacked PyTorch. Physical-cluster performance remains unmeasured.

## Preflight on the cluster

Start on head node `prodesk2`. Inspect `git status` before updating. For a clean
checkout, fetch and switch to `pranav-optimizations`, then fast-forward from its
remote branch. If local changes prevent this, preserve them and report the issue.
Record the exact Git commit used for all experiment runs.

The launcher currently describes this stage order:

| Stage | Host | IP |
| --- | --- | --- |
| 0 | prodesk2 | 192.168.1.12 |
| 1 | prodesk1 | 192.168.1.11 |
| 2 | prodesk3 | 192.168.1.13 |
| 3 | thinkpad1 | 192.168.1.14 |

Verify these addresses against the actual cluster. Confirm passwordless SSH,
shared repository access, available memory, and that no conflicting training job
is using these nodes or pipeline ports. Record actual CPU, RAM, and thread counts.
One ProDesk received a salvaged 8 GB stick; identify which node from measurements.

The launcher prefers `/shared/venv/bin/python3`, falling back to `python3`.
Use the same interpreter for checks and comparison. In the commands below,
`python3` means that selected interpreter. Confirm torch, torchvision, numpy,
zmq, transformers, and dataset dependencies are available on all four nodes.
Confirm `run_stage.py --help` exposes the profile options.

Check that `/shared/data/scienceqa_128.npz` and the pretrained model/tokenizer
cache are prepared. The launcher sets `HF_HOME=/shared/hf_cache` and
`TORCH_HOME=/shared/torch_cache`; workers use offline Hugging Face access.
Use existing caches. If data or weights are absent, prepare them using the repo's
loaders and guide before launching concurrent stages. Keep any downloads out of
measured time. Resolve environment issues before beginning the experiment.

Verify `config_4node.json` has `micro_batch_size=4`, `num_microbatches=8`,
`batch_size=32`, and the intended learning rate (currently 0.0001).
Keep dataset contents, seeds, CPU thread settings, software, and initial weights
consistent across compared runs. Use pretrained initialization for the real-data
experiment. Avoid overlapping experiment runs. Use fresh run IDs so older reports
cannot make a partial run appear complete.

## First verify four-process execution

From `/shared/pipe1f1b`, run a minimal profile with existing data and caches:

```bash
bash launch_cluster_4node.sh --mode profile --model scienceqa_smolvlm \
  --layer-counts 7 9 8 6 --profile-warmup-steps 1 --profile-steps 1 \
  --data-dir /shared/data --run-id profile-smolvlm-smoke

ls results/profile-smolvlm-smoke/profile_stage*.json
python3 -m benchmark.compare_profiles results/profile-smolvlm-smoke
```

Confirm all four stage processes finish successfully, exactly four reports exist
(stages 0 through 3), and comparison accepts them. Inspect each report for the
intended split, matching training settings, finite timing values, transfer bytes,
and peak memory. Confirm no weights or evaluation results were written.
Smoke output verifies execution and report generation; exclude it from ranking
the measured baseline and candidate because its step counts differ.

If execution fails or hangs, inspect all stage logs and running processes,
identify the earliest failure, and clean up only processes belonging to this run
before retrying. Document errors and any code changes. Never fabricate reports.

## Measure baseline and candidate

Run the following sequentially after the smoke test succeeds:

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

Repeat each configuration at least three times if time permits, with fresh IDs
such as `profile-smolvlm-baseline-r2` and `profile-smolvlm-candidate-r2`.
Keep the commit and environment fixed across repetitions. Report individual
throughputs and variability. Test an additional suggested split only after the
initial comparison is complete and time permits another short profile.

## MobileNetV2 follow-up

The same workflow supports `--model malaria_mobilenet` with the malaria dataset.
Its partition counts must sum to 19, with at least one block per stage. Begin with
`--layer-counts 5 5 5 4`, use separate run IDs, and inspect the compute timings
before choosing an adjacent-layer candidate. SmolVLM counts sum to 30.
Compare runs within the same model. Keep the eight-by-four batch settings fixed.
Moving MobileNet boundaries can change activation sizes and communication costs.

## Interpret measurements and deliver results

Report measured stage forward, backward, optimizer, preprocessing,
serialization-plus-send, receive-wait, and deserialization times, along with
transfer bytes and peak RSS. Receive wait includes time waiting for another stage
to compute. Peak RSS is the process lifetime peak, including initialization and
data loading. Stage 0 throughput includes final completion-handshake overhead.

The suggested adjacent-layer move is a heuristic based on measured stage compute
totals. Validate it with another run. A short throughput gain does not establish
accuracy, convergence, or a full-epoch speedup. Full training requires separate
approval and evaluation. Keep existing results intact and report only observed
measurements.

When finished, provide the commit, environment and node details, exact commands,
run IDs, paths to the four reports for each run, throughput comparison, timing
breakdown, and any failures or limitations. Explain whether the candidate improved
measured throughput and which stage remains the likely bottleneck. Keep new code
edits local for review and summarize them separately from measured output.
