# Benchmark comparison (target val acc = 0.9)

| Platform | Hardware | s/epoch | train img/s | time to target (s) | best val acc | test acc | lat p50 (ms) | lat p95 (ms) | infer img/s (b=32) |
|---|---|---|---|---|---|---|---|---|---|
| hpc-cpu | Intel(R) Xeon(R) Gold 6154 CPU @ 3.00GHz (8 threads) | 662.8 | 13.1 | not reached | 0.6021 | 0.5967 | 101.32 | 106.07 | 28.6 |
| hpc-cuda | NVIDIA GeForce GTX 1080 Ti | 103.6 | 84.1 | not reached | 0.6118 | 0.5774 | 32.59 | 33.31 | 198.3 |

## Speedup vs `hpc-cpu` (>1 means faster than the engine)

| Platform | training throughput | time to target | latency p50 | inference b=1 | b=8 | b=32 |
|---|---|---|---|---|---|---|
| hpc-cuda | 6.4x | n/a | 3.1x | 3.1x | 7.1x | 6.9x |
