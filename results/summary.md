# Benchmark comparison (target val acc = 0.95)

| Platform | Hardware | s/epoch | train img/s | time to target (s) | best val acc | test acc | lat p50 (ms) | lat p95 (ms) | infer img/s (b=32) |
|---|---|---|---|---|---|---|---|---|---|
| engine | 3 nodes (Intel(R) Core(TM) i5-9500T CPU @ 2.20GHz) | 208.0 | 113.2 | 211 | 0.9724 | 0.9608 | 9.82 | 10.96 | 205.7 |
| engine | 4 nodes (Intel(R) Core(TM) i5-8265U CPU @ 1.60GHz, Intel(R) Core(TM) i5-9500T CPU @ 2.20GHz) | 178.8 | 131.8 | 180 | 0.9699 | 0.9695 | 10.74 | 11.62 | 231.7 |
| engine | 4 nodes (Intel(R) Core(TM) i5-8265U CPU @ 1.60GHz, Intel(R) Core(TM) i5-9500T CPU @ 2.20GHz) | 179.7 | 131.2 | 180 | 0.9644 | 0.9684 | n/a | n/a | n/a |
| engine | 3 nodes (Intel(R) Core(TM) i5-9500T CPU @ 2.20GHz) | 1142.2 | 7.6 | not reached | 0.6031 | 0.5803 | 282.73 | 340.93 | 15.9 |
| engine | 4 nodes (Intel(R) Core(TM) i5-8265U CPU @ 1.60GHz, Intel(R) Core(TM) i5-9500T CPU @ 2.20GHz) | 933.3 | 9.4 | not reached | 0.6031 | 0.5803 | 280.04 | 338.97 | 17.8 |
| engine | 4 nodes (Intel(R) Core(TM) i5-8265U CPU @ 1.60GHz, Intel(R) Core(TM) i5-9500T CPU @ 2.20GHz) | 1023.9 | 8.5 | not reached | 0.3746 | 0.3540 | n/a | n/a | n/a |
| hpc-cpu | Intel(R) Xeon(R) Gold 6154 CPU @ 3.00GHz (8 threads) | 139.4 | 166.1 | 138 | 0.9742 | 0.9688 | 9.88 | 9.93 | 508.6 |
| hpc-cuda | NVIDIA GeForce GTX 1080 Ti | 26.7 | 873.6 | 26 | 0.9728 | 0.9499 | 8.48 | 8.52 | 1444.7 |

## Speedup vs `engine` (>1 means faster than the engine)

| Platform | training throughput | time to target | latency p50 | inference b=1 | b=8 | b=32 |
|---|---|---|---|---|---|---|
| engine | 13.2x | n/a | n/a | n/a | n/a | n/a |
| engine | 15.4x | n/a | n/a | n/a | n/a | n/a |
| engine | 15.3x | n/a | n/a | n/a | n/a | n/a |
| engine | 0.9x | n/a | n/a | n/a | n/a | n/a |
| engine | 1.1x | n/a | n/a | n/a | n/a | n/a |
| hpc-cpu | 19.4x | n/a | n/a | n/a | n/a | n/a |
| hpc-cuda | 102.2x | n/a | n/a | n/a | n/a | n/a |
