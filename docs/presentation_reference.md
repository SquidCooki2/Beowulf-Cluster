# Beowulf Cluster Project Work and Presentation Reference

Prepared for Pranav Aditya Sadhu and the Beowulf Cluster presentation team. Status as of November 30, 2026.

The project demonstrates distributed deep learning on repurposed desktop computers and compares that system with university HPC CPU and GPU resources. Completed experiments cover malaria classification with MobileNetV2 and multimodal ScienceQA classification with an adapted SmolVLM model. The GPU delivered the highest training and batch 32 inference throughput in both workloads; the three-node Beowulf cluster successfully completed both workloads.

# Project purpose

A Beowulf cluster combines commodity computers into a system that performs parallel computation. This project explores whether existing desktop hardware can support distributed neural network training and inference, and what performance tradeoffs arise compared with HPC resources.

The practical contribution is a working experimental system with model partitioning, communication between nodes, training and inference workflows, and saved measurements. Reusing hardware is a project motivation. Cost savings, energy efficiency, and e-waste reduction require separate measurements before being presented as quantified outcomes.

# Your contributions and the team context

The presentation can describe your contribution as HPC experiment execution, benchmark collection, operational troubleshooting, and documentation. The conversation records the Slurm workflow and result verification, while the repository records your hardware documentation and HPC results commits.

| Contribution | Concrete work | Evidence |
|---|---|---|
| Hardware documentation | Updated the cluster description after the two Lenovo nodes failed, recorded the remaining ProDesk nodes and RAM reuse, and documented the planned laptop addition | Commit da0b95e |
| HPC access documentation | Updated HPC login documentation | Commit da0b95e |
| Malaria HPC results | Preserved CPU and GPU training and inference results for the MobileNetV2 workload | Commit a2e0cc2 and jobs 26226 and 26225 |
| SmolVLM HPC benchmarking | Used the existing Slurm workflow to run matching CPU and GPU experiments, with separate checkpoints and result folders | Jobs 26392 and 26393 |
| Environment troubleshooting | Worked through a Transformers and PyTorch compatibility mismatch using project-local dependencies, then prepared data and validated a model forward pass | Benchmark preparation workflow in this conversation |
| Experiment automation | Used a dependent Slurm job to generate the report after both benchmarks succeeded | Job 26394 |
| Verification and version control | Checked job completion and exit codes, reviewed results, excluded downloaded caches locally, and committed and pushed the result files | Commit 3b9c725 on docs/four-node-cluster |

Suggested wording for your contribution slide:

“I focused on evaluating our system against HPC baselines. I ran CPU and GPU benchmarks for malaria MobileNetV2 and ScienceQA SmolVLM, verified successful completion, and organized the measurements for comparison with our distributed cluster. I also updated the hardware documentation and preserved the results in version control.”

The implementation is a team effort. Repository history attributes the initial engine and HPC scripts to SquidCooki2, SmolVLM support and FLOPS partitioning to Zahi Shaikh, and the committed three-node engine results to achakka. Confirm individual ownership with teammates before assigning implementation credit in the final slides.

# Hardware evolution and measured systems

The original design used five computers: two Lenovo ThinkCentre M900s and three HP ProDesk 400 G5s. Both Lenovo systems failed and were removed from service. One salvaged 8 GB RAM stick was added successfully to a ProDesk.

The completed distributed benchmarks use three HP ProDesk nodes. A laptop is planned as a fourth node to introduce another hardware platform; its specifications and integration are pending. Present the measured system as three nodes, and the four-node system as planned work.

| System | Recorded hardware | Resources used in the experiments |
|---|---|---|
| Beowulf engine | Three HP ProDesk 400 G5 systems with Intel Core i5-9500T CPUs at 2.20 GHz | Three CPU stages; metadata records six PyTorch threads on the head node |
| HPC CPU | gal-c1, Intel Xeon Gold 6154 at 3.00 GHz | Eight CPU threads and 32 GB requested memory on one node |
| HPC GPU | gal-gpu5, NVIDIA GeForce GTX 1080 Ti; host CPU Xeon Silver 4112 at 2.60 GHz | One GPU, eight CPU threads, and 32 GB requested host memory |

The scheduler reports 36 CPU cores and 384,197 MB configured memory for gal-c1, and eight CPU cores, 191,559 MB configured host memory, and eight GTX 1080 Ti GPUs for gal-gpu5. Those are node totals. Each benchmark used only its requested allocation, including one GPU rather than all eight.

# How the distributed engine works

The engine uses pipeline model parallelism: each node owns a portion of the model. Activations move forward between stages, and gradients move backward during training. This differs from data parallelism, where each worker holds a full model replica.

A batch of 32 examples is divided into eight microbatches of four examples. The 1F1B scheduler fills the pipeline, alternates forward and backward work, then drains the remaining backward work. Gradients accumulate across microbatches before an optimizer update.

```mermaid
flowchart LR
    A["Images and labels"] --> B["Stage 0 on ProDesk"]
    B -->|Activations| C["Stage 1 on ProDesk"]
    C -->|Activations| D["Stage 2 and loss on ProDesk"]
    D -->|Gradients| C
    C -->|Gradients| B
```

ZeroMQ transports tensors between neighboring stages. SSH launch scripts start processes on the cluster, and the documented setup uses shared NFS storage for code, data, and caches. The repository also supports FLOPS-weighted layer allocation: it measures matrix multiplication throughput and distributes layers in proportion to measured compute capacity. The saved benchmarks do not establish a measured speedup from this partitioning feature.

The HPC baseline executes the sequential model on one device. Its five logical model stages do not mean five HPC machines or five GPUs.

# Models and datasets

| Workload | Model and task | Dataset used | Evaluation scope |
|---|---|---|---|
| Malaria | Pretrained MobileNetV2 adapted to two-class cell image classification | NIH malaria data, 27,558 images resized to 128 by 128 | Binary image classification |
| ScienceQA | SmolVLM-256M-Instruct components adapted to predict answer choices A through E | 10,332 image-bearing ScienceQA examples, with images resized to 128 by 128 | Multimodal answer classification |

The ScienceQA implementation combines image features with tokenized question context and answer choices, then predicts five answer logits. The vision encoder is frozen. These results describe the repository’s adapted classifier, rather than general chatbot quality or text generation speed.

Data is packed into NPZ files to reduce the number of loose files. Each dataset uses a seeded 80/10/10 train, validation, and test split. Malaria test results cover 2,756 examples; ScienceQA test results cover 1,034 examples.

# Benchmark method

The saved runs use ten epochs, batch size 32, learning rate 0.0001, seed 0, and pretrained initialization. HPC runs use the full training recipe for parameters that are trainable in the model. The distributed runs use eight microbatches of four examples.

Training measurements include epoch duration, throughput, validation accuracy, and test accuracy. The reported epoch duration is the median training plus validation time. Training throughput measures the training portion separately.

Inference measurements include batch 1 p50 and p95 latency and throughput at batch sizes 1, 8, and 32. A p50 is the median latency; p95 means 95 percent of timed requests finished within that duration. Latency and throughput measure different properties and should have separate slide labels.

The inference script includes device transfer and prediction readback in latency timing, while preprocessing is excluded from that timer. Throughput includes preprocessing in the end-to-end elapsed time. The engine merges timings from its first stage with accuracy from its last stage.

These are comparisons of the recorded systems and software environments. The engine and HPC runs used different recorded PyTorch versions and source commits, as well as different hardware and execution paths. Treat the results as practical baselines rather than a controlled isolation of GPU acceleration or distributed scaling.

# Malaria results

| Platform | Median seconds per epoch | Training samples per second | Best validation accuracy | Test accuracy | Median latency in ms | Inference samples per second at batch 32 |
|---|---:|---:|---:|---:|---:|---:|
| Three-node Beowulf | 208.0 | 113.2 | 97.24% | 96.08% | 9.82 | 205.7 |
| HPC CPU | 139.4 | 166.1 | 97.42% | 96.88% | 9.88 | 508.6 |
| HPC GPU | 26.7 | 873.6 | 97.28% | 94.99% | 8.48 | 1,444.7 |

Within the HPC runs, GPU training throughput was 5.26 times CPU throughput, and batch 32 inference throughput was 2.84 times CPU throughput. The GPU’s median latency was only about 1.17 times faster, showing that throughput gains can be much larger than single-request latency gains.

The three-node engine completed malaria classification with 96.08 percent test accuracy. HPC GPU test accuracy was lower in this run despite its higher throughput, so speed should be presented alongside accuracy.

All three malaria runs reached 95 percent validation accuracy during the first epoch. The report’s cumulative time to that threshold is approximately 211.1 seconds for the engine, 138.1 seconds for HPC CPU, and 26.3 seconds for HPC GPU. These are epoch-level observations, not exact within-epoch crossing times.

# SmolVLM results

| Platform | Median seconds per epoch | Training samples per second | Best validation accuracy | Test accuracy | Median latency in ms | Inference samples per second at batch 32 |
|---|---:|---:|---:|---:|---:|---:|
| Three-node Beowulf | 1,142.2 | 7.65 | 60.31% | 58.03% | 282.73 | 15.9 |
| HPC CPU | 662.8 | 13.1 | 60.21% | 59.67% | 101.32 | 28.6 |
| HPC GPU | 103.6 | 84.1 | 61.18% | 57.74% | 32.59 | 198.3 |

Within the HPC runs, the GPU achieved 6.41 times the CPU training throughput and 6.93 times its batch 32 inference throughput. CPU median latency divided by GPU median latency was 3.11, corresponding to about a 3.1-fold latency speedup.

Neither HPC run reached the report’s 90 percent validation accuracy target. “Not reached” means no valid time-to-target comparison exists at that threshold. It does not mean the jobs failed: both benchmark jobs and the dependent report job completed with exit code 0:0.

Across the recorded systems, GPU batch 32 inference throughput was approximately 12.49 times the three-node engine throughput. This is a comparison between different systems, not a measured scaling curve.

# Engineering challenges and lessons

| Challenge | Action or outcome | Presentation lesson |
|---|---|---|
| Two original nodes failed | Continued with three ProDesks, reused RAM, and documented a proposed laptop expansion | Hardware availability shaped the experimental system |
| Transformers required a newer PyTorch | Used Transformers 4.57.6 and Datasets 3.6.0 in a project-local dependency directory with existing PyTorch 2.5.1 | Compatible library versions are part of reproducible experiments |
| Compute nodes may lack internet access | Downloaded the dataset and weights before submission, then used cached assets with offline model loading | Preparation prevents failures after a job reaches the queue |
| Concurrent jobs could share checkpoint paths | Used separate CPU and GPU output directories | Isolate outputs for concurrent experiments |
| Report generation depended on two jobs | Submitted an afterok dependent report job | Automate the complete workflow, including postprocessing |
| Large downloaded files appeared in Git status | Excluded dependency and model caches locally and committed the small result files | Preserve experiment evidence without adding regenerable downloads |

Slurm jobs continued independently of the SSH connection. Monitoring with squeue showed active jobs; sacct confirmed completion and exit codes after they left the queue.

# Results to use carefully

The top-level results/summary.md mixes malaria and SmolVLM engine runs in one comparison. Its cross-model speedup row should not be used in the presentation. Use the per-model tables above and the individual JSON files.

The SmolVLM report’s speedup heading contains inherited wording about being “faster than the engine,” although its actual selected baseline is hpc-cpu. For slides, label these ratios “GPU speedup versus HPC CPU.”

There is one saved run per workload and platform in this collection. Differences in accuracy do not establish that one hardware type inherently improves or harms learning. Repeated runs, matched software environments, and uncertainty estimates would strengthen the conclusions.

CPU and GPU HPC runs also have different host CPUs. The three-node engine uses multiple machines and a different total CPU allocation. These results do not isolate the benefit of adding nodes; a one-node baseline on the same ProDesk hardware would be needed for a scaling claim.

Host peak RSS is not GPU VRAM usage. No measured power, acquisition cost, carbon reduction, or e-waste mass is established by these result files. The planned four-node configuration should not be described as a completed benchmark.

# Suggested presentation section

| Slide | Main point | Material to include |
|---|---|---|
| 1 Project motivation | Repurposed desktops can execute distributed deep learning | Hardware photo and the practical research question |
| 2 Hardware evolution | The measured cluster used three ProDesks after two node failures | Original design, active system, and planned laptop expansion |
| 3 System architecture | Model stages exchange activations and gradients | Three-stage diagram and a short 1F1B explanation |
| 4 Your contribution | HPC baselines made the system measurable against other platforms | Experiment workflow, troubleshooting, and saved evidence |
| 5 Experimental setup | Two workloads were evaluated using consistent recipes within the benchmark framework | Dataset sizes, epochs, batch sizes, hardware allocations |
| 6 Malaria findings | High accuracy with large GPU throughput gains | Malaria results table or per-model bar chart |
| 7 SmolVLM findings | Larger model workload showed stronger GPU throughput gains | SmolVLM results table and 6.4 times training, 6.9 times inference callouts |
| 8 Interpretation and next steps | The cluster works; performance and accuracy need separate evaluation | Limits, repeated runs, matched software, and future laptop integration |

Use separate charts for each model, and separate panels for throughput and latency. Show throughput in samples per second, latency in milliseconds, and accuracy as percentages. Name the baseline whenever showing a speedup.

Suggested speaking paragraph:

“My part focused on benchmarking and documenting how the system performs. We evaluated both malaria image classification and a multimodal ScienceQA workload. I collected HPC CPU and GPU baselines, checked that the jobs finished successfully, and preserved the results for comparison with our three-node cluster. For SmolVLM, the GPU delivered about 6.4 times the CPU training throughput and 6.9 times the batch 32 inference throughput. The cluster completed both workloads, while the accuracy results remind us that faster execution alone does not establish a better model.”

# Evidence and files for the team

The repository snapshot containing the completed HPC results is commit 3b9c725 on docs/four-node-cluster.

- [Hardware status and repository overview](https://github.com/SquidCooki2/Beowulf-Cluster/blob/3b9c725/README.md)
- [Three-node configuration](https://github.com/SquidCooki2/Beowulf-Cluster/blob/3b9c725/config_3node.json)
- [HPC setup and benchmarking guide](https://github.com/SquidCooki2/Beowulf-Cluster/blob/3b9c725/docs/hpc_setup_and_benchmarking.md)
- [Pipeline scheduler](https://github.com/SquidCooki2/Beowulf-Cluster/blob/3b9c725/engine/scheduler.py)
- [FLOPS partitioner](https://github.com/SquidCooki2/Beowulf-Cluster/blob/3b9c725/engine/partitioner.py)
- [Malaria engine measurements](https://github.com/SquidCooki2/Beowulf-Cluster/tree/3b9c725/results/engine-malaria-3node)
- [SmolVLM engine measurements](https://github.com/SquidCooki2/Beowulf-Cluster/tree/3b9c725/results/engine-smolvlm-3node)
- [Malaria HPC CPU measurements](https://github.com/SquidCooki2/Beowulf-Cluster/tree/3b9c725/results/hpc-cpu-malaria_mobilenet-26226)
- [Malaria HPC GPU measurements](https://github.com/SquidCooki2/Beowulf-Cluster/tree/3b9c725/results/hpc-cuda-malaria_mobilenet-26225)
- [SmolVLM HPC measurements and report](https://github.com/SquidCooki2/Beowulf-Cluster/tree/3b9c725/results/smolvlm)
- [Paper draft and outstanding measurements](https://github.com/SquidCooki2/Beowulf-Cluster/blob/3b9c725/paper/README.md)

The paper is a draft with placeholders for outstanding measurements. Use the saved experiment outputs for numeric slide content, and reconcile hardware descriptions with the active three-node system.

