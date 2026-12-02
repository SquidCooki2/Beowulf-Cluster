import argparse
import json
import logging
import os
import torch
import torch.nn as nn
import torch.optim as optim

from network.transceiver import TensorTransceiver
from models.registry import get_spec
from engine.partitioner import HeteroPartitioner, gather_cluster_gflops
from engine.scheduler import Pipeline1F1BScheduler
from engine.runner import run_train, run_infer, run_profile

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [Stage %(process)d] [%(levelname)s] %(message)s")

def main():
    parser = argparse.ArgumentParser(description="Run a cluster training or inference worker")
    parser.add_argument("--parallelism", choices=["pipeline", "data"], help="Override the cluster strategy")
    parser.add_argument("--stage", type=int, required=True, help="Stage ID (0 to 4)")
    parser.add_argument("--config", type=str, default="/shared/pipe1f1b/config.json", help="Path to config.json")
    parser.add_argument("--model", type=str, default=None, help="Registered model name (default: config 'model')")
    parser.add_argument("--weights-dir", type=str, default=None,
                        help="Dir with stage{i}.pt saved by training.train_local (optional)")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Skip ImageNet weights (avoids a download; fine for pure timing runs)")
    parser.add_argument("--mode", choices=["synthetic", "train", "infer", "profile"], default="synthetic",
                        help="synthetic: one random-data iteration (connectivity self-test)")
    parser.add_argument("--data-dir", type=str, default="/shared/data", help="Dir holding malaria_128.npz")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="Use N samples total (must match on all stages)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--run-id", type=str, default="engine-run", help="Must be identical on all stages")
    parser.add_argument("--platform-label", type=str, default="engine")
    parser.add_argument("--latency-samples", type=int, default=200)
    parser.add_argument("--infer-batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--partition", choices=["auto", "flops", "static"], default="auto",
                        help="auto: FLOPS-weighted split (falls back to static when --weights-dir is set)")
    parser.add_argument("--layer-counts", type=int, nargs="+")
    parser.add_argument("--profile-warmup-steps", type=int, default=2)
    parser.add_argument("--profile-steps", type=int, default=10)
    args = parser.parse_args()
    if args.profile_warmup_steps < 0 or args.profile_steps < 1:
        parser.error("Profile warmup must be nonnegative and measured steps positive")

    # Load cluster config
    try:
        with open(args.config, "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        with open("config.json", "r") as f:
            config = json.load(f)

    stage_id = args.stage
    stage_info = config["stages"][stage_id]
    model_name = args.model or config.get("model", "malaria_mobilenet")
    spec = get_spec(model_name)
    logging.info(f"Initializing Stage {stage_id} on {stage_info['hostname']} ({stage_info['ip']}) - Device: {stage_info['device_type']} - Model: {model_name}")

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.model_name = model_name

    strategy = args.parallelism or config.get("parallelism", "pipeline")
    if strategy not in ("pipeline", "data"):
        parser.error(f"Unknown parallelism strategy: {strategy}")
    if strategy == "data":
        if args.mode != "train" or model_name != "malaria_mobilenet":
            parser.error("Data parallelism currently supports --mode train --model malaria_mobilenet")
        if args.layer_counts or args.partition != "auto":
            parser.error("Layer partitioning options apply only to pipeline parallelism")
        from engine.data_parallel import run_data_train
        run_data_train(stage_id, config, args, spec)
        return

    # Setup ZeroMQ communication first so stages can exchange FLOPS benchmarks
    num_stages = len(config["stages"])
    if args.layer_counts is not None:
        if (len(args.layer_counts) != num_stages or min(args.layer_counts) < 1
                or sum(args.layer_counts) != spec.num_layers):
            parser.error(f"Expected {num_stages} positive layer counts summing to {spec.num_layers}")
    transceiver = TensorTransceiver(stage_id=stage_id, config=config)

    use_flops = (args.partition == "flops") or (args.partition == "auto" and not args.weights_dir)
    layer_counts = args.layer_counts
    use_flops = use_flops and layer_counts is None
    node_gflops = None
    if layer_counts is None and args.weights_dir and args.partition == "auto":
        part_path = os.path.join(args.weights_dir, "partition.json")
        if os.path.exists(part_path):
            with open(part_path, "r") as f:
                part_meta = json.load(f)
            layer_counts = part_meta.get("layer_counts")
            if stage_id == 0:
                logging.info(f"Loaded saved partition from {part_path}: layers={layer_counts}")
    if use_flops:
        local_gflops = HeteroPartitioner.benchmark_local_flops()
        node_gflops = gather_cluster_gflops(stage_id, num_stages, transceiver, local_gflops)
        dist = HeteroPartitioner(num_layers=spec.num_layers).compute_layer_distribution(node_gflops)
        layer_counts = [dist[i] for i in range(num_stages)]
        if stage_id == 0:
            logging.info(f"FLOPS-weighted partition: gflops={ {k: round(v, 2) for k, v in node_gflops.items()} } -> layers={layer_counts}")
    if args.mode == "profile" and layer_counts is None:
        if model_name == "scienceqa_smolvlm" and num_stages == 5:
            layer_counts = [3, 8, 8, 8, 3]
        else:
            base, extra = divmod(spec.num_layers, num_stages)
            layer_counts = [base + (i < extra) for i in range(num_stages)]
    args.layer_counts = layer_counts
    args.node_gflops = {str(k): round(v, 2) for k, v in node_gflops.items()} if node_gflops else None

    # Sliced models
    all_stages = spec.create_stages(num_stages, pretrained=not args.no_pretrained, layer_counts=layer_counts)
    local_stage_model = all_stages[stage_id]
    if args.weights_dir:
        local_stage_model.load_state_dict(torch.load(os.path.join(args.weights_dir, f"stage{stage_id}.pt")))
        logging.info(f"Loaded weights from {args.weights_dir}")
    
    # Optimizer and Loss
    optimizer = optim.Adam([p for p in local_stage_model.parameters() if p.requires_grad], lr=config["learning_rate"])
    last = num_stages - 1
    criterion = (nn.CrossEntropyLoss() if spec.loss == "ce" else nn.MSELoss()) if stage_id == last else None

    # Instantiate 1F1B Scheduler
    scheduler = Pipeline1F1BScheduler(
        stage_id=stage_id,
        num_stages=len(config["stages"]),
        num_microbatches=config["num_microbatches"],
        model_stage=local_stage_model,
        transceiver=transceiver,
        optimizer=optimizer,
        criterion=criterion
    )

    logging.info(f"Stage {stage_id} initialized successfully! Ready for 1F1B execution.")

    if args.mode == "profile":
        run_profile(stage_id, num_stages, local_stage_model, scheduler, transceiver, config, args)
        return
    if args.mode == "train":
        run_train(stage_id, len(config["stages"]), local_stage_model, scheduler, transceiver, config, args)
        return
    if args.mode == "infer":
        run_infer(stage_id, len(config["stages"]), local_stage_model, transceiver, config, args)
        return

    # Synthetic self-test iteration
    if stage_id == 0:
        logging.info("Starting synthetic test batch across cluster...")
        synthetic_images = [torch.randn(config["micro_batch_size"], *spec.input_shape) for _ in range(config["num_microbatches"])]
        scheduler.run_1f1b_epoch(dataloader_iterator=iter(synthetic_images))
        logging.info("Synthetic training iteration completed successfully across pipeline.")
    elif stage_id == last:
        if spec.loss == "ce":
            synthetic_targets = [torch.randint(0, spec.num_outputs, (config["micro_batch_size"],)) for _ in range(config["num_microbatches"])]
        else:
            synthetic_targets = [torch.randn(config["micro_batch_size"], spec.num_outputs) for _ in range(config["num_microbatches"])]
        scheduler.run_1f1b_epoch(target_iterator=iter(synthetic_targets))
        logging.info(f"Stage {last}: Processed loss and gradients for synthetic batch.")
    else:
        scheduler.run_1f1b_epoch()

if __name__ == "__main__":
    main()
