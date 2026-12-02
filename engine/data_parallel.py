"""Synchronous CPU data-parallel training, one complete MobileNet per worker."""
import logging
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from benchmark.metrics import peak_rss_mb, save_json, system_info
from data import malaria


@torch.no_grad()
def _evaluate(model, x, y, indices, local_batch):
    model.eval()
    # Use the underlying replica so ranks can evaluate unequal numbers of batches.
    totals = torch.zeros(3, dtype=torch.float64)
    for start in range(0, len(indices), local_batch):
        ids = indices[start:start + local_batch]
        labels = torch.from_numpy(y[ids])
        logits = model(malaria.to_tensor(x[ids]))
        totals[0] += F.cross_entropy(logits, labels, reduction="sum").item()
        totals[1] += (logits.argmax(1) == labels).sum().item()
        totals[2] += len(ids)
    dist.all_reduce(totals)
    loss, correct, count = totals.tolist()
    return {"loss": loss / count, "acc": correct / count, "n": int(count)}


def _interface_for_ip(ip):
    try:
        out = subprocess.check_output(["ip", "-o", "-4", "addr", "show"], text=True)
    except OSError:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[3].split("/")[0] == ip:
            return parts[1]
    return None


def run_data_train(rank, config, args, spec):
    workers = len(config["stages"])
    batch = config["batch_size"]
    if batch < 1 or batch % workers:
        raise ValueError(f"Global batch_size {batch} must be positive and divisible by {workers}")
    local_batch = batch // workers
    host = config["stages"][0]["ip"]
    port = config.get("ddp_port", 29500)
    if not os.environ.get("GLOO_SOCKET_IFNAME"):
        ifname = _interface_for_ip(config["stages"][rank]["ip"])
        if ifname:
            os.environ["GLOO_SOCKET_IFNAME"] = ifname
            logging.info("Rank %d binding Gloo to interface %s (%s)", rank, ifname, config["stages"][rank]["ip"])
    dist.init_process_group("gloo", init_method=f"tcp://{host}:{port}", rank=rank, world_size=workers)
    try:
        # Only the head prepares shared dataset files and downloads initial weights.
        if rank == 0:
            x, y = malaria.load_arrays(args.data_dir)
        dist.barrier()
        if rank != 0:
            x, y = malaria.load_arrays(args.data_dir)
        train, val, test = malaria.split_indices(len(y), limit=args.limit)
        steps = len(train) // batch
        if not steps or not len(val) or not len(test):
            raise ValueError("Need one full global training batch and nonempty validation and test splits")
        model = spec.create_stages(1, pretrained=rank == 0 and not args.no_pretrained and not args.weights_dir)[0]
        if rank == 0 and args.weights_dir:
            model.load_state_dict(torch.load(Path(args.weights_dir) / "model.pt", map_location="cpu"))
        ddp = DistributedDataParallel(model)
        torch.manual_seed(args.seed + rank)
        rng = np.random.default_rng(args.seed + 100 + rank)
        optimizer = torch.optim.Adam(ddp.parameters(), lr=config["learning_rate"])
        epochs = []
        for epoch in range(args.epochs):
            order = malaria.epoch_order(train, epoch, args.seed)
            batches = order[:steps * batch].reshape(steps, workers, local_batch)
            ddp.train()
            loss_sum = torch.zeros((), dtype=torch.float64)
            dist.barrier()
            start = time.perf_counter()
            for ids in batches[:, rank]:
                inputs = malaria.to_tensor(x[ids], augment=True, rng=rng)
                optimizer.zero_grad()
                loss = F.cross_entropy(ddp(inputs), torch.from_numpy(y[ids]))
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach() * local_batch
            dist.all_reduce(loss_sum)
            train_s = time.perf_counter() - start
            start = time.perf_counter()
            valid = _evaluate(model, x, y, val[rank::workers], local_batch)
            if rank == 0:
                count = steps * batch
                epochs.append({"epoch": epoch + 1, "train_s": train_s, "images_per_s": count / train_s,
                               "train_loss": loss_sum.item() / count, "val_s": time.perf_counter() - start,
                               "val_loss": valid["loss"], "val_acc": valid["acc"]})
                logging.info("Epoch %d: %.1f images/s, validation accuracy %.4f",
                             epoch + 1, count / train_s, valid["acc"])

        result = _evaluate(model, x, y, test[rank::workers], local_batch)
        rss = torch.tensor(peak_rss_mb())
        dist.all_reduce(rss, op=dist.ReduceOp.MAX)
        if rank == 0:
            run_dir = Path(args.results_dir) / args.run_id
            weights = run_dir / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), weights / "model.pt")
            save_json(run_dir / "train.json", {
                "kind": "train", "platform": args.platform_label, "run_id": args.run_id,
                "model": spec.name, "system": system_info("cpu"), "peak_rss_mb": rss.item(),
                "config": {"parallelism": "data", "world_size": workers, "batch_size": batch,
                           "local_batch_size": local_batch, "seed": args.seed, "epochs": args.epochs,
                           "limit": args.limit, "lr": config["learning_rate"],
                           "devices": [s["device_type"] for s in config["stages"]]},
                "epochs": epochs, "test": result})
    finally:
        dist.destroy_process_group()
