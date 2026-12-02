"""Real-data training / inference drivers for one pipeline stage (used by run_stage.py).

Every stage runs the same loops with identical counts; stage 0 feeds images and the
terminal stage reads labels from the shared, deterministic dataset split, so no data
is exchanged except activations/gradients. Stage 0's clock gives end-to-end timing.
"""
import importlib
import logging
import os
import time

import numpy as np
import torch

from benchmark.metrics import latency_summary, peak_rss_mb, save_json, system_info
from engine.inference import run_inference
from models.registry import get_spec


def _data_module(args):
    spec = get_spec(args.model_name)
    return importlib.import_module(f"data.{spec.data}")


def _load(stage_id, args):
    data_mod = _data_module(args)
    # Only stage 0 needs pixels/tokens; everyone else just reads the tiny label array.
    x, y = data_mod.load_arrays(args.data_dir, images=(stage_id == 0))
    tr, va, te = data_mod.split_indices(len(y), seed=0, limit=args.limit)
    return data_mod, x, y, tr, va, te


def _chunks(idx, size):
    return [idx[i:i + size] for i in range(0, len(idx), size)]


def _pass(stage_id, num_stages, model, transceiver, data_mod, x, y, chunks, ack_each):
    """One forward-only pass over `chunks` (lists of dataset indices)."""
    batches = (data_mod.to_tensor(x[c]) for c in chunks) if stage_id == 0 else None
    labels = [torch.from_numpy(y[c]) for c in chunks] if stage_id == num_stages - 1 else None
    return run_inference(stage_id, num_stages, model, transceiver, len(chunks), batches, labels, ack_each)


def _base_record(stage_id, num_stages, kind, args, config):
    return {
        "kind": kind, "platform": args.platform_label, "run_id": args.run_id,
        "stage": stage_id, "num_stages": num_stages, "model": args.model_name,
        "system": system_info("cpu"),
        "config": {"parallelism": "pipeline", "micro_batch_size": config["micro_batch_size"],
                   "num_microbatches": config["num_microbatches"],
                   "batch_size": config["micro_batch_size"] * config["num_microbatches"],
                   "lr": config["learning_rate"], "limit": args.limit, "seed": args.seed,
                   "pretrained": not args.no_pretrained, "epochs": args.epochs,
                   "partition": getattr(args, "partition", "auto"),
                   "layer_counts": getattr(args, "layer_counts", None),
                   "node_gflops": getattr(args, "node_gflops", None),
                   "devices": [s["device_type"] for s in config["stages"]]},
    }


def run_train(stage_id, num_stages, model, scheduler, transceiver, config, args):
    last = num_stages - 1
    mb, nmb = config["micro_batch_size"], config["num_microbatches"]
    bs = mb * nmb
    data_mod, x, y, tr, va, te = _load(stage_id, args)
    iters = len(tr) // bs
    if iters == 0:
        raise ValueError(f"Train split ({len(tr)}) smaller than one batch ({bs}); raise --limit")
    aug_rng = np.random.default_rng(args.seed + 100)
    log = []

    for epoch in range(args.epochs):
        order = data_mod.epoch_order(tr, epoch, args.seed)
        before = transceiver.stats()
        scheduler.loss_history.clear()
        model.train()
        t0 = time.perf_counter()
        for it in range(iters):
            ids = order[it * bs:(it + 1) * bs]
            micro = target = None
            if stage_id == 0:
                micro = iter([data_mod.to_tensor(x[ids[j * mb:(j + 1) * mb]], augment=True, rng=aug_rng)
                              for j in range(nmb)])
            if stage_id == last:
                target = iter([torch.from_numpy(y[ids[j * mb:(j + 1) * mb]]) for j in range(nmb)])
            scheduler.run_1f1b_epoch(dataloader_iterator=micro, target_iterator=target)
        train_s = time.perf_counter() - t0
        after = transceiver.stats()

        t1 = time.perf_counter()
        val = _pass(stage_id, num_stages, model, transceiver, data_mod, x, y, _chunks(va, bs), ack_each=False)
        val_s = time.perf_counter() - t1

        rec = {"epoch": epoch + 1, "train_s": train_s, "val_s": val_s,
               "images_per_s": iters * bs / train_s,
               "comm": {k: after[k] - before[k] for k in after}}
        if stage_id == last:
            rec.update(train_loss=float(np.mean(scheduler.loss_history)),
                       val_acc=val["correct"] / val["total"], val_loss=val["loss_sum"] / val["total"])
        log.append(rec)
        logging.info(f"Stage {stage_id} epoch {epoch + 1}/{args.epochs}: train_s={train_s:.1f} "
                     f"({rec['images_per_s']:.1f} img/s) recv_wait={rec['comm']['recv_wait_s']:.1f}s"
                     + (f" val_acc={rec['val_acc']:.4f} train_loss={rec['train_loss']:.4f}"
                        if stage_id == last else ""))

    test = _pass(stage_id, num_stages, model, transceiver, data_mod, x, y, _chunks(te, bs), ack_each=False)
    record = _base_record(stage_id, num_stages, "train", args, config)
    record.update(epochs=log, peak_rss_mb=peak_rss_mb())
    if stage_id == last:
        record["test"] = {"acc": test["correct"] / test["total"], "loss": test["loss_sum"] / test["total"],
                          "n": test["total"]}
        logging.info(f"Test acc={record['test']['acc']:.4f}")
    run_dir = os.path.join(args.results_dir, args.run_id)
    save_json(os.path.join(run_dir, f"train_stage{stage_id}.json"), record)
    wdir = os.path.join(run_dir, "weights")
    os.makedirs(wdir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(wdir, f"stage{stage_id}.pt"))
    if stage_id == 0:
        save_json(os.path.join(wdir, "partition.json"), {
            "partition": getattr(args, "partition", "auto"),
            "layer_counts": getattr(args, "layer_counts", None),
            "node_gflops": getattr(args, "node_gflops", None),
        })


def run_infer(stage_id, num_stages, model, transceiver, config, args):
    last = num_stages - 1
    data_mod, x, y, _, _, te = _load(stage_id, args)
    record = _base_record(stage_id, num_stages, "infer", args, config)

    # Latency: batch size 1, acked per sample (round-trip on stage 0's clock)
    lat_ids = te[:args.latency_samples]
    _pass(stage_id, num_stages, model, transceiver, data_mod, x, y, _chunks(lat_ids[:10], 1), ack_each=True)  # warmup
    res = _pass(stage_id, num_stages, model, transceiver, data_mod, x, y, _chunks(lat_ids, 1), ack_each=True)
    if stage_id == 0:
        record["latency_b1"] = latency_summary(res["latencies_s"])
    if stage_id == last:
        record["latency_b1"] = {"acc": res["correct"] / res["total"]}

    # Throughput: pipelined batches over the whole test split
    record["throughput"] = {}
    for b in args.infer_batch_sizes:
        _pass(stage_id, num_stages, model, transceiver, data_mod, x, y, _chunks(te[:2 * b], b), ack_each=False)  # warmup
        res = _pass(stage_id, num_stages, model, transceiver, data_mod, x, y, _chunks(te, b), ack_each=False)
        if stage_id == 0:
            record["throughput"][str(b)] = {"images_per_s": len(te) / res["elapsed_s"],
                                            "elapsed_s": res["elapsed_s"], "n": len(te)}
        if stage_id == last:
            record["throughput"][str(b)] = {"acc": res["correct"] / res["total"]}
        logging.info(f"Stage {stage_id}: inference batch={b} done")
    record["comm"] = transceiver.stats()
    record["peak_rss_mb"] = peak_rss_mb()
    save_json(os.path.join(args.results_dir, args.run_id, f"infer_stage{stage_id}.json"), record)


def _profile_barrier(stage_id, num_stages, transceiver):
    """Gather completion upstream, then release downstream on the existing sockets."""
    token = torch.zeros(1)
    if stage_id < num_stages - 1:
        transceiver.recv_backward()
    if stage_id > 0:
        transceiver.send_backward(token)
        transceiver.recv_forward()
    if stage_id < num_stages - 1:
        transceiver.send_forward(token)


def run_profile(stage_id, num_stages, model, scheduler, transceiver, config, args):
    """Short training-only measurement; warmup and synchronization bytes are excluded."""
    data_mod, x, y, tr, _, _ = _load(stage_id, args)
    mb, nmb = config["micro_batch_size"], config["num_microbatches"]
    bs = mb * nmb
    if len(tr) < bs:
        raise ValueError("Profile requires at least one complete training batch")
    rng = np.random.default_rng(args.seed + 100)
    model.train()
    times = dict(forward_s=0.0, backward_s=0.0, optimizer_s=0.0, preparation_s=0.0)
    steps_per_epoch = len(tr) // bs
    order = None
    for step in range(args.profile_warmup_steps + args.profile_steps):
        if step == args.profile_warmup_steps:
            _profile_barrier(stage_id, num_stages, transceiver)
            before = transceiver.stats()
            deserialize_before = transceiver.deserialize_s
            scheduler.profile_times = times
            started = time.perf_counter()
        prep_start = time.perf_counter()
        epoch, batch = divmod(step, steps_per_epoch)
        if batch == 0:
            order = data_mod.epoch_order(tr, epoch, args.seed)
        ids = order[batch * bs:(batch + 1) * bs]
        micro = target = None
        if stage_id == 0:
            micro = iter([data_mod.to_tensor(x[c], augment=True, rng=rng) for c in _chunks(ids, mb)])
        if stage_id == num_stages - 1:
            target = iter([torch.from_numpy(y[c]) for c in _chunks(ids, mb)])
        if step >= args.profile_warmup_steps:
            times["preparation_s"] += time.perf_counter() - prep_start
        scheduler.run_1f1b_epoch(micro, target)
    after = transceiver.stats()
    deserialize_s = transceiver.deserialize_s - deserialize_before
    _profile_barrier(stage_id, num_stages, transceiver)
    elapsed = time.perf_counter() - started
    scheduler.profile_times = None
    record = _base_record(stage_id, num_stages, "profile", args, config)
    record["config"].pop("epochs")
    record["config"].pop("partition")
    record["config"].pop("node_gflops")
    record["config"].update(warmup_steps=args.profile_warmup_steps, measured_steps=args.profile_steps,
                             data_dir=os.path.abspath(args.data_dir), train_samples=len(tr),
                             weights_dir=args.weights_dir, optimizer="Adam", dtype="float32")
    record.update(nodes=[{k: v for k, v in node.items() if k != "layers"} for node in config["stages"]],
                  deserialize_s=deserialize_s, complete=True, times=times, comm={k: after[k] - before[k] for k in after},
                  peak_rss_mb=peak_rss_mb())
    if stage_id == 0:
        record.update(elapsed_s=elapsed, examples=args.profile_steps * bs,
                      examples_per_s=args.profile_steps * bs / elapsed)
    save_json(os.path.join(args.results_dir, args.run_id, f"profile_stage{stage_id}.json"), record)
