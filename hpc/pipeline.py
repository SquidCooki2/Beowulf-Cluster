"""Slurm orchestration for the existing CPU/ZeroMQ stage runner."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from models.registry import get_spec


def make_config(hosts, model):
    get_spec(model)
    if len(hosts) not in (3, 4) or len(set(hosts)) != len(hosts):
        raise ValueError("Expected 3 or 4 distinct allocated hosts")
    return dict(cluster_name="hpc-cpu-pipeline", parallelism="pipeline", model=model,
                batch_size=32, micro_batch_size=4, num_microbatches=8, learning_rate=1e-4,
                stages=[dict(stage_id=i, hostname=h, ip=h, device_type="HPC_CPU",
                             fwd_port=5550+i, bwd_port=5560+i) for i, h in enumerate(hosts)])


def launch_command(n, threads, run_dir, phase):
    return ["srun", "--mpi=none", f"--nodes={n}", f"--ntasks={n}",
            "--ntasks-per-node=1", f"--cpus-per-task={threads}", "--cpu-bind=cores",
            "--distribution=block", "--kill-on-bad-exit=1",
            f"--output={run_dir}/logs/{phase}-%t.out",
            f"--error={run_dir}/logs/{phase}-%t.err",
            sys.executable, "-m", "hpc.pipeline", "--worker", phase, str(run_dir)]


def worker(phase, run_dir):
    manifest = json.loads((run_dir / "launch.json").read_text())
    config = json.loads((run_dir / "config.json").read_text())
    rank = int(os.environ["SLURM_PROCID"])
    expected = config["stages"][rank]["hostname"]
    if socket.gethostname().split('.')[0] != expected.split('.')[0]:
        raise RuntimeError(f"Rank {rank} landed on unexpected host")
    if phase == "preflight":
        import torch
        import torchvision
        import zmq
        import psutil
        if manifest["model"] == "scienceqa_smolvlm":
            import transformers
            import datasets
        for stage in config["stages"]:
            socket.getaddrinfo(stage["ip"], None, socket.AF_INET)
        for path in manifest["paths"].values():
            if not Path(path).is_dir():
                raise RuntimeError(f"Shared directory unavailable: {path}")
        if manifest["mode"] != "synthetic":
            dataset = "malaria" if manifest["model"] == "malaria_mobilenet" else "scienceqa"
            with open(Path(manifest["paths"]["data"]) / f"{dataset}_128.npz", "rb") as f:
                f.read(1)
        (run_dir / f"preflight-{rank}.json").write_text(json.dumps({
            "hostname": socket.gethostname(), "rank": rank, "torch": torch.__version__,
            "threads": manifest["threads"], "cpu_only": not torch.cuda.is_available()}))
        return
    command = [sys.executable, "run_stage.py", "--stage", str(rank),
               "--config", str(run_dir / "config.json"), *manifest["stage_args"], "--mode", phase]
    if phase == "infer":
        command += ["--weights-dir", str(run_dir / "weights")]
    os.execv(sys.executable, command)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], Path(sys.argv[3]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int)
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()
    job = os.environ["SLURM_JOB_ID"]
    hosts = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True).split()
    model = os.environ.get("MODEL", "malaria_mobilenet")
    config = make_config(hosts, model)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    if threads < 1:
        raise ValueError("CPU count must be positive")
    mode = os.environ.get("MODE", "train")
    if mode not in ("train", "synthetic", "profile"):
        raise ValueError("MODE must be train, synthetic, or profile")
    paths = {key: str(Path(os.environ.get(env, default)).resolve()) for key, env, default in (
        ("data", "DATA_DIR", "data"), ("results", "RESULTS_DIR", "results"),
        ("torch", "TORCH_HOME", ".torch_cache"), ("hf", "HF_HOME", ".hf_cache"))}
    os.environ.update(TORCH_HOME=paths["torch"], HF_HOME=paths["hf"],
                      CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    run_id = os.environ.get("RUN_ID", f"hpc-cpu-pipeline-{len(hosts)}node-{model}-{job}")
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("RUN_ID must be a single directory name")
    run_dir = Path(paths["results"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "logs").mkdir()
    stage_args = ["--model", model, "--threads", str(threads), "--partition", "auto",
                  "--parallelism", "pipeline", "--data-dir", paths["data"],
                  "--results-dir", paths["results"], "--run-id", run_id,
                  "--platform-label", f"hpc-cpu-pipeline-{len(hosts)}node",
                  "--epochs", os.environ.get("EPOCHS", "10"), "--seed", os.environ.get("SEED", "0")]
    if args.limit is not None:
        stage_args += ["--limit", str(args.limit)]
    if args.no_pretrained:
        stage_args += ["--no-pretrained"]
    phases = ["preflight", mode] + (["infer"] if mode == "train" else [])
    commands = [launch_command(len(hosts), threads, run_dir, phase) for phase in phases]
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "launch.json").write_text(json.dumps(dict(job_id=job, hosts=hosts, model=model,
        threads=threads, mode=mode, paths=paths, backend="zeromq", stage_args=stage_args,
        commands=commands), indent=2))
    for command in commands:
        subprocess.run(command, check=True)
    print(f"Completed: {run_dir}")


if __name__ == "__main__":
    main()
