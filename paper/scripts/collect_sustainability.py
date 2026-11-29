"""Collect or compute power, energy (Wh/epoch), and e-waste metrics for paper/main.tex.

Usage:
  1) Live Intel RAPL power sampling on a Linux cluster node (during a run):
       python paper/scripts/collect_sustainability.py --measure-rapl --seconds 30

  2) Compute all Table I / Table V / Abstract / Conclusion values from Watts & kg:
       python paper/scripts/collect_sustainability.py \
         --prodesk-w 35 --thinkpad-w 25 --hpc-cpu-w 150 --hpc-gpu-w 250 \
         --prodesk-kg 1.3 --thinkpad-kg 1.4

  3) Interactive mode (prompts for each value):
       python paper/scripts/collect_sustainability.py
"""
import argparse
import glob
import json
import os
import statistics
import time


def read_rapl_uj():
    """Read Intel RAPL package-0 energy counter in microjoules (Linux only)."""
    path = "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"
    with open(path, "r") as f:
        return int(f.read().strip())


def measure_rapl(seconds: int):
    try:
        e0 = read_rapl_uj()
    except FileNotFoundError:
        print("Error: Intel RAPL sysfs counter not found (requires Linux with powercap/intel-rapl).")
        return
    except PermissionError:
        print("Error: Permission denied reading /sys/class/powercap/intel-rapl/... (try sudo).")
        return

    t0 = time.perf_counter()
    print(f"Sampling Intel RAPL package power for {seconds}s...")
    time.sleep(seconds)
    e1 = read_rapl_uj()
    dt = time.perf_counter() - t0
    watts = ((e1 - e0) / 1e6) / dt
    print(f"Measured average CPU package power over {dt:.2f}s: {watts:.2f} W")


def median_epoch_s(run_dir: str, stage0: bool = True) -> float:
    pattern = "train_stage0.json" if stage0 else "train.json"
    path = os.path.join(run_dir, pattern)
    if not os.path.exists(path):
        matches = glob.glob(os.path.join(run_dir, pattern))
        if not matches:
            return 0.0
        path = matches[0]
    with open(path) as f:
        doc = json.load(f)
    return statistics.median(e["train_s"] + e["val_s"] for e in doc["epochs"])


def prompt_float(label: str, default: float) -> float:
    raw = input(f"  {label} [{default}]: ").strip()
    return float(raw) if raw else default


def main():
    parser = argparse.ArgumentParser(description="Power, energy, and e-waste helper for paper/main.tex")
    parser.add_argument("--measure-rapl", action="store_true", help="Sample local Intel RAPL Watts on Linux")
    parser.add_argument("--seconds", type=int, default=30, help="RAPL sampling duration (seconds)")
    parser.add_argument("--results-dir", default="results", help="Path to results/ directory")
    parser.add_argument("--prodesk-w", type=float, default=None, help="Avg load Watts per HP ProDesk 400 G5")
    parser.add_argument("--thinkpad-w", type=float, default=None, help="Avg load Watts for Lenovo ThinkPad")
    parser.add_argument("--hpc-cpu-w", type=float, default=None, help="Avg load Watts for HPC CPU node/slice")
    parser.add_argument("--hpc-gpu-w", type=float, default=None, help="Avg load Watts for HPC GPU node/slice")
    parser.add_argument("--prodesk-kg", type=float, default=None, help="Weight (kg) of one HP ProDesk 400 G5")
    parser.add_argument("--thinkpad-kg", type=float, default=None, help="Weight (kg) of Lenovo ThinkPad")
    args = parser.parse_args()

    if args.measure_rapl:
        measure_rapl(args.seconds)
        return

    print("=== Enter Measured Power (Watts) & Chassis Weights (kg) ===")
    prodesk_w = args.prodesk_w if args.prodesk_w is not None else prompt_float("HP ProDesk 400 G5 (per node, W)", 35.0)
    thinkpad_w = args.thinkpad_w if args.thinkpad_w is not None else prompt_float("Lenovo ThinkPad i5-8265U (W)", 25.0)
    hpc_cpu_w = args.hpc_cpu_w if args.hpc_cpu_w is not None else prompt_float("UNC-C HPC CPU node/job (W)", 150.0)
    hpc_gpu_w = args.hpc_gpu_w if args.hpc_gpu_w is not None else prompt_float("UNC-C HPC GPU node/job (W)", 250.0)
    prodesk_kg = args.prodesk_kg if args.prodesk_kg is not None else prompt_float("HP ProDesk 400 G5 weight (kg)", 1.3)
    thinkpad_kg = args.thinkpad_kg if args.thinkpad_kg is not None else prompt_float("Lenovo ThinkPad weight (kg)", 1.4)

    cluster3_w = 3 * prodesk_w
    cluster4_w = 3 * prodesk_w + thinkpad_w
    ewaste_3n = 3 * prodesk_kg
    ewaste_4n = 3 * prodesk_kg + thinkpad_kg

    r = args.results_dir
    s_ep = {
        "3n_malaria": median_epoch_s(os.path.join(r, "engine-malaria-3node"), True),
        "3n_smolvlm": median_epoch_s(os.path.join(r, "engine-smolvlm-3node"), True),
        "4n_mal_static": median_epoch_s(os.path.join(r, "engine-malaria-4node-static"), True),
        "4n_mal_flops": median_epoch_s(os.path.join(r, "engine-malaria-4node-flops"), True),
        "4n_vlm_static": median_epoch_s(os.path.join(r, "engine-smolvlm-4node-static"), True),
        "4n_vlm_flops": median_epoch_s(os.path.join(r, "engine-smolvlm-4node-flops"), True),
        "hpc_gpu_mal": median_epoch_s(os.path.join(r, "hpc-cuda-malaria_mobilenet-26225"), False),
        "hpc_gpu_vlm": median_epoch_s(os.path.join(r, "smolvlm", "hpc-cuda-scienceqa_smolvlm-26393"), False),
    }

    wh = {
        "ENG-1": cluster3_w * s_ep["3n_malaria"] / 3600.0,
        "ENG-1b": cluster3_w * s_ep["3n_smolvlm"] / 3600.0,
        "ENG-2": cluster4_w * s_ep["4n_mal_static"] / 3600.0,
        "ENG-3": cluster4_w * s_ep["4n_mal_flops"] / 3600.0,
        "ENG-3b": cluster4_w * s_ep["4n_vlm_static"] / 3600.0,
        "ENG-3c": cluster4_w * s_ep["4n_vlm_flops"] / 3600.0,
        "ENG-4-mal": hpc_gpu_w * s_ep["hpc_gpu_mal"] / 3600.0,
        "ENG-4-vlm": hpc_gpu_w * s_ep["hpc_gpu_vlm"] / 3600.0,
    }

    power_saving_pct = (1.0 - (cluster4_w / hpc_gpu_w)) * 100.0 if hpc_gpu_w > 0 else 0.0

    print("\n=== Computed Values for paper/main.tex ===")
    print(f"Table I  | HW-4 (ProDesk W): {prodesk_w:.1f} W/node ({cluster3_w:.1f} W total 3N)")
    print(f"Table I  | HW-9 (ThinkPad W): {thinkpad_w:.1f} W ({cluster4_w:.1f} W total 4N)")
    print(f"Table I  | HW-14 (HPC CPU W): {hpc_cpu_w:.1f} W")
    print(f"Table I  | HW-19 (HPC GPU W): {hpc_gpu_w:.1f} W")
    print(f"Table V  | EW-1 (3-Node e-waste): {ewaste_3n:.2f} kg")
    print(f"Table V  | EW-2/EW-3 (4-Node e-waste): {ewaste_4n:.2f} kg")
    for k, v in wh.items():
        print(f"Table V  | {k}: {v:.2f} Wh/ep")
    print(f"Abstract | ABS-3 (4N cluster power vs HPC GPU): {power_saving_pct:.1f}% lower draw ({cluster4_w:.0f} W vs {hpc_gpu_w:.0f} W)")
    print(f"Abstract | ABS-4 (diverted e-waste): {ewaste_4n:.2f} kg")


if __name__ == "__main__":
    main()
