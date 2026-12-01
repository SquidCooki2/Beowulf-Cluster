"""Rank complete profile directories with matching training settings and hardware."""
import argparse
import json
import math
from pathlib import Path


def load_run(path):
    records = [json.loads(p.read_text()) for p in Path(path).glob("profile_stage*.json")]
    records.sort(key=lambda r: r["stage"])
    if not records or [r["stage"] for r in records] != list(range(records[0]["num_stages"])):
        raise ValueError(f"Incomplete profile run: {path}")
    first = records[0]
    for r in records:
        if (r["kind"] != "profile" or not r["complete"] or
                any(r[k] != first[k] for k in ("run_id", "model", "config", "nodes", "num_stages"))):
            raise ValueError(f"Inconsistent stage reports: {path}")
        if any(not math.isfinite(v) or v < 0 for v in r["times"].values()):
            raise ValueError(f"Invalid timing: {path}")
    if not math.isfinite(first["examples_per_s"]) or first["examples_per_s"] <= 0:
        raise ValueError(f"Invalid throughput: {path}")
    settings = dict(first["config"])
    counts = settings.pop("layer_counts")
    if len(counts) != len(records) or min(counts) < 1:
        raise ValueError(f"Invalid split: {path}")
    expected_layers = {"malaria_mobilenet": 19, "scienceqa_smolvlm": 30}
    if sum(counts) != expected_layers.get(first["model"]):
        raise ValueError(f"Invalid layer total: {path}")
    signature = (first["model"], settings, first["nodes"], [r["system"] for r in records])
    return records, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Profile run directories")
    args = parser.parse_args()
    try:
        runs = [load_run(path) for path in args.runs]
        if any(signature != runs[0][1] for _, signature in runs):
            raise ValueError("Training settings or node setup differ between runs")
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    ranked = sorted((records for records, _ in runs), key=lambda r: r[0]["examples_per_s"], reverse=True)
    for records in ranked:
        first = records[0]
        counts = first["config"]["layer_counts"]
        print(f"{first['run_id']}: {first['examples_per_s']:.3f} examples/s, split={counts}")
        compute = [sum(r["times"][k] for k in ("forward_s", "backward_s", "optimizer_s")) for r in records]
        donors = [i for i in range(len(counts)) if counts[i] > 1]
        if len(counts) > 1 and donors:
            donor = max(donors, key=lambda i: compute[i])
            neighbors = [i for i in (donor - 1, donor + 1) if 0 <= i < len(counts)]
            receiver = min(neighbors, key=lambda i: compute[i])
            candidate = counts.copy()
            candidate[donor] -= 1
            candidate[receiver] += 1
            print(f"  Candidate to measure: {candidate} (move one boundary layer from stage {donor} to {receiver})")
            print("  Heuristic only; layer costs and transfer sizes can change.")


if __name__ == "__main__":
    main()
