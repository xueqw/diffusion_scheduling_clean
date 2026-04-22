import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "difusco"))

from co_datasets.dag_priority_dataset import DAGPriorityDataset  # noqa: E402
from utils.dag_scheduling_utils import direct_upward_rank_priority, priority_to_schedule  # noqa: E402


def evaluate_priority(priority, graph_data):
  edge_index_np = graph_data.edge_index.detach().cpu().numpy()
  machine_costs_np = graph_data.machine_costs.detach().cpu().numpy()
  comm_costs_np = graph_data.comm_costs.detach().cpu().numpy() if hasattr(graph_data, "comm_costs") else None
  return priority_to_schedule(
      np.asarray(priority, dtype=np.float32),
      edge_index_np,
      machine_costs=machine_costs_np,
      comm_costs=comm_costs_np,
  )


def heft_priority(graph_data):
  edge_index_np = graph_data.edge_index.detach().cpu().numpy()
  machine_costs_np = graph_data.machine_costs.detach().cpu().numpy()
  comm_costs_np = graph_data.comm_costs.detach().cpu().numpy() if hasattr(graph_data, "comm_costs") else None
  return direct_upward_rank_priority(edge_index_np, machine_costs_np, comm_costs_np)


def heft_noisy_best_of_k(graph_data, sample_count, noise_std, seed):
  base_priority = heft_priority(graph_data)
  best_schedule = evaluate_priority(base_priority, graph_data)
  best_makespan = float(best_schedule["makespan"])

  if sample_count <= 1 or noise_std <= 0.0:
    return {
        "base_makespan": best_makespan,
        "best_makespan": best_makespan,
        "improvement": 0.0,
    }

  num_nodes = int(graph_data.x.shape[0])
  base_seed = int(seed + 1009 * num_nodes + 9176 * graph_data.edge_index.shape[1])
  rng = np.random.default_rng(base_seed)
  for _ in range(sample_count - 1):
    candidate_priority = base_priority + rng.normal(
        loc=0.0,
        scale=noise_std,
        size=base_priority.shape,
    ).astype(np.float32)
    candidate_schedule = evaluate_priority(candidate_priority, graph_data)
    candidate_makespan = float(candidate_schedule["makespan"])
    if candidate_makespan < best_makespan:
      best_makespan = candidate_makespan

  return {
      "base_makespan": best_schedule["makespan"],
      "best_makespan": best_makespan,
      "improvement": float(best_schedule["makespan"] - best_makespan),
  }


def mean_makespan_for_dataset(dataset_path, sample_count, noise_std, seed):
  dataset = DAGPriorityDataset(
      data_file=str(dataset_path),
      split="eval",
      teacher_selection="first",
  )
  best_values = []
  base_values = []
  teacher_values = []
  for idx in range(len(dataset)):
    _, graph_data, _ = dataset[idx]
    result = heft_noisy_best_of_k(graph_data, sample_count=sample_count, noise_std=noise_std, seed=seed)
    base_values.append(float(result["base_makespan"]))
    best_values.append(float(result["best_makespan"]))
    if hasattr(graph_data, "teacher_makespan"):
      teacher_values.append(float(graph_data.teacher_makespan.reshape(-1)[0].item()))
  return {
      "base_mean": float(np.mean(np.asarray(base_values, dtype=np.float64))),
      "best_mean": float(np.mean(np.asarray(best_values, dtype=np.float64))),
      "improvement_mean": float(np.mean(np.asarray(base_values, dtype=np.float64) - np.asarray(best_values, dtype=np.float64))),
      "teacher_mean": float(np.mean(np.asarray(teacher_values, dtype=np.float64))) if teacher_values else None,
  }


def main():
  parser = ArgumentParser(description="Evaluate HEFT + Gaussian top-k reranking.")
  parser.add_argument("--validation_split", type=str, default="data/dag_priority_synth_hard_multi/val.json")
  parser.add_argument("--test_split", type=str, default="data/dag_priority_synth_hard_multi/test.json")
  parser.add_argument("--ks", type=int, nargs="+", default=[8, 16, 32])
  parser.add_argument("--stds", type=float, nargs="+", default=[0.03, 0.05, 0.10, 0.15, 0.20, 0.30])
  parser.add_argument("--seed", type=int, default=7)
  parser.add_argument("--output_json", type=str, default="docs/dag_priority_heft_topk_noise.json")
  parser.add_argument("--output_md", type=str, default="docs/dag_priority_heft_topk_noise.md")
  args = parser.parse_args()

  validation_split = ROOT / args.validation_split
  test_split = ROOT / args.test_split

  summary = {
      "config": {
          "validation_split": str(validation_split),
          "test_split": str(test_split),
          "seed": int(args.seed),
          "ks": [int(k) for k in args.ks],
          "stds": [float(std) for std in args.stds],
      },
      "results": {},
  }

  for k in args.ks:
    tuning_entries = []
    best_std = None
    best_val = None
    for std in args.stds:
      val_result = mean_makespan_for_dataset(validation_split, sample_count=int(k), noise_std=float(std), seed=int(args.seed))
      tuning_entries.append({
          "std": float(std),
          "val_best_mean": float(val_result["best_mean"]),
      })
      if best_val is None or val_result["best_mean"] < best_val:
        best_val = float(val_result["best_mean"])
        best_std = float(std)

    test_result = mean_makespan_for_dataset(test_split, sample_count=int(k), noise_std=float(best_std), seed=int(args.seed))
    gap = None
    if test_result["teacher_mean"] is not None:
      gap = float(test_result["best_mean"] - test_result["teacher_mean"])
    summary["results"][str(k)] = {
        "best_std": float(best_std),
        "validation_tuning": tuning_entries,
        "test": {
            "heft_mean": float(test_result["base_mean"]),
            "heft_noisy_best_of_k_mean": float(test_result["best_mean"]),
            "teacher_mean": test_result["teacher_mean"],
            "gap_vs_teacher": gap,
            "mean_improvement_over_heft": float(test_result["improvement_mean"]),
        },
    }

  output_json = ROOT / args.output_json
  output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

  lines = [
      "# HEFT + Gaussian Top-K Reranking",
      "",
      "## Setup",
      "",
      f"- Validation split: `{args.validation_split}`",
      f"- Test split: `{args.test_split}`",
      f"- Seed: `{args.seed}`",
      f"- K values: `{', '.join(str(k) for k in args.ks)}`",
      f"- Std sweep: `{', '.join(f'{std:.2f}' for std in args.stds)}`",
      "",
  ]

  for k in args.ks:
    entry = summary["results"][str(k)]
    test = entry["test"]
    lines.extend([
        f"## K={k}",
        "",
        f"- Best validation std: `{entry['best_std']:.2f}`",
        f"- Test HEFT mean makespan: `{test['heft_mean']:.4f}`",
        f"- Test HEFT best-of-{k} mean makespan: `{test['heft_noisy_best_of_k_mean']:.4f}`",
        f"- Mean improvement over HEFT: `{test['mean_improvement_over_heft']:.4f}`",
        f"- Teacher mean makespan: `{test['teacher_mean']:.4f}`",
        f"- Gap vs teacher: `{test['gap_vs_teacher']:+.4f}`",
        "",
    ])

  output_md = ROOT / args.output_md
  output_md.write_text("\n".join(lines), encoding="utf-8")
  print(f"Saved {output_json}")
  print(f"Saved {output_md}")


if __name__ == "__main__":
  main()
