import copy
import json
import sys
from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "difusco"))

from co_datasets.dag_priority_dataset import DAGPriorityDataset  # noqa: E402
from pl_dag_priority_diffusion_model import DAGPriorityDiffusionModel  # noqa: E402
from pl_dag_priority_model import DAGPriorityModel  # noqa: E402
from utils.dag_scheduling_utils import priority_to_schedule, run_heft_schedule  # noqa: E402
from utils.dag_teacher_utils import priority_from_order  # noqa: E402


def build_model_args(task, dataset_path, hidden_dim, n_layers):
  return Namespace(
      task=task,
      storage_path=str(ROOT),
      training_split=str(dataset_path),
      validation_split=str(dataset_path),
      test_split=str(dataset_path),
      validation_examples=1,
      batch_size=1,
      num_epochs=1,
      learning_rate=1e-4,
      weight_decay=0.0,
      lr_scheduler="constant",
      num_workers=0,
      fp16=False,
      diffusion_type="gaussian",
      diffusion_schedule="linear",
      diffusion_steps=50,
      inference_diffusion_steps=20,
      inference_schedule="linear",
      inference_trick="ddim",
      sequential_sampling=1,
      parallel_sampling=1,
      n_layers=n_layers,
      hidden_dim=hidden_dim,
      dag_teacher_order_key="teacher_order",
      dag_teacher_priority_key="teacher_priority",
      dag_value_loss_weight=1.0,
      dag_rank_loss_weight=1.0,
      dag_precedence_loss_weight=0.1,
      dag_precedence_margin=0.05,
      dag_pairwise_sample_size=2048,
      dag_train_teacher_mode="first",
      dag_best_of_k_samples=1,
      dag_best_of_k_noise_std=0.0,
      dag_best_of_k_seed=0,
      dag_proposal_loss_weight=1.0,
      dag_refine_with_proposal=False,
      dag_refine_start_step=25,
      dag_refine_noise_scale=1.0,
      dag_skip_denoise=False,
      project_name="dag_priority_best_known_teacher_build",
      wandb_entity=None,
      wandb_logger_name=None,
      disable_wandb=True,
      resume_id=None,
      ckpt_path=None,
      resume_weight_only=False,
      do_train=False,
      do_test=False,
      do_valid_only=False,
  )


def load_model(model_class, args, checkpoint_path, device):
  model = model_class(param_args=args)
  checkpoint = torch.load(checkpoint_path, map_location=device)
  model.load_state_dict(checkpoint["state_dict"], strict=True)
  model.eval()
  model.to(device)
  return model


def load_records(path):
  payload = json.loads(Path(path).read_text(encoding="utf-8"))
  if isinstance(payload, dict) and isinstance(payload.get("records"), list):
    return payload
  if isinstance(payload, list):
    return {"records": payload}
  raise ValueError(f"Unsupported dataset payload in {path}")


def schedule_from_priority(priority, graph_data):
  edge_index_np = graph_data.edge_index.detach().cpu().numpy()
  machine_costs_np = graph_data.machine_costs.detach().cpu().numpy()
  comm_costs_np = graph_data.comm_costs.detach().cpu().numpy() if hasattr(graph_data, "comm_costs") else None
  return priority_to_schedule(
      np.asarray(priority, dtype=np.float32),
      edge_index_np,
      machine_costs=machine_costs_np,
      comm_costs=comm_costs_np,
  )


def build_candidate(label, priority, graph_data):
  priority = np.asarray(priority, dtype=np.float32).reshape(-1)
  schedule = schedule_from_priority(priority, graph_data)
  return {
      "label": label,
      "priority": priority,
      "order": np.asarray(schedule["order"], dtype=np.int64),
      "makespan": float(schedule["makespan"]),
      "correction_ratio": float(schedule.get("correction_ratio", 0.0)),
  }


def best_candidate(label, candidate_priorities, graph_data):
  candidates = [build_candidate(label, priority, graph_data) for priority in candidate_priorities]
  best = candidates[0]
  for candidate in candidates[1:]:
    if candidate["makespan"] < best["makespan"]:
      best = candidate
  return best


def noisy_gnn_candidates(model, graph_data, sample_count, noise_std, seed):
  with torch.no_grad():
    scores = model.forward(graph_data).detach().cpu().numpy().astype(np.float32)
  if sample_count <= 1 or noise_std <= 0.0:
    return [scores]

  num_nodes = int(graph_data.x.shape[0])
  base_seed = int(seed + 1009 * num_nodes + 9176 * graph_data.edge_index.shape[1])
  rng = np.random.default_rng(base_seed)
  candidates = [scores]
  for _ in range(sample_count - 1):
    candidates.append(scores + rng.normal(loc=0.0, scale=noise_std, size=scores.shape).astype(np.float32))
  return candidates


def diffusion_candidates(model, graph_data, sample_count, seed):
  model.args.dag_best_of_k_samples = int(sample_count)
  model.args.dag_best_of_k_seed = int(seed)
  model.args.dag_refine_with_proposal = True
  model.args.dag_skip_denoise = False
  with torch.no_grad():
    return [np.asarray(candidate, dtype=np.float32) for candidate in model._sample_candidate_priorities(graph_data)]


def dedupe_and_sort_method_winners(candidates):
  deduped = []
  seen = set()
  for candidate in sorted(candidates, key=lambda item: (item["makespan"], item["label"])):
    key = tuple(candidate["order"].tolist())
    if key in seen:
      continue
    seen.add(key)
    deduped.append(candidate)
  return deduped


def preserve_teacher_fields(record):
  for key in [
      "teacher_order",
      "teacher_orders",
      "teacher_makespan",
      "teacher_makespans",
      "teacher_priority",
      "teacher_priorities",
  ]:
    if key in record and f"canonical_{key}" not in record:
      record[f"canonical_{key}"] = copy.deepcopy(record[key])


def build_best_known_record(record,
                            graph_data,
                            baseline_model,
                            diffusion_model,
                            noisy_k,
                            noisy_std,
                            hybrid_total_k,
                            hybrid_noisy_k,
                            seed):
  edge_index_np = graph_data.edge_index.detach().cpu().numpy()
  machine_costs_np = graph_data.machine_costs.detach().cpu().numpy()
  comm_costs_np = graph_data.comm_costs.detach().cpu().numpy() if hasattr(graph_data, "comm_costs") else None
  num_nodes = int(graph_data.x.shape[0])

  heft_schedule = run_heft_schedule(edge_index_np, machine_costs_np, comm_costs_np)
  heft_candidate = build_candidate(
      "heft",
      priority_from_order(heft_schedule["order"], num_nodes),
      graph_data,
  )

  noisy_priorities = noisy_gnn_candidates(
      baseline_model,
      graph_data,
      sample_count=noisy_k,
      noise_std=noisy_std,
      seed=seed,
  )
  noisy_candidate = best_candidate(f"noisy_gnn_k{noisy_k}", noisy_priorities[:noisy_k], graph_data)

  hybrid_diffusion_k = max(hybrid_total_k - hybrid_noisy_k, 0)
  diffusion_priorities = diffusion_candidates(
      diffusion_model,
      graph_data,
      sample_count=max(hybrid_diffusion_k, 1),
      seed=seed,
  ) if hybrid_diffusion_k > 0 else []
  hybrid_pool = noisy_priorities[:hybrid_noisy_k] + diffusion_priorities[:hybrid_diffusion_k]
  hybrid_candidate = best_candidate(f"hybrid_k{hybrid_total_k}", hybrid_pool, graph_data)

  method_winners = dedupe_and_sort_method_winners([heft_candidate, noisy_candidate, hybrid_candidate])

  updated = copy.deepcopy(record)
  preserve_teacher_fields(updated)
  updated["teacher_order"] = method_winners[0]["order"].tolist()
  updated["teacher_orders"] = [candidate["order"].tolist() for candidate in method_winners]
  updated["teacher_makespan"] = float(method_winners[0]["makespan"])
  updated["teacher_makespans"] = [float(candidate["makespan"]) for candidate in method_winners]
  updated["best_known_teacher_labels"] = [candidate["label"] for candidate in method_winners]
  updated["best_known_teacher_count"] = int(len(method_winners))
  updated["best_known_teacher_source_makespans"] = {
      candidate["label"]: float(candidate["makespan"])
      for candidate in [heft_candidate, noisy_candidate, hybrid_candidate]
  }
  updated["best_known_teacher_source_orders"] = {
      candidate["label"]: candidate["order"].tolist()
      for candidate in [heft_candidate, noisy_candidate, hybrid_candidate]
  }
  updated["best_known_teacher_source_correction_ratios"] = {
      candidate["label"]: float(candidate["correction_ratio"])
      for candidate in [heft_candidate, noisy_candidate, hybrid_candidate]
  }
  updated["best_known_teacher_improvement_vs_canonical"] = float(
      float(updated.get("canonical_teacher_makespan", updated["teacher_makespan"])) - updated["teacher_makespan"]
  )

  summary = {
      "winner_label": method_winners[0]["label"],
      "winner_makespan": float(method_winners[0]["makespan"]),
      "canonical_makespan": float(updated.get("canonical_teacher_makespan", updated["teacher_makespan"])),
      "teacher_count": int(len(method_winners)),
      "source_makespans": {
          "heft": float(heft_candidate["makespan"]),
          f"noisy_gnn_k{noisy_k}": float(noisy_candidate["makespan"]),
          f"hybrid_k{hybrid_total_k}": float(hybrid_candidate["makespan"]),
      },
  }
  return updated, summary


def build_split(input_path,
                output_path,
                baseline_model,
                diffusion_model,
                noisy_k,
                noisy_std,
                hybrid_total_k,
                hybrid_noisy_k,
                seed):
  payload = load_records(input_path)
  dataset = DAGPriorityDataset(
      data_file=str(input_path),
      split="build",
      teacher_selection="first",
      teacher_order_key="teacher_order",
      teacher_priority_key="teacher_priority",
  )

  records = []
  summaries = []
  winner_counter = Counter()
  teacher_counts = Counter()
  total_improvement = 0.0

  for index, raw_record in enumerate(payload["records"]):
    _, graph_data, _ = dataset[index]
    graph_data = graph_data.to("cpu")
    updated_record, summary = build_best_known_record(
        raw_record,
        graph_data,
        baseline_model=baseline_model,
        diffusion_model=diffusion_model,
        noisy_k=noisy_k,
        noisy_std=noisy_std,
        hybrid_total_k=hybrid_total_k,
        hybrid_noisy_k=hybrid_noisy_k,
        seed=seed,
    )
    records.append(updated_record)
    summaries.append(summary)
    winner_counter.update([summary["winner_label"]])
    teacher_counts.update([summary["teacher_count"]])
    total_improvement += float(summary["canonical_makespan"] - summary["winner_makespan"])

  base_metadata = dict(payload.get("metadata", {})) if isinstance(payload.get("metadata"), dict) else {}
  base_metadata["best_known_builder"] = {
      "noisy_k": int(noisy_k),
      "noisy_std": float(noisy_std),
      "hybrid_total_k": int(hybrid_total_k),
      "hybrid_noisy_k": int(hybrid_noisy_k),
      "hybrid_diffusion_k": int(max(hybrid_total_k - hybrid_noisy_k, 0)),
      "seed": int(seed),
  }
  output_payload = dict(payload)
  output_payload["records"] = records
  output_payload["metadata"] = base_metadata

  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(json.dumps(output_payload, ensure_ascii=False), encoding="utf-8")

  return {
      "input_path": str(input_path),
      "output_path": str(output_path),
      "record_count": len(records),
      "winner_counts": dict(winner_counter),
      "teacher_count_distribution": dict(teacher_counts),
      "mean_improvement_vs_canonical": float(total_improvement / max(len(records), 1)),
      "examples": summaries[:5],
  }


def parse_args():
  parser = ArgumentParser(description="Build best-known teacher DAG priority datasets.")
  parser.add_argument("--input-dir", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--baseline-ckpt", type=Path, required=True)
  parser.add_argument("--diffusion-ckpt", type=Path, required=True)
  parser.add_argument("--hidden-dim", type=int, default=64)
  parser.add_argument("--n-layers", type=int, default=4)
  parser.add_argument("--noisy-k", type=int, default=32)
  parser.add_argument("--noisy-std", type=float, default=0.1)
  parser.add_argument("--hybrid-total-k", type=int, default=32)
  parser.add_argument("--hybrid-noisy-k", type=int, default=16)
  parser.add_argument("--inference-diffusion-steps", type=int, default=20)
  parser.add_argument("--refine-start-step", type=int, default=25)
  parser.add_argument("--refine-noise-scale", type=float, default=1.0)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
  parser.add_argument("--summary-path", type=Path, default=None)
  return parser.parse_args()


def main():
  args = parse_args()
  device = torch.device("cpu")
  torch.set_grad_enabled(False)

  reference_dataset_path = args.input_dir / f"{args.splits[0]}.json"
  baseline_args = build_model_args(
      task="dag_priority",
      dataset_path=reference_dataset_path,
      hidden_dim=args.hidden_dim,
      n_layers=args.n_layers,
  )
  baseline_args.dag_best_of_k_noise_std = args.noisy_std

  diffusion_args = build_model_args(
      task="dag_priority_diffusion",
      dataset_path=reference_dataset_path,
      hidden_dim=args.hidden_dim,
      n_layers=args.n_layers,
  )
  diffusion_args.inference_diffusion_steps = args.inference_diffusion_steps
  diffusion_args.dag_refine_start_step = args.refine_start_step
  diffusion_args.dag_refine_noise_scale = args.refine_noise_scale
  diffusion_args.dag_refine_with_proposal = True

  baseline_model = load_model(DAGPriorityModel, baseline_args, args.baseline_ckpt, device)
  diffusion_model = load_model(DAGPriorityDiffusionModel, diffusion_args, args.diffusion_ckpt, device)

  split_summaries = {}
  for split in args.splits:
    input_path = args.input_dir / f"{split}.json"
    output_path = args.output_dir / f"{split}.json"
    split_summary = build_split(
        input_path=input_path,
        output_path=output_path,
        baseline_model=baseline_model,
        diffusion_model=diffusion_model,
        noisy_k=args.noisy_k,
        noisy_std=args.noisy_std,
        hybrid_total_k=args.hybrid_total_k,
        hybrid_noisy_k=args.hybrid_noisy_k,
        seed=args.seed,
    )
    split_summaries[split] = split_summary
    print(f"[{split}] winners={split_summary['winner_counts']} mean_improvement={split_summary['mean_improvement_vs_canonical']:.4f}")

  if args.summary_path is not None:
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_path.write_text(
        json.dumps(
            {
                "input_dir": str(args.input_dir),
                "output_dir": str(args.output_dir),
                "baseline_ckpt": str(args.baseline_ckpt),
                "diffusion_ckpt": str(args.diffusion_ckpt),
                "params": {
                    "noisy_k": int(args.noisy_k),
                    "noisy_std": float(args.noisy_std),
                    "hybrid_total_k": int(args.hybrid_total_k),
                    "hybrid_noisy_k": int(args.hybrid_noisy_k),
                    "inference_diffusion_steps": int(args.inference_diffusion_steps),
                    "refine_start_step": int(args.refine_start_step),
                    "refine_noise_scale": float(args.refine_noise_scale),
                    "seed": int(args.seed),
                },
                "splits": split_summaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
  main()
