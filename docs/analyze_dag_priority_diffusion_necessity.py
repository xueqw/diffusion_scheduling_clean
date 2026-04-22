import json
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "difusco"))

from co_datasets.dag_priority_dataset import DAGPriorityDataset  # noqa: E402
from pl_dag_priority_diffusion_model import DAGPriorityDiffusionModel  # noqa: E402
from pl_dag_priority_model import DAGPriorityModel  # noqa: E402
from utils.dag_scheduling_utils import priority_to_schedule  # noqa: E402


def build_model_args(task, dataset_path, validation_examples, hidden_dim, n_layers):
    return Namespace(
        task=task,
        storage_path=str(ROOT),
        training_split=str(dataset_path),
        validation_split=str(dataset_path),
        test_split=str(dataset_path),
        validation_examples=validation_examples,
        batch_size=8,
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
        project_name="dag_priority_necessity_analysis",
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


def graph_to_device(graph_data, device):
    return graph_data.to(device)


def schedule_from_priority(priority, graph_data):
    edge_index_np = graph_data.edge_index.detach().cpu().numpy()
    machine_costs_np = graph_data.machine_costs.detach().cpu().numpy() if hasattr(graph_data, "machine_costs") else None
    comm_costs_np = graph_data.comm_costs.detach().cpu().numpy() if hasattr(graph_data, "comm_costs") else None
    return priority_to_schedule(
        np.asarray(priority, dtype=np.float32),
        edge_index_np,
        machine_costs=machine_costs_np,
        comm_costs=comm_costs_np,
    )


def best_candidate(candidate_priorities, graph_data):
    best_index = 0
    best_priority = np.asarray(candidate_priorities[0], dtype=np.float32)
    best_schedule = schedule_from_priority(best_priority, graph_data)
    for index, candidate in enumerate(candidate_priorities[1:], start=1):
      candidate = np.asarray(candidate, dtype=np.float32)
      schedule = schedule_from_priority(candidate, graph_data)
      if schedule["makespan"] < best_schedule["makespan"]:
        best_index = index
        best_priority = candidate
        best_schedule = schedule
    return {
        "index": int(best_index),
        "priority": best_priority,
        "schedule": best_schedule,
    }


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


def diffusion_candidates(model, graph_data, sample_count, seed, skip_denoise=False):
    model.args.dag_best_of_k_samples = int(sample_count)
    model.args.dag_best_of_k_seed = int(seed)
    model.args.dag_refine_with_proposal = True
    model.args.dag_skip_denoise = bool(skip_denoise)
    with torch.no_grad():
        return [np.asarray(candidate, dtype=np.float32) for candidate in model._sample_candidate_priorities(graph_data)]


def compare_values(left, right):
    if abs(left - right) < 1e-8:
        return "tie"
    return "left" if left < right else "right"


def finalize_group(records, teacher_values):
    makespans = np.asarray([record["makespan"] for record in records], dtype=np.float64)
    gaps = makespans - np.asarray(teacher_values, dtype=np.float64)
    return {
        "makespan_mean": float(makespans.mean()),
        "makespan_std": float(makespans.std()),
        "gap_mean": float(gaps.mean()),
        "gap_std": float(gaps.std()),
    }


def summarize_pairwise(left_values, right_values):
    left_values = np.asarray(left_values, dtype=np.float64)
    right_values = np.asarray(right_values, dtype=np.float64)
    wins_left = float(np.mean(left_values < right_values))
    wins_right = float(np.mean(left_values > right_values))
    ties = float(np.mean(np.isclose(left_values, right_values)))
    return {
        "left_win_rate": wins_left,
        "right_win_rate": wins_right,
        "tie_rate": ties,
        "left_minus_right_mean": float(np.mean(left_values - right_values)),
        "abs_margin_mean": float(np.mean(np.abs(left_values - right_values))),
    }


def run_analysis(args):
    device = torch.device("cpu")
    torch.set_grad_enabled(False)

    dataset = DAGPriorityDataset(
        data_file=str(args.dataset),
        split="test",
        teacher_selection="first",
        teacher_order_key="teacher_order",
        teacher_priority_key="teacher_priority",
    )

    baseline_args = build_model_args(
        task="dag_priority",
        dataset_path=args.dataset,
        validation_examples=len(dataset),
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
    )
    baseline_args.dag_best_of_k_noise_std = args.noisy_gnn_noise_std

    diffusion_args = build_model_args(
        task="dag_priority_diffusion",
        dataset_path=args.dataset,
        validation_examples=len(dataset),
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
    )
    diffusion_args.inference_diffusion_steps = args.inference_diffusion_steps
    diffusion_args.dag_refine_start_step = args.refine_start_step
    diffusion_args.dag_refine_noise_scale = args.refine_noise_scale

    baseline_model = load_model(DAGPriorityModel, baseline_args, args.baseline_ckpt, device)
    diffusion_model = load_model(DAGPriorityDiffusionModel, diffusion_args, args.diffusion_ckpt, device)

    max_k = max(args.k_values)
    fair_k_values = [value for value in args.k_values if value % 2 == 0]

    comparison = {str(k): [] for k in args.k_values}
    hybrid = {str(k): [] for k in fair_k_values}
    matched = {str(k): [] for k in args.k_values}
    teacher_values = []

    for item in dataset:
        _, graph_data, _ = item
        graph_data = graph_to_device(graph_data, device)
        teacher_makespan = float(graph_data.teacher_makespan.reshape(-1)[0].item()) if hasattr(graph_data, "teacher_makespan") else np.nan
        teacher_values.append(teacher_makespan)

        noisy_candidates = noisy_gnn_candidates(
            baseline_model,
            graph_data,
            sample_count=max_k,
            noise_std=args.noisy_gnn_noise_std,
            seed=args.seed,
        )
        refiner_candidates = diffusion_candidates(
            diffusion_model,
            graph_data,
            sample_count=max_k,
            seed=args.seed,
            skip_denoise=False,
        )
        no_denoise_candidates = diffusion_candidates(
            diffusion_model,
            graph_data,
            sample_count=max_k,
            seed=args.seed,
            skip_denoise=True,
        )

        for k in args.k_values:
            noisy_best = best_candidate(noisy_candidates[:k], graph_data)
            refiner_best = best_candidate(refiner_candidates[:k], graph_data)
            nodenoise_best = best_candidate(no_denoise_candidates[:k], graph_data)
            comparison[str(k)].append({
                "teacher_makespan": teacher_makespan,
                "noisy_gnn_makespan": float(noisy_best["schedule"]["makespan"]),
                "diffusion_makespan": float(refiner_best["schedule"]["makespan"]),
                "winner": compare_values(
                    float(refiner_best["schedule"]["makespan"]),
                    float(noisy_best["schedule"]["makespan"]),
                ),
            })
            matched[str(k)].append({
                "teacher_makespan": teacher_makespan,
                "diffusion_makespan": float(refiner_best["schedule"]["makespan"]),
                "no_denoise_makespan": float(nodenoise_best["schedule"]["makespan"]),
                "winner": compare_values(
                    float(refiner_best["schedule"]["makespan"]),
                    float(nodenoise_best["schedule"]["makespan"]),
                ),
            })

        for k in fair_k_values:
            half_k = k // 2
            hybrid_candidates = noisy_candidates[:half_k] + refiner_candidates[:half_k]
            hybrid_best = best_candidate(hybrid_candidates, graph_data)
            hybrid_source = "noisy_gnn" if hybrid_best["index"] < half_k else "diffusion"
            noisy_best = best_candidate(noisy_candidates[:k], graph_data)
            refiner_best = best_candidate(refiner_candidates[:k], graph_data)
            hybrid[str(k)].append({
                "teacher_makespan": teacher_makespan,
                "hybrid_makespan": float(hybrid_best["schedule"]["makespan"]),
                "noisy_gnn_makespan": float(noisy_best["schedule"]["makespan"]),
                "diffusion_makespan": float(refiner_best["schedule"]["makespan"]),
                "winner_vs_noisy": compare_values(
                    float(hybrid_best["schedule"]["makespan"]),
                    float(noisy_best["schedule"]["makespan"]),
                ),
                "winner_vs_diffusion": compare_values(
                    float(hybrid_best["schedule"]["makespan"]),
                    float(refiner_best["schedule"]["makespan"]),
                ),
                "winner_source": hybrid_source,
            })

    summary = {
        "config": {
            "dataset": str(args.dataset),
            "baseline_ckpt": str(args.baseline_ckpt),
            "diffusion_ckpt": str(args.diffusion_ckpt),
            "k_values": [int(value) for value in args.k_values],
            "seed": int(args.seed),
            "noisy_gnn_noise_std": float(args.noisy_gnn_noise_std),
            "inference_diffusion_steps": int(args.inference_diffusion_steps),
            "refine_start_step": int(args.refine_start_step),
            "refine_noise_scale": float(args.refine_noise_scale),
        },
        "teacher_makespan_mean": float(np.mean(np.asarray(teacher_values, dtype=np.float64))),
        "diffusion_vs_noisy_gnn": {},
        "hybrid_complementarity": {},
        "matched_denoise": {},
    }

    for k, records in comparison.items():
        noisy_values = [record["noisy_gnn_makespan"] for record in records]
        diffusion_values = [record["diffusion_makespan"] for record in records]
        summary["diffusion_vs_noisy_gnn"][k] = {
            "noisy_gnn": finalize_group(
                [{"makespan": value} for value in noisy_values],
                teacher_values,
            ),
            "diffusion": finalize_group(
                [{"makespan": value} for value in diffusion_values],
                teacher_values,
            ),
            "pairwise": summarize_pairwise(
                diffusion_values,
                noisy_values,
            ),
        }

    for k, records in hybrid.items():
        hybrid_values = [record["hybrid_makespan"] for record in records]
        noisy_values = [record["noisy_gnn_makespan"] for record in records]
        diffusion_values = [record["diffusion_makespan"] for record in records]
        summary["hybrid_complementarity"][k] = {
            "hybrid": finalize_group(
                [{"makespan": value} for value in hybrid_values],
                teacher_values,
            ),
            "pairwise_vs_noisy": summarize_pairwise(hybrid_values, noisy_values),
            "pairwise_vs_diffusion": summarize_pairwise(hybrid_values, diffusion_values),
            "winner_source_diffusion_rate": float(np.mean([record["winner_source"] == "diffusion" for record in records])),
            "winner_source_noisy_rate": float(np.mean([record["winner_source"] == "noisy_gnn" for record in records])),
        }

    for k, records in matched.items():
        diffusion_values = [record["diffusion_makespan"] for record in records]
        nodenoise_values = [record["no_denoise_makespan"] for record in records]
        summary["matched_denoise"][k] = {
            "diffusion": finalize_group(
                [{"makespan": value} for value in diffusion_values],
                teacher_values,
            ),
            "no_denoise": finalize_group(
                [{"makespan": value} for value in nodenoise_values],
                teacher_values,
            ),
            "pairwise": summarize_pairwise(
                diffusion_values,
                nodenoise_values,
            ),
        }

    return summary


def render_markdown(summary):
    lines = []
    lines.append("# Diffusion Necessity Analysis")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- dataset: `{summary['config']['dataset']}`")
    lines.append(f"- baseline checkpoint: `{summary['config']['baseline_ckpt']}`")
    lines.append(f"- diffusion checkpoint: `{summary['config']['diffusion_ckpt']}`")
    lines.append(f"- seed: `{summary['config']['seed']}`")
    lines.append(f"- teacher mean makespan: `{summary['teacher_makespan_mean']:.4f}`")
    lines.append("")
    lines.append("## Diffusion vs noisy-GNN")
    lines.append("")
    for k, payload in summary["diffusion_vs_noisy_gnn"].items():
        lines.append(f"### K = {k}")
        lines.append("")
        lines.append(f"- noisy-GNN makespan mean: `{payload['noisy_gnn']['makespan_mean']:.4f}`")
        lines.append(f"- diffusion makespan mean: `{payload['diffusion']['makespan_mean']:.4f}`")
        lines.append(f"- diffusion win rate: `{payload['pairwise']['left_win_rate']:.4f}`")
        lines.append(f"- noisy-GNN win rate: `{payload['pairwise']['right_win_rate']:.4f}`")
        lines.append(f"- tie rate: `{payload['pairwise']['tie_rate']:.4f}`")
        lines.append(f"- mean diffusion-minus-noisy makespan: `{payload['pairwise']['left_minus_right_mean']:.4f}`")
        lines.append("")
    lines.append("## Hybrid complementarity")
    lines.append("")
    for k, payload in summary["hybrid_complementarity"].items():
        lines.append(f"### K = {k} total budget (`{int(k)//2}+{int(k)//2}`)")
        lines.append("")
        lines.append(f"- hybrid makespan mean: `{payload['hybrid']['makespan_mean']:.4f}`")
        lines.append(f"- hybrid win rate vs noisy-GNN: `{payload['pairwise_vs_noisy']['left_win_rate']:.4f}`")
        lines.append(f"- hybrid win rate vs diffusion: `{payload['pairwise_vs_diffusion']['left_win_rate']:.4f}`")
        lines.append(f"- winner source diffusion rate: `{payload['winner_source_diffusion_rate']:.4f}`")
        lines.append(f"- winner source noisy-GNN rate: `{payload['winner_source_noisy_rate']:.4f}`")
        lines.append("")
    lines.append("## Matched denoise test")
    lines.append("")
    for k, payload in summary["matched_denoise"].items():
        lines.append(f"### K = {k}")
        lines.append("")
        lines.append(f"- diffusion makespan mean: `{payload['diffusion']['makespan_mean']:.4f}`")
        lines.append(f"- no-denoise makespan mean: `{payload['no_denoise']['makespan_mean']:.4f}`")
        lines.append(f"- diffusion win rate: `{payload['pairwise']['left_win_rate']:.4f}`")
        lines.append(f"- no-denoise win rate: `{payload['pairwise']['right_win_rate']:.4f}`")
        lines.append(f"- tie rate: `{payload['pairwise']['tie_rate']:.4f}`")
        lines.append(f"- mean diffusion-minus-no-denoise makespan: `{payload['pairwise']['left_minus_right_mean']:.4f}`")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "dag_priority_synth_hard_multi" / "test.json")
    parser.add_argument("--baseline_ckpt", type=Path, default=ROOT / "models" / "dag_priority_hard_multi_first" / "0" / "checkpoints" / "epoch=7-step=320.ckpt")
    parser.add_argument("--diffusion_ckpt", type=Path, default=ROOT / "models" / "dag_priority_diffusion_refiner_hard_first_e6" / "0" / "checkpoints" / "epoch=4-step=200.ckpt")
    parser.add_argument("--output_json", type=Path, default=ROOT / "docs" / "dag_priority_diffusion_necessity.json")
    parser.add_argument("--output_md", type=Path, default=ROOT / "docs" / "dag_priority_diffusion_necessity.md")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k_values", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--noisy_gnn_noise_std", type=float, default=0.10)
    parser.add_argument("--inference_diffusion_steps", type=int, default=20)
    parser.add_argument("--refine_start_step", type=int, default=25)
    parser.add_argument("--refine_noise_scale", type=float, default=1.0)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=4)
    args = parser.parse_args()

    summary = run_analysis(args)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.output_md.write_text(render_markdown(summary), encoding="utf-8")
    print(f"Saved {args.output_json}")
    print(f"Saved {args.output_md}")


if __name__ == "__main__":
    main()
