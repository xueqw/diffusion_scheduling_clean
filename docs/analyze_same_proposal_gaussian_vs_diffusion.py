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
from utils.dag_scheduling_utils import priority_to_schedule  # noqa: E402


def build_model_args(dataset_path, validation_examples, hidden_dim, n_layers):
    return Namespace(
        task="dag_priority_diffusion",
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
        dag_refine_with_proposal=True,
        dag_refine_start_step=25,
        dag_refine_noise_scale=1.0,
        dag_skip_denoise=False,
        project_name="dag_priority_same_proposal_analysis",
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


def load_model(args, checkpoint_path, device):
    model = DAGPriorityDiffusionModel(param_args=args)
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


def finalize_group(values, teacher_values):
    makespans = np.asarray(values, dtype=np.float64)
    teacher = np.asarray(teacher_values, dtype=np.float64)
    gaps = makespans - teacher
    return {
        "makespan_mean": float(makespans.mean()),
        "makespan_std": float(makespans.std()),
        "gap_mean": float(gaps.mean()),
        "gap_std": float(gaps.std()),
    }


def summarize_pairwise(left_values, right_values):
    left_values = np.asarray(left_values, dtype=np.float64)
    right_values = np.asarray(right_values, dtype=np.float64)
    return {
        "left_win_rate": float(np.mean(left_values < right_values)),
        "right_win_rate": float(np.mean(left_values > right_values)),
        "tie_rate": float(np.mean(np.isclose(left_values, right_values))),
        "left_minus_right_mean": float(np.mean(left_values - right_values)),
        "abs_margin_mean": float(np.mean(np.abs(left_values - right_values))),
    }


def proposal_priority(model, graph_data):
    edge_attr = graph_data.edge_attr if hasattr(graph_data, "edge_attr") else None
    with torch.no_grad():
        scores = model.proposal_model(
            graph_data.x.float(),
            graph_data.edge_index.long(),
            edge_attr.float() if edge_attr is not None else None,
        )
    return scores.detach().cpu().numpy().astype(np.float32)


def gaussian_candidates(proposal, graph_data, sample_count, seed, noise_std):
    candidates = [np.asarray(proposal, dtype=np.float32)]
    if sample_count <= 1 or noise_std <= 0.0:
        return candidates

    num_nodes = int(graph_data.x.shape[0])
    edge_count = int(graph_data.edge_index.shape[1])
    rng = np.random.default_rng(int(seed + 1009 * num_nodes + 9176 * edge_count))
    for _ in range(sample_count - 1):
        noise = rng.normal(loc=0.0, scale=noise_std, size=proposal.shape).astype(np.float32)
        candidates.append(np.asarray(proposal, dtype=np.float32) + noise)
    return candidates


def diffusion_candidates(model, graph_data, sample_count, seed, skip_denoise):
    model.args.dag_best_of_k_samples = int(sample_count)
    model.args.dag_best_of_k_seed = int(seed)
    model.args.dag_refine_with_proposal = True
    model.args.dag_skip_denoise = bool(skip_denoise)
    with torch.no_grad():
        return [np.asarray(candidate, dtype=np.float32) for candidate in model._sample_candidate_priorities(graph_data)]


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
    model_args = build_model_args(
        dataset_path=args.dataset,
        validation_examples=len(dataset),
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
    )
    model_args.inference_diffusion_steps = args.inference_diffusion_steps
    model_args.dag_refine_start_step = args.refine_start_step
    model_args.dag_refine_noise_scale = args.refine_noise_scale
    model = load_model(model_args, args.diffusion_ckpt, device)

    max_k = max(args.k_values)
    teacher_values = []
    proposal_values = []
    gaussian_records = {str(k): [] for k in args.k_values}
    no_denoise_records = {str(k): [] for k in args.k_values}
    diffusion_records = {str(k): [] for k in args.k_values}

    for _, graph_data, _ in dataset:
        graph_data = graph_to_device(graph_data, device)
        teacher_makespan = float(graph_data.teacher_makespan.reshape(-1)[0].item()) if hasattr(graph_data, "teacher_makespan") else np.nan
        teacher_values.append(teacher_makespan)

        proposal = proposal_priority(model, graph_data)
        proposal_schedule = schedule_from_priority(proposal, graph_data)
        proposal_values.append(float(proposal_schedule["makespan"]))

        gaussian = gaussian_candidates(
            proposal,
            graph_data,
            sample_count=max_k,
            seed=args.seed,
            noise_std=args.gaussian_noise_std,
        )
        no_denoise = diffusion_candidates(
            model,
            graph_data,
            sample_count=max_k,
            seed=args.seed,
            skip_denoise=True,
        )
        diffusion = diffusion_candidates(
            model,
            graph_data,
            sample_count=max_k,
            seed=args.seed,
            skip_denoise=False,
        )

        for k in args.k_values:
            gaussian_best = best_candidate(gaussian[:k], graph_data)
            no_denoise_best = best_candidate(no_denoise[:k], graph_data)
            diffusion_best = best_candidate(diffusion[:k], graph_data)

            gaussian_records[str(k)].append(float(gaussian_best["schedule"]["makespan"]))
            no_denoise_records[str(k)].append(float(no_denoise_best["schedule"]["makespan"]))
            diffusion_records[str(k)].append(float(diffusion_best["schedule"]["makespan"]))

    summary = {
        "config": {
            "dataset": str(args.dataset),
            "diffusion_ckpt": str(args.diffusion_ckpt),
            "seed": int(args.seed),
            "k_values": [int(value) for value in args.k_values],
            "gaussian_noise_std": float(args.gaussian_noise_std),
            "inference_diffusion_steps": int(args.inference_diffusion_steps),
            "refine_start_step": int(args.refine_start_step),
            "refine_noise_scale": float(args.refine_noise_scale),
        },
        "teacher_makespan_mean": float(np.mean(np.asarray(teacher_values, dtype=np.float64))),
        "proposal_only": finalize_group(proposal_values, teacher_values),
        "same_proposal_budget": {},
    }

    for k in args.k_values:
        key = str(k)
        gaussian_values = gaussian_records[key]
        no_denoise_values = no_denoise_records[key]
        diffusion_values = diffusion_records[key]
        summary["same_proposal_budget"][key] = {
            "gaussian": finalize_group(gaussian_values, teacher_values),
            "no_denoise": finalize_group(no_denoise_values, teacher_values),
            "diffusion": finalize_group(diffusion_values, teacher_values),
            "diffusion_vs_gaussian": summarize_pairwise(diffusion_values, gaussian_values),
            "diffusion_vs_no_denoise": summarize_pairwise(diffusion_values, no_denoise_values),
            "gaussian_vs_proposal": summarize_pairwise(gaussian_values, proposal_values),
            "no_denoise_vs_proposal": summarize_pairwise(no_denoise_values, proposal_values),
            "diffusion_vs_proposal": summarize_pairwise(diffusion_values, proposal_values),
        }

    return summary


def render_markdown(summary):
    lines = []
    lines.append("# Same-Proposal Gaussian vs Diffusion")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- dataset: `{summary['config']['dataset']}`")
    lines.append(f"- diffusion checkpoint: `{summary['config']['diffusion_ckpt']}`")
    lines.append(f"- seed: `{summary['config']['seed']}`")
    lines.append(f"- Gaussian noise std: `{summary['config']['gaussian_noise_std']:.4f}`")
    lines.append(f"- teacher mean makespan: `{summary['teacher_makespan_mean']:.4f}`")
    lines.append("")
    lines.append("## Proposal Only")
    lines.append("")
    lines.append(f"- proposal makespan mean: `{summary['proposal_only']['makespan_mean']:.4f}`")
    lines.append(f"- proposal gap mean: `{summary['proposal_only']['gap_mean']:.4f}`")
    lines.append("")
    lines.append("## Same-K Results")
    lines.append("")
    for k, payload in summary["same_proposal_budget"].items():
        lines.append(f"### K = {k}")
        lines.append("")
        lines.append(f"- Gaussian best-of-{k}: `{payload['gaussian']['makespan_mean']:.4f}`")
        lines.append(f"- no-denoise best-of-{k}: `{payload['no_denoise']['makespan_mean']:.4f}`")
        lines.append(f"- diffusion best-of-{k}: `{payload['diffusion']['makespan_mean']:.4f}`")
        lines.append(f"- diffusion-minus-Gaussian: `{payload['diffusion_vs_gaussian']['left_minus_right_mean']:.4f}`")
        lines.append(f"- diffusion-minus-no-denoise: `{payload['diffusion_vs_no_denoise']['left_minus_right_mean']:.4f}`")
        lines.append(f"- Gaussian-minus-proposal: `{payload['gaussian_vs_proposal']['left_minus_right_mean']:.4f}`")
        lines.append(f"- no-denoise-minus-proposal: `{payload['no_denoise_vs_proposal']['left_minus_right_mean']:.4f}`")
        lines.append(f"- diffusion-minus-proposal: `{payload['diffusion_vs_proposal']['left_minus_right_mean']:.4f}`")
        lines.append(f"- diffusion win rate vs Gaussian: `{payload['diffusion_vs_gaussian']['left_win_rate']:.4f}`")
        lines.append(f"- diffusion win rate vs no-denoise: `{payload['diffusion_vs_no_denoise']['left_win_rate']:.4f}`")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "dag_priority_synth_hard_multi" / "test.json")
    parser.add_argument(
        "--diffusion_ckpt",
        type=Path,
        default=ROOT / "models" / "dag_priority_diffusion_refiner_bestknown_random_e6" / "0" / "checkpoints" / "epoch=4-step=200.ckpt",
    )
    parser.add_argument("--output_json", type=Path, default=ROOT / "docs" / "dag_priority_same_proposal_gaussian_vs_diffusion.json")
    parser.add_argument("--output_md", type=Path, default=ROOT / "docs" / "dag_priority_same_proposal_gaussian_vs_diffusion.md")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k_values", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--gaussian_noise_std", type=float, default=0.10)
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
