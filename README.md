# DAG Priority Diffusion Scheduling

This repository is now trimmed to the DAG scheduling main line built on top of the original DIFUSCO codebase. The focus is continuous node-priority learning, Gaussian diffusion refinement, precedence-aware decoding, and heterogeneous makespan evaluation.

## Setup

```bash
conda env create -f environment.yml
conda activate difusco
```

## Codebase Structure

- `difusco/train.py`: DAG training and evaluation entrypoint
- `difusco/pl_dag_priority_model.py`: baseline DAG priority regression model
- `difusco/pl_dag_priority_diffusion_model.py`: diffusion refiner with proposal and value heads
- `difusco/co_datasets/dag_priority_dataset.py`: DAG dataset loader and feature construction
- `difusco/utils/dag_scheduling_utils.py`: ready-set decoding, EFT scheduling, and HEFT-style baselines
- `difusco/utils/dag_teacher_utils.py`: teacher order and priority helpers

## Data

- synthetic DAG datasets live under `data/dag_priority_*`
- external DAG benchmarks live under `data/external_ccr0.2_n20q8`
- generation script: `data/generate_dag_priority_synth.py`

## Training

Baseline:

```bash
cd difusco
python train.py \
  --task dag_priority \
  --storage_path .. \
  --training_split data/dag_priority_synth/train.json \
  --validation_split data/dag_priority_synth/val.json \
  --test_split data/dag_priority_synth/test.json \
  --do_train --do_test
```

Diffusion:

```bash
cd difusco
python train.py \
  --task dag_priority_diffusion \
  --storage_path .. \
  --training_split data/dag_priority_synth/train.json \
  --validation_split data/dag_priority_synth/val.json \
  --test_split data/dag_priority_synth/test.json \
  --do_train --do_test
```

## Docs

Start with:

- `docs/dag_priority_diffusion_design.md`
- `docs/dag_priority_data_format.md`
- `docs/dag_priority_diffusion_necessity.md`

## Reference

If this repository is useful, please cite the original DIFUSCO paper that inspired the diffusion setup:

```
@inproceedings{
    sun2023difusco,
    title={{DIFUSCO}: Graph-based Diffusion Solvers for Combinatorial Optimization},
    author={Zhiqing Sun and Yiming Yang},
    booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
    year={2023},
    url={https://openreview.net/forum?id=JV8Ff0lgVV}
}
```
