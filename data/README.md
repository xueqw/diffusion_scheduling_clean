# Data

This repository now keeps only DAG scheduling datasets and generators.

## Synthetic DAG datasets

The `dag_priority_*` directories contain `train.json`, `val.json`, and `test.json` splits for DAG priority learning and diffusion experiments.

Common variants:

- `dag_priority_synth`
- `dag_priority_synth_hard`
- `dag_priority_synth_hard_multi`
- `dag_priority_synth_ood_harder`

## External benchmark

- `external_ccr0.2_n20q8`

## Generation

Use `generate_dag_priority_synth.py` to create synthetic DAG scheduling data.
