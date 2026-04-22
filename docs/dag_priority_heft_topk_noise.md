# HEFT + Gaussian Top-K Reranking

## Setup

- Validation split: `data/dag_priority_synth_hard_multi/val.json`
- Test split: `data/dag_priority_synth_hard_multi/test.json`
- Seed: `7`
- K values: `8, 16, 32`
- Std sweep: `0.03, 0.05, 0.10, 0.15, 0.20, 0.30`

## K=8

- Best validation std: `0.30`
- Test HEFT mean makespan: `90.9401`
- Test HEFT best-of-8 mean makespan: `89.9453`
- Mean improvement over HEFT: `0.9948`
- Teacher mean makespan: `90.9401`
- Gap vs teacher: `-0.9948`

## K=16

- Best validation std: `0.30`
- Test HEFT mean makespan: `90.9401`
- Test HEFT best-of-16 mean makespan: `89.7604`
- Mean improvement over HEFT: `1.1797`
- Teacher mean makespan: `90.9401`
- Gap vs teacher: `-1.1797`

## K=32

- Best validation std: `0.30`
- Test HEFT mean makespan: `90.9401`
- Test HEFT best-of-32 mean makespan: `89.6823`
- Mean improvement over HEFT: `1.2578`
- Teacher mean makespan: `90.9401`
- Gap vs teacher: `-1.2578`
