# DAG Priority Diffusion Design

## 1. Goal

Adapt the DIFUSCO codebase from edge- or node-label generation to a new task:

- input: a DAG plus scheduling features
- output: a continuous node priority vector `x in R^n`
- decode: convert the priority vector into a legal schedule

The core idea is:

1. learn a conditional generative model over node priorities
2. keep feasibility in the decoder, not in the generator
3. evaluate schedules with a non-differentiable simulator at inference time

This keeps the spirit of DIFUSCO:

- the model predicts a structured score field
- the decoder turns scores into a feasible solution
- multiple samples can be ranked by the true objective

## 2. Problem Setup

Let a scheduling instance be:

- DAG `G = (V, E)` with `|V| = n`
- node features `f_i`
- edge features `e_(i,j)`
- machine-dependent execution costs `c_(i,m)` for task `i` on machine `m`
- optional communication costs `comm_(i,j,m,m')`

We want a policy that maps the instance to a node priority vector:

`x = [x_1, ..., x_n]`, with `x_i in [-1, 1]`

Convention:

- smaller `x_i` means earlier preference
- larger `x_i` means later preference

The final output is not the raw vector itself. The final output is a schedule obtained by decoding `x` with a precedence-aware scheduler.

## 3. Why Use Priority Instead of a Permutation

Directly generating a permutation is awkward for diffusion because permutations are discrete, non-local, and hard to denoise smoothly.

Priority vectors are better because:

- they are continuous
- Gaussian diffusion applies directly
- ties and uncertainty are easy to represent
- feasibility can be handled by a decoder

This is the exact separation we want:

- generator: proposes soft priorities
- decoder: enforces precedence and machine selection rules

## 4. Training Targets

For each training instance, collect one or more teacher schedules.

Possible teacher sources:

- topological heuristics
- HEFT
- CPOP
- SPT or LPT variants
- PPO or RL best schedules
- exact or near-exact schedules on small instances

Each teacher schedule gives an ordering:

`pi(0), pi(1), ..., pi(n-1)`

Map the rank order to a continuous target priority vector `x0`.

Recommended mapping:

`x0_(pi(k)) = -1 + 2 * k / max(n - 1, 1)`

Interpretation:

- earliest task gets a score near `-1`
- latest task gets a score near `+1`

This mapping is simple and stable. It avoids discrete labels and keeps the target aligned with Gaussian diffusion.

## 5. Stage 1 Baseline: GNN Priority Regression

Before training diffusion, build a simpler baseline:

- encoder: DAG GNN
- head: scalar score per node
- decoder: precedence-aware list scheduling

This baseline is important because it answers two questions early:

1. can the node and edge features support teacher imitation at all
2. is the decoder strong enough to turn good priorities into good schedules

Recommended baseline output:

- one scalar `s_i` per node
- sort by `s_i` only inside the ready set

Recommended baseline losses:

- `L_value`: MSE between predicted score and `x0`
- `L_rank`: pairwise ranking loss on teacher order
- `L_prec`: optional precedence margin on edges

One practical objective is:

`L = lambda_value * L_value + lambda_rank * L_rank + lambda_prec * L_prec`

Where:

- `L_value = mean((s - x0)^2)`
- `L_rank = mean(log(1 + exp(-(s_j - s_i))))` over pairs where task `i` should appear before task `j`
- `L_prec = mean(max(0, margin - (s_v - s_u)))` over edges `u -> v`

The pairwise term reduces target mismatch because order matters more than the exact numeric value.

## 6. Stage 2 Model: Conditional DDPM on Node Priorities

After the baseline works, replace direct regression with conditional diffusion.

### 6.1 Clean Sample

The clean sample is the teacher priority vector:

`x0 in R^n`

### 6.2 Forward Process

Use a standard Gaussian diffusion process:

`x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps`

where:

- `eps ~ N(0, I)`
- `t in {1, ..., T}`

### 6.3 Conditioning

Let `O` denote the graph observation encoded from the DAG and scheduling features.

The denoiser predicts noise:

`eps_hat = eps_theta(O, x_t, t)`

The diffusion model should not enforce precedence directly. It only learns what a plausible priority vector looks like for the given instance.

## 7. Observation Encoder

Build a DAG encoder that produces node embeddings `h_i`.

Recommended node features:

- task computation cost statistics across machines
- mean, min, max, std of `c_(i,m)`
- upward rank or critical-path proxies
- in-degree and out-degree
- topological level
- estimated slack
- number of descendants or ancestors
- optional ready-set statistics used by the teacher

Recommended edge features:

- communication cost summaries
- whether the edge is on a critical path estimate
- normalized dependency distance if available

Recommended outputs:

- node embedding `h_i in R^d`
- optional graph embedding `g`

The encoder can be:

- a message-passing GNN
- a DAG-aware GNN with forward/backward passes
- a graph transformer if scale permits

For a first implementation, reuse the existing GNN style in DIFUSCO and adapt the node and edge inputs.

## 8. Denoiser Architecture

The denoiser predicts one scalar noise value per node.

Recommended per-node input:

- node embedding `h_i`
- noisy priority value `x_t,i`
- timestep embedding `tau(t)`

A simple and practical denoiser is:

`u_i = concat(h_i, x_t,i, tau(t))`

then:

- MLP layers
- FiLM or gating modulation from `h_i`
- scalar output `eps_hat_i`

The main design rule is:

- graph structure enters through `h_i`
- diffusion state enters through `x_t`
- time enters through `tau(t)`

If more graph-conditioned refinement is needed, run extra message-passing layers after injecting `x_t` and `tau(t)`.

## 9. Decoder: Priority to Legal Schedule

The decoder is the key to making the method practical.

Raw sorting by `x_i` is not valid because it may violate dependencies.

### 9.1 Topological Priority Decoder

Maintain a ready set:

- tasks whose predecessors are already scheduled

At each step:

1. choose the ready task with the smallest priority score
2. append it to the topological order
3. update the ready set

This produces a legal topological order that stays as close as possible to the generated priority vector.

### 9.2 Heterogeneous Scheduling Decoder

If the real target is a machine schedule rather than only a topological order, use list scheduling:

1. maintain the ready set
2. pick the next task from the ready set using the generated priority
3. assign that task to a machine using a processor-selection heuristic
4. update start time, finish time, and ready status

Possible processor-selection rules:

- earliest finish time
- insertion-based earliest finish time
- teacher-aligned machine choice

This splits the problem cleanly:

- diffusion chooses task priority
- the decoder chooses a feasible machine placement

Later, if needed, machine assignment can also become part of the learned output. It should not be the first version.

## 10. Training Objectives for the Diffusion Model

Base diffusion loss:

`L_ddpm = E[||eps - eps_theta(O, x_t, t)||^2]`

Recommended additional terms:

- `L_rank_aux`: ranking loss on reconstructed `x0_hat`
- `L_prec_aux`: precedence margin loss on reconstructed priorities

Suggested total objective:

`L_total = L_ddpm + lambda_rank * L_rank_aux + lambda_prec * L_prec_aux`

These auxiliary terms are optional but useful because pure noise MSE does not fully capture ordering quality.

## 11. Inference

Given a new DAG:

1. encode the graph to obtain `O`
2. initialize `x_T ~ N(0, I)` or try zero initialization as an ablation
3. run reverse diffusion from `T` to `1`
4. obtain `x0_hat`
5. clip or normalize `x0_hat` if needed
6. decode with the precedence-aware scheduler
7. evaluate the resulting schedule with the true simulator

Use multiple samples:

- draw `K` samples of `x0_hat`
- decode each sample
- compute real makespan
- keep the best one

This best-of-`K` step is likely the main path to outperforming a single heuristic teacher.

## 12. Teacher Diversity

A single teacher schedule per instance may be too restrictive because many different orders can be good.

Recommended improvements:

- store multiple strong schedules per DAG
- randomize equivalent teacher orders within the same precedence constraints
- mix heuristic teachers
- include best schedules discovered by search or RL

This lets diffusion model a richer conditional distribution rather than memorizing one narrow ordering.

## 13. Evaluation Protocol

Use four evaluation layers.

### 13.1 Imitation Quality

- MSE to `x0`
- Kendall or Spearman correlation between generated priority and teacher order
- pairwise order accuracy

### 13.2 Order Feasibility

- violation count before decoding
- decoder correction amount
- fraction of tasks moved relative to raw priority sort

### 13.3 Scheduling Quality

- makespan
- speedup over baseline heuristics
- gap to best known or oracle result

### 13.4 Sampling Value

- best-of-1, best-of-4, best-of-8, best-of-16
- compute-quality tradeoff

## 14. Recommended Baselines

At minimum compare against:

- HEFT
- CPOP or another strong heterogeneous scheduling heuristic
- topological order with handcrafted priority
- GNN priority regression without diffusion
- diffusion without auxiliary ranking losses
- diffusion plus best-of-`K`

Without the GNN regression baseline, it will be hard to tell whether gains come from diffusion or simply from better graph features.

## 15. Mapping to the Current Repository

The trimmed repository now centers the DAG scheduling path:

- diffusion schedules in `difusco/utils/diffusion_schedulers.py`
- training loop in `difusco/train.py`
- baseline DAG priority model in `difusco/pl_dag_priority_model.py`
- diffusion DAG priority model in `difusco/pl_dag_priority_diffusion_model.py`
- scheduling and teacher helpers in `difusco/utils/dag_scheduling_utils.py` and `difusco/utils/dag_teacher_utils.py`

Core dataset and model files:

- `difusco/co_datasets/dag_priority_dataset.py`
- `difusco/pl_dag_priority_model.py`
- `difusco/pl_dag_priority_diffusion_model.py`
- `difusco/utils/dag_scheduling_utils.py`
- `difusco/utils/dag_teacher_utils.py`

Recommended CLI additions in `difusco/train.py`:

- `--task dag_priority`
- dataset paths for DAG scheduling instances
- machine count and optional decoder mode
- teacher source configuration
- best-of-`K` inference settings

Recommended implementation order:

1. add dataset and teacher priority target creation
2. add GNN priority regression baseline
3. add precedence-aware decoder
4. verify end-to-end imitation
5. add conditional Gaussian DDPM
6. add multi-sample inference and true makespan reranking

## 16. Minimal Viable Version

The smallest version worth building is:

- single teacher per DAG
- node priority target from teacher rank
- GNN node embeddings
- Gaussian diffusion on node priorities
- ready-set decoder
- earliest-finish-time machine assignment
- best-of-`K` reranking by true makespan

This is simple enough to implement and already tests the full research hypothesis.

## 17. Main Research Hypothesis

The central claim to test is:

> A conditional diffusion model over continuous node priorities, combined with a precedence-aware scheduler and best-of-`K` reranking, can outperform single-shot heuristic scheduling on heterogeneous DAG instances without requiring differentiable makespan optimization.

## 18. Practical Notes

- Start with normalized per-node targets and standard Gaussian diffusion.
- Do not try to learn machine assignment in the first version.
- Keep the decoder deterministic at first.
- Add ranking-aware auxiliary losses early.
- Measure how much the decoder changes the generated order.
- Only trust diffusion after the non-diffusion baseline is strong.

## 19. Immediate Next Step

Implement the non-diffusion baseline first:

- `DAG encoder -> scalar priority -> precedence-aware list scheduler`

If that baseline cannot imitate the teacher and produce competitive schedules, diffusion is unlikely to help.
