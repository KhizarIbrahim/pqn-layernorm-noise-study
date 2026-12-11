# Robustness of Parallelised Q-Networks (PQN) to Observation Noise With and Without LayerNorm

## Coursework task

This project investigates whether LayerNorm's stabilising role in Parallelised Q-Networks (PQN; Gallici et al., 2025) becomes critical when continuous state observations are corrupted by additive Gaussian sensor noise.

**Hypothesis:** On `Acrobot-v1` under additive Gaussian observation noise ($\sigma \in \{0.1, 0.25\}$), removing LayerNorm from PQN reduces final return, widens inter-seed spread, and increases temporal-difference (TD) error compared with standard PQN at a matched 500,000-step budget, even when both variants perform similarly on clean observations ($\sigma = 0.0$).

## Source paper and repository

- **Paper:** Gallici, M., Fellows, M., Ellis, B., Pou, B., Masmitja, I., Foerster, J. N., & Martin, M. (2025). *Simplifying Deep Temporal Difference Learning*. International Conference on Learning Representations (ICLR 2025). arXiv:2407.04811.
- **Original authors' repository:** https://github.com/mttga/purejaxql (Apache-2.0 Licence).
- **Implementation built from:** CleanRL (`cleanrl/pqn.py`), https://github.com/vwxyzjn/cleanrl (MIT Licence).
- **Pinned starting commit:** `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` (unmodified copy archived in `third_party/cleanrl_pqn.py`).
- **CleanRL benchmark reference:** https://docs.cleanrl.dev/rl-algorithms/pqn/#pqnpy

## My contribution

- `src/noisy_observations.py` (`GaussianObservationNoise` Gymnasium wrapper) and all 7 YAML configuration files in `configs/` and `configs/reproduce/` are my own work.
- `third_party/cleanrl_pqn.py` is unchanged from `vwxyzjn/cleanrl` at commit `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`.
- `src/pqn_experiment.py` adapts the PQN training loop from `third_party/cleanrl_pqn.py` into the coursework's `train(params, seed, log)` interface, adding:
  1. a `use_layer_norm` switch in `QNetwork` for the LayerNorm ablation;
  2. optional `GaussianObservationNoise` wrapping applied consistently to training and evaluation environments;
  3. Gymnasium 1.4 compatibility (`SyncVectorEnv(..., autoreset_mode=AutoresetMode.SAME_STEP)` and dict-formatted `infos["final_info"]["episode"]` extraction, documenting the API difference from Gymnasium 0.29 used by upstream CleanRL);
  4. periodic greedy evaluation (`eval_return`, 10 deterministic episodes every 25,000 steps) and `q_mean` / `td_loss` CSV logging.
- `src/run_experiment.py`, `scripts/run_all.py`, and the base structure of `scripts/make_figures.py` come from the BIOE70077 coursework starter repository.

## Installation

Tested on Python 3.13.2 (Windows 11, 24-core Intel CPU — no GPU required).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Exact package versions used for all 35 logged runs are pinned in `requirements-lock.txt` (`torch==2.15.0`, `gymnasium==1.4.0`, `numpy==2.5.5`, `matplotlib==3.11.2`, `pyyaml==6.0.4`).

## Data and environment setup

All experiments use open-access classic-control environments from `gymnasium` (MIT Licence):
- `CartPole-v1` (smallest verification example and 5-seed CleanRL baseline reproduction)
- `Acrobot-v1` (2×3 factorial study: `{LayerNorm, No-LayerNorm}` × `{σ = 0.0, 0.1, 0.25}`, 5 seeds per condition)

No external datasets or proprietary simulators are required.

## Running the experiments

| Experiment | Command | Seeds |
|---|---|---|
| Unmodified CleanRL verification | `python third_party/cleanrl_pqn.py --env-id CartPole-v1 --seed 1` | 1 |
| CartPole-v1 baseline reproduction (5 runs) | `python scripts/run_all.py --seeds 0 1 2 3 4 --configs configs/reproduce/cartpole_pqn_clean.yaml` | 0, 1, 2, 3, 4 |
| Acrobot-v1 2×3 study (all 6 conditions, 30 runs) | `python scripts/run_all.py --seeds 0 1 2 3 4` | 0, 1, 2, 3, 4 |
| Single condition & seed | `python src/run_experiment.py --config configs/acrobot_pqn_clean.yaml --seed 0` | 0 |

Every hyperparameter affecting the results is stored in its YAML file under `configs/` and copied into `results/raw/<run_id>/config.yaml`.

## Expected runtime and hardware

- Measured on Windows 11, Intel 24-core CPU (`torch 2.15.0+cpu`, no GPU required):
  - Single 500,000-step `CartPole-v1` run: **~71–120 s** (mean 104.7 s).
  - Single 500,000-step `Acrobot-v1` run: **~102–178 s** (mean 129–160 s, including 4-way parallel batch execution).
  - Full suite (35 runs total: 5 `CartPole-v1` + 30 `Acrobot-v1`): **83.1 CPU-minutes** cumulative (~25 minutes wall-clock when running seeds in parallel).
- Exact wall-clock time, software versions, hardware, and git commit for every run are archived in `results/raw/<run_id>/metadata.json`.

## Regenerating the figures and tables

```bash
python scripts/make_figures.py
```

Reads all 35 completed runs in `results/raw/` and writes:
- `figures/cartpole_reproduction.{pdf,png}` — **Fig. 1:** `CartPole-v1` 5-seed baseline reproduction (training & greedy eval returns vs CleanRL reference)
- `figures/noise_interaction.{pdf,png}` — **Fig. 2:** 2×3 observation-noise interaction on `Acrobot-v1` (final greedy return and TD MSE loss with 95% bootstrap CIs and per-seed points)
- `figures/learning_curves.{pdf,png}` — **Fig. 3:** `Acrobot-v1` greedy evaluation learning curves split by noise level ($\sigma = 0.0, 0.1, 0.25$)
- `figures/diagnostics.{pdf,png}` — **Fig. 4:** Mean Q-value and TD MSE loss trajectories comparing clean vs high-noise ($\sigma = 0.25$) training
- `results/summary.csv` and `results/summary.tex` — Summary statistics (seeds, mean, SD, 95% bootstrap CI) for every condition and metric

## Known limitations

- Evaluation is restricted to a single low-dimensional discrete-action environment (`Acrobot-v1`) plus baseline reproduction on `CartPole-v1`; behaviour on high-dimensional visual or continuous-control tasks is not tested.
- Additive isotropic Gaussian noise ($\sigma \in \{0.1, 0.25\}$) perturbs `Acrobot-v1`'s bounded angle features ($\cos/\sin \in [-1, 1]$) proportionally much more strongly than its angular-velocity channels ($\dot{\theta}_1 \in [-4\pi, 4\pi]$, $\dot{\theta}_2 \in [-9\pi, 9\pi]$).
- Only the `LayerNorm` ablation is tested (without adding explicit final-layer $\ell_2$ regularisation from Theorem 2 of Gallici et al., 2025, or comparing against target-network DQN / BatchNorm / observation filtering).
- Five seeds per condition yield clear non-overlapping 95% CIs at $\sigma = 0.1$ and $\sigma = 0.25$, but are too few to tightly bound tail failure probabilities (e.g., 1 of 5 seeds collapsing completely at $\sigma = 0.25$ without LayerNorm, and 1 of 5 seeds dipping late on `CartPole-v1`).

## Generative AI acknowledgement and collaboration

- **Claude** (Anthropic, https://claude.ai) — used for initial paper-selection brainstorming, CleanRL baseline scoping, and initial experimental-design discussion.
- **Antigravity** (Google DeepMind, agentic IDE assistant, https://antigravity.google) — used to review the coursework brief and checklists, set up the Python virtual environment, retrieve the pinned CleanRL `pqn.py` file, draft `src/noisy_observations.py`, `src/pqn_experiment.py`, YAML configs, and `scripts/make_figures.py`, launch the logged experimental runs locally, and assist in drafting and formatting the coursework paper from those logged results.

I confirm that the submitted work is my own and that every reported numerical result, figure, and table comes directly from my own logged experimental runs archived in `results/raw/`.

**Collaboration:** None (individual project).

## Citation and licence

See `LICENSE_NOTES.md` for full citations and licences of all reused code and environments.

## Folder structure

```
configs/            YAML configuration files for the 6 Acrobot-v1 2x3 study conditions
configs/reproduce/  CartPole-v1 baseline reproduction config
third_party/        Unmodified upstream CleanRL pqn.py (commit fe8d8a03) and MIT licence
src/                noisy_observations.py, pqn_experiment.py, and run_experiment.py
scripts/            run_all.py and make_figures.py
results/raw/        35 run folders (config.yaml, metadata.json, progress.csv)
results/            summary.csv and summary.tex regenerated from raw results
figures/            All 4 paper figures (.pdf and .png) regenerated from raw results
```
