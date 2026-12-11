# Robustness of Parallelised Q-Networks (PQN) to Observation Noise With and Without LayerNorm

## Coursework task

This project investigates whether LayerNorm's stabilising role in Parallelised Q-Networks (PQN; Gallici et al., 2025) remains critical when observations are corrupted by Gaussian sensor noise.

**Hypothesis:** On `Acrobot-v1` with additive Gaussian observation noise ($\sigma = 0.1$), removing LayerNorm from PQN lowers final return and widens spread across seeds compared with standard PQN at a matched 500,000-step budget.

## Source paper and repository

- **Paper:** Gallici, M., Fellows, M., Ellis, B., Pou, B., Masmitja, I., Foerster, J. N., & Martin, M. (2025). *Simplifying Deep Temporal Difference Learning*. International Conference on Learning Representations (ICLR 2025). arXiv:2407.04811.
- **Original authors' repository:** https://github.com/mttga/purejaxql (Apache-2.0 Licence).
- **Implementation built from:** CleanRL (`cleanrl/pqn.py`), https://github.com/vwxyzjn/cleanrl (MIT Licence).
- **Pinned starting commit:** `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` (unmodified copy archived in `third_party/cleanrl_pqn.py`).
- **CleanRL reproduction reference:** https://docs.cleanrl.dev/rl-algorithms/pqn/#pqnpy

## My contribution

- `src/noisy_observations.py` (`GaussianObservationNoise` Gymnasium wrapper) and all experimental configuration files in `configs/` are my own work.
- `third_party/cleanrl_pqn.py` is unchanged from `vwxyzjn/cleanrl` at commit `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`.
- `src/pqn_experiment.py` adapts the PQN training loop from `third_party/cleanrl_pqn.py` into the coursework's `train(params, seed, log)` interface, adding:
  1. a `use_layer_norm` switch in `QNetwork` for the LayerNorm ablation;
  2. optional `GaussianObservationNoise` wrapping;
  3. Gymnasium 1.x `SyncVectorEnv(..., autoreset_mode=AutoresetMode.SAME_STEP)` episode-statistics extraction (documenting the API change from Gymnasium 0.29 used by upstream CleanRL);
  4. periodic greedy evaluation (`eval_return`) and `q_mean` / `td_loss` CSV logging.
- `src/run_experiment.py`, `scripts/run_all.py`, and the base structure of `scripts/make_figures.py` come from the BIOE70077 coursework starter repository.

## Installation

Tested on Python 3.13 (Windows 11, CPU — no GPU required).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Exact package versions used for the logged runs are recorded in `requirements-lock.txt` (`pip freeze > requirements-lock.txt`).

## Data and environment setup

All experiments use open-access classic-control environments from `gymnasium` (MIT Licence):
- `CartPole-v1` (smallest verification example and CleanRL baseline reproduction)
- `Acrobot-v1` (2×2 main experiment: `{LayerNorm, No-LayerNorm}` × `{clean, σ = 0.1}`)

No external datasets or proprietary simulators are required.

## Running the experiments

| Experiment | Command | Seeds |
|---|---|---|
| Unmodified CleanRL verification | `python third_party/cleanrl_pqn.py --env-id CartPole-v1 --seed 1` | 1 |
| CartPole-v1 baseline reproduction | `python scripts/run_all.py --seeds 0 1 2 3 4 --configs configs/reproduce/cartpole_pqn_clean.yaml` | 0, 1, 2, 3, 4 |
| Acrobot-v1 2×2 study (all 4 conditions) | `python scripts/run_all.py --seeds 0 1 2 3 4` | 0, 1, 2, 3, 4 |
| Single condition & seed | `python src/run_experiment.py --config configs/acrobot_pqn_clean.yaml --seed 0` | 0 |

All hyperparameters are fixed in the YAML files under `configs/`.

## Expected runtime and hardware

- Each 500,000-step PQN run takes **~1 minute on CPU** (~7,000–8,000 steps/sec).
- The full 2×2 `Acrobot-v1` study (4 conditions × 5 seeds = 20 runs) takes **~20–25 minutes on CPU**.
- Each run records exact wall-clock time, software versions, hardware, and git commit in `results/raw/<run_id>/metadata.json`.

## Regenerating the figures and tables

```bash
python scripts/make_figures.py
```

Reads every completed run in `results/raw/` and writes:
- `figures/learning_curves.pdf` and `.png` — `Acrobot-v1` training and greedy evaluation returns across the 4 conditions (mean + 95% bootstrap CI)
- `figures/diagnostics.pdf` and `.png` — `Acrobot-v1` mean Q-values and TD MSE loss across the 4 conditions
- `figures/cartpole_reproduction.pdf` and `.png` — `CartPole-v1` baseline reproduction (when present in `results/raw/`)
- `results/summary.csv` and `results/summary.tex` — final-performance summary table (mean, SD, 95% bootstrap CI)

## Known limitations

_Update after completing the main experiments: note observation-scale differences in Acrobot-v1 (`cos/sin` in `[-1, 1]` vs angular velocities in `±12.6` and `±28.3`), any failed/inconclusive runs, and what this single-environment study does and does not establish._

## Generative AI acknowledgement and collaboration

- **Claude** (Anthropic, https://claude.ai) — used for initial paper-selection brainstorming, CleanRL baseline scoping, and experimental design discussion.
- **Antigravity** (Google DeepMind, agentic IDE assistant) — used for checking the coursework checklists, setting up the Python virtual environment, fetching the pinned CleanRL baseline, drafting `src/noisy_observations.py`, `src/pqn_experiment.py`, YAML configs, and adapting `scripts/make_figures.py`.
- _[Update before submission with any additional tools/versions used for writing or editing.]_

I confirm that the submitted work is my own and that every reported numerical result, figure, and table comes directly from my own logged experimental runs archived in `results/raw/`.

Collaboration: _[State "None" or list any collaborators and what was shared vs independent.]_

## Citation and licence

See `LICENSE_NOTES.md` for full citations and licences of all reused code and environments.

## Folder structure

```
configs/            YAML configuration files for the 4 main Acrobot-v1 conditions
configs/reproduce/  CartPole-v1 baseline reproduction config
third_party/        Unmodified upstream CleanRL pqn.py (commit fe8d8a03) and MIT licence
src/                noisy_observations.py, pqn_experiment.py, and run_experiment.py
scripts/            run_all.py and make_figures.py
results/raw/        One folder per run: config.yaml, metadata.json, progress.csv
results/            summary.csv and summary.tex regenerated from raw results
figures/            Paper figures regenerated from raw results
```
