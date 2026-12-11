# Licence and attribution notes

| What | Source and version | Licence | How it is used here |
|---|---|---|---|
| CleanRL (`cleanrl/pqn.py`) | https://github.com/vwxyzjn/cleanrl, commit `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` | MIT (copy in `third_party/CLEANRL_LICENSE.txt`) | Unmodified copy stored in `third_party/cleanrl_pqn.py`; algorithmic core adapted in `src/pqn_experiment.py` with a LayerNorm toggle, observation-noise wrapper, Gymnasium 1.x support, and CSV logging |
| PureJaxQL (original paper repo) | https://github.com/mttga/purejaxql | Apache-2.0 | Reference implementation of Gallici et al. (2025), *Simplifying Deep Temporal Difference Learning* (ICLR 2025, arXiv:2407.04811) |
| Gymnasium (`CartPole-v1`, `Acrobot-v1`) | https://github.com/Farama-Foundation/Gymnasium | MIT | Open-access classic-control environments used for baseline reproduction and noisy-observation experiments |
| PyTorch | https://github.com/pytorch/pytorch | BSD-3-Clause | Neural network and optimisation backend (`RAdam`, `LayerNorm`) |
| BIOE70077 coursework starter | Provided for BIOE70077 by Dr Faraz Janan, Imperial College London | Coursework starter permission | Project folder structure, `src/run_experiment.py`, `scripts/run_all.py`, and base plotting script `scripts/make_figures.py` |
