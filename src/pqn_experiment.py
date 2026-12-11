"""Parallelised Q-Network (PQN) training wrapper for the BIOE70077 coursework pipeline.

Algorithmic core adapted from CleanRL's single-file `cleanrl/pqn.py` (MIT Licence,
commit fe8d8a03c41a7ef5b523e2e354bd01c363e786bb; unmodified copy archived in
`third_party/cleanrl_pqn.py`), which implements PQN from:
    Gallici et al. (2025), "Simplifying Deep Temporal Difference Learning", ICLR 2025.

Additions made for this coursework study:
  1. `use_layer_norm` toggle in `QNetwork` to ablate LayerNorm while keeping network width,
     initialisation, optimiser, and all other hyperparameters identical.
  2. Optional `GaussianObservationNoise` wrapper (`src/noisy_observations.py`) applied to
     environments to test robustness under noisy sensor readings.
  3. Gymnasium 1.x compatibility (`SyncVectorEnv(..., autoreset_mode=SAME_STEP)` and
     `infos["final_info"]["episode"]` extraction) so Q(lambda) terminal masking matches
     CleanRL's original semantics.
  4. Periodic greedy policy evaluation (`eval_return`) and Q-value / TD-loss logging via
     the starter repository's `train(params, seed, log)` interface.
"""
from __future__ import annotations

import random
import time
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from noisy_observations import GaussianObservationNoise


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class QNetwork(nn.Module):
    """CleanRL PQN MLP architecture with an optional LayerNorm toggle."""

    def __init__(self, obs_dim: int, n_actions: int, use_layer_norm: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [layer_init(nn.Linear(obs_dim, 120))]
        if use_layer_norm:
            layers.append(nn.LayerNorm(120))
        layers.append(nn.ReLU())
        layers.append(layer_init(nn.Linear(120, 84)))
        if use_layer_norm:
            layers.append(nn.LayerNorm(84))
        layers.append(nn.ReLU())
        layers.append(layer_init(nn.Linear(84, n_actions)))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def linear_schedule(start_e: float, end_e: float, duration: int, t: int) -> float:
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


def make_env(
    env_id: str,
    seed: int,
    noise_std: float = 0.0,
    clip_noisy_obs: bool = False,
) -> Callable[[], gym.Env]:
    def thunk() -> gym.Env:
        env = gym.make(env_id)
        if noise_std > 0.0:
            env = GaussianObservationNoise(
                env,
                noise_std=noise_std,
                seed=seed + 10_000,
                clip_to_space=clip_noisy_obs,
            )
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


def _extract_completed_episodes(infos: dict[str, Any]) -> list[tuple[float, int]]:
    """Extract (return, length) pairs for episodes finished at this vectorised step.

    Supports both Gymnasium >=1.0 (`AutoresetMode.SAME_STEP` dict format) and
    Gymnasium 0.29 (`final_info` list-of-dicts format).
    """
    completed: list[tuple[float, int]] = []
    if "final_info" in infos:
        final_info = infos["final_info"]
        if isinstance(final_info, dict) and "episode" in final_info:
            ep = final_info["episode"]
            mask = final_info.get("_episode", ep.get("_r", []))
            for idx, done_flag in enumerate(mask):
                if done_flag:
                    completed.append((float(ep["r"][idx]), int(ep["l"][idx])))
        elif isinstance(final_info, (list, np.ndarray)):
            for info in final_info:
                if info and "episode" in info:
                    completed.append((float(info["episode"]["r"]), int(info["episode"]["l"])))
    elif "episode" in infos:
        ep = infos["episode"]
        mask = infos.get("_episode", ep.get("_r", []))
        for idx, done_flag in enumerate(mask):
            if done_flag:
                completed.append((float(ep["r"][idx]), int(ep["l"][idx])))
    return completed


def evaluate_greedy(
    q_network: nn.Module,
    env_id: str,
    n_episodes: int,
    seed: int,
    device: torch.device,
    noise_std: float = 0.0,
    clip_noisy_obs: bool = False,
) -> tuple[float, float]:
    """Roll out the greedy policy (epsilon = 0) for `n_episodes` deterministic seeds."""
    q_network.eval()
    env = gym.make(env_id)
    if noise_std > 0.0:
        env = GaussianObservationNoise(
            env,
            noise_std=noise_std,
            seed=seed + 50_000,
            clip_to_space=clip_noisy_obs,
        )
    returns: list[float] = []
    lengths: list[int] = []
    with torch.no_grad():
        for ep_idx in range(n_episodes):
            obs, _ = env.reset(seed=seed + 20_000 + ep_idx)
            done = False
            ep_ret = 0.0
            ep_len = 0
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action = int(torch.argmax(q_network(obs_t), dim=1).item())
                obs, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                ep_ret += float(reward)
                ep_len += 1
            returns.append(ep_ret)
            lengths.append(ep_len)
    env.close()
    q_network.train()
    return float(np.mean(returns)), float(np.mean(lengths))


def train(params: dict[str, Any], seed: int, log: Callable[..., None]) -> None:
    """Train PQN for one condition and one seed, logging progress via `log(...)`."""
    # Hyperparameters (defaults match CleanRL cleanrl/pqn.py)
    env_id: str = params.get("env_id", "Acrobot-v1")
    total_timesteps: int = int(params.get("total_timesteps", 500_000))
    learning_rate: float = float(params.get("learning_rate", 2.5e-4))
    num_envs: int = int(params.get("num_envs", 4))
    num_steps: int = int(params.get("num_steps", 128))
    num_minibatches: int = int(params.get("num_minibatches", 4))
    update_epochs: int = int(params.get("update_epochs", 4))
    anneal_lr: bool = bool(params.get("anneal_lr", True))
    gamma: float = float(params.get("gamma", 0.99))
    start_e: float = float(params.get("start_e", 1.0))
    end_e: float = float(params.get("end_e", 0.05))
    exploration_fraction: float = float(params.get("exploration_fraction", 0.5))
    max_grad_norm: float = float(params.get("max_grad_norm", 10.0))
    q_lambda: float = float(params.get("q_lambda", 0.65))
    use_cuda: bool = bool(params.get("cuda", False))
    torch_deterministic: bool = bool(params.get("torch_deterministic", True))

    # Coursework-specific ablation / perturbation switches
    use_layer_norm: bool = bool(params.get("use_layer_norm", True))
    obs_noise_std: float = float(params.get("obs_noise_std", 0.0))
    clip_noisy_obs: bool = bool(params.get("clip_noisy_obs", False))
    eval_every_steps: int = int(params.get("eval_every_steps", 25_000))
    eval_episodes: int = int(params.get("eval_episodes", 10))
    log_every_iterations: int = int(params.get("log_every_iterations", 10))

    batch_size = num_envs * num_steps
    minibatch_size = batch_size // num_minibatches
    num_iterations = total_timesteps // batch_size

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and use_cuda else "cpu")

    # Vectorised environments with SAME_STEP autoreset to match CleanRL's Q(lambda) logic
    env_fns = [make_env(env_id, seed + i, obs_noise_std, clip_noisy_obs) for i in range(num_envs)]
    try:
        envs = gym.vector.SyncVectorEnv(env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    except (AttributeError, TypeError):
        envs = gym.vector.SyncVectorEnv(env_fns)

    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    n_actions = int(envs.single_action_space.n)

    q_network = QNetwork(obs_dim, n_actions, use_layer_norm=use_layer_norm).to(device)
    optimizer = optim.RAdam(q_network.parameters(), lr=learning_rate)

    obs_buf = torch.zeros((num_steps, num_envs) + envs.single_observation_space.shape, device=device)
    actions_buf = torch.zeros((num_steps, num_envs) + envs.single_action_space.shape, device=device)
    rewards_buf = torch.zeros((num_steps, num_envs), device=device)
    dones_buf = torch.zeros((num_steps, num_envs), device=device)
    values_buf = torch.zeros((num_steps, num_envs), device=device)

    global_step = 0
    next_eval_step = eval_every_steps
    start_time = time.time()
    recent_returns: list[float] = []
    recent_lengths: list[int] = []

    next_obs, _ = envs.reset(seed=seed)
    next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, device=device)

    for iteration in range(1, num_iterations + 1):
        if anneal_lr:
            frac = 1.0 - (iteration - 1.0) / num_iterations
            optimizer.param_groups[0]["lr"] = frac * learning_rate

        epsilon = start_e
        for step in range(num_steps):
            global_step += num_envs
            obs_buf[step] = next_obs
            dones_buf[step] = next_done

            epsilon = linear_schedule(start_e, end_e, int(exploration_fraction * total_timesteps), global_step)
            random_actions = torch.randint(0, n_actions, (num_envs,), device=device)
            with torch.no_grad():
                q_values = q_network(next_obs)
                max_actions = torch.argmax(q_values, dim=1)
                values_buf[step] = q_values[torch.arange(num_envs, device=device), max_actions].flatten()

            explore = torch.rand((num_envs,), device=device) < epsilon
            action = torch.where(explore, random_actions, max_actions)
            actions_buf[step] = action

            next_obs_np, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done_np = np.logical_or(terminations, truncations)
            rewards_buf[step] = torch.as_tensor(reward, dtype=torch.float32, device=device).view(-1)
            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(next_done_np, dtype=torch.float32, device=device)

            for ep_ret, ep_len in _extract_completed_episodes(infos):
                recent_returns.append(ep_ret)
                recent_lengths.append(ep_len)

        # Compute Q(lambda) targets
        with torch.no_grad():
            returns = torch.zeros_like(rewards_buf, device=device)
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    next_value, _ = torch.max(q_network(next_obs), dim=-1)
                    nextnonterminal = 1.0 - next_done
                    returns[t] = rewards_buf[t] + gamma * next_value * nextnonterminal
                else:
                    nextnonterminal = 1.0 - dones_buf[t + 1]
                    next_value = values_buf[t + 1]
                    returns[t] = (
                        rewards_buf[t]
                        + gamma * (q_lambda * returns[t + 1] + (1.0 - q_lambda) * next_value) * nextnonterminal
                    )

        b_obs = obs_buf.reshape((-1,) + envs.single_observation_space.shape)
        b_actions = actions_buf.reshape((-1,) + envs.single_action_space.shape)
        b_returns = returns.reshape(-1)

        b_inds = np.arange(batch_size)
        last_loss = 0.0
        last_q_mean = 0.0
        for _ in range(update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = b_inds[start : start + minibatch_size]
                old_val = q_network(b_obs[mb_inds]).gather(1, b_actions[mb_inds].unsqueeze(-1).long()).squeeze(-1)
                loss = F.mse_loss(b_returns[mb_inds], old_val)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q_network.parameters(), max_grad_norm)
                optimizer.step()
                last_loss = float(loss.item())
                last_q_mean = float(old_val.mean().item())

        do_eval = (global_step >= next_eval_step) or (iteration == num_iterations)
        do_log = (iteration % log_every_iterations == 0) or do_eval

        if do_log:
            row: dict[str, Any] = {
                "env_steps": global_step,
                "iteration": iteration,
                "td_loss": round(last_loss, 6),
                "q_mean": round(last_q_mean, 4),
                "epsilon": round(epsilon, 4),
                "sps": int(global_step / max(time.time() - start_time, 1e-6)),
            }
            if recent_returns:
                row["train_return"] = round(float(np.mean(recent_returns)), 3)
                row["train_length"] = round(float(np.mean(recent_lengths)), 2)
                recent_returns.clear()
                recent_lengths.clear()
            if do_eval:
                eval_ret, eval_len = evaluate_greedy(
                    q_network=q_network,
                    env_id=env_id,
                    n_episodes=eval_episodes,
                    seed=seed,
                    device=device,
                    noise_std=obs_noise_std,
                    clip_noisy_obs=clip_noisy_obs,
                )
                row["eval_return"] = round(eval_ret, 3)
                row["eval_length"] = round(eval_len, 2)
                next_eval_step += eval_every_steps
            log(**row)

    envs.close()
