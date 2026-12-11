"""Observation noise wrapper simulating noisy sensor readings for Gymnasium environments.

Original contribution code written for the BIOE70077 reinforcement learning coursework.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np


class GaussianObservationNoise(gym.ObservationWrapper):
    """Add i.i.d. zero-mean Gaussian noise to continuous vector observations.

    Parameters
    ----------
    env : gym.Env
        Underlying Gymnasium environment with a Box observation space.
    noise_std : float
        Standard deviation of additive Gaussian noise. If <= 0, observations are
        returned unchanged.
    seed : int | None
        Seed for the wrapper's dedicated NumPy Generator so noise is deterministic
        and isolated from other RNG streams.
    clip_to_space : bool
        If True, clip noisy observations to the environment's observation_space
        bounds where finite.
    """

    def __init__(
        self,
        env: gym.Env,
        noise_std: float = 0.0,
        seed: int | None = None,
        clip_to_space: bool = False,
    ) -> None:
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise TypeError("GaussianObservationNoise requires a Box observation space.")
        self.noise_std = float(noise_std)
        self.clip_to_space = bool(clip_to_space)
        self._rng = np.random.default_rng(seed)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        if self.noise_std <= 0.0:
            return observation
        obs = np.asarray(observation, dtype=np.float32)
        noise = self._rng.normal(loc=0.0, scale=self.noise_std, size=obs.shape).astype(np.float32)
        noisy = obs + noise
        if self.clip_to_space:
            noisy = np.clip(noisy, self.observation_space.low, self.observation_space.high).astype(np.float32)
        return noisy
