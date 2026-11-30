"""MuJoCo drift schedules shared by HalfCheetah and Hopper."""

import math

import gymnasium as gym
import mujoco
import numpy as np


ENVIRONMENTS = {"halfcheetah": "HalfCheetah-v5", "hopper": "Hopper-v5"}
MODES = ("steady", "abrupt", "linear", "periodic", "mixed")


class DriftWrapper(gym.Wrapper):
    def __init__(self, env, total_steps, mode, seed):
        super().__init__(env)
        self.model, self.data = env.unwrapped.model, env.unwrapped.data
        self.original_mass = self.model.body_mass.copy()
        self.original_inertia = self.model.body_inertia.copy()
        self.original_damping = self.model.dof_damping.copy()
        self.start, self.end = int(total_steps * 0.4), int(total_steps * 0.6)
        self.mode, self.global_step = mode, 0
        rng = np.random.default_rng(seed)
        self.drift_mass = rng.uniform(0.7, 1.3)
        self.drift_damping = rng.uniform(0.5, 1.5)
        self.mass_scale = self.damping_scale = 1.0

    def set_physics(self, mass_scale, damping_scale):
        self.mass_scale, self.damping_scale = mass_scale, damping_scale
        self.model.body_mass[:] = self.original_mass * mass_scale
        self.model.body_inertia[:] = self.original_inertia * mass_scale
        self.model.dof_damping[:] = self.original_damping * damping_scale
        # mj_setConst can change simulation state; restore it before continuing.
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.model, spec), dtype=np.float64)
        mujoco.mj_getState(self.model, self.data, state, spec)
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_setState(self.model, self.data, state, spec)
        mujoco.mj_forward(self.model, self.data)

    def step(self, action):
        mass, damping = 1.0, 1.0
        if self.start <= self.global_step < self.end:
            if self.mode == "abrupt":
                mass, damping = self.drift_mass, self.drift_damping
            elif self.mode == "linear":
                progress = (self.global_step - self.start) / max(1, self.end - self.start - 1)
                mass, damping = 0.7 + 0.6 * progress, 0.5 + progress
            elif self.mode == "periodic":
                progress = (self.global_step - self.start) / max(1, self.end - self.start)
                wave = math.sin(2 * math.pi * progress)
                mass, damping = 1.0 + 0.3 * wave, 1.0 + 0.5 * wave
            elif self.mode == "mixed":
                progress = (self.global_step - self.start) / max(1, self.end - self.start - 1)
                fraction = max(0.0, 2 * progress - 1)
                mass = self.drift_mass + (1.0 - self.drift_mass) * fraction
                damping = self.drift_damping + (1.0 - self.drift_damping) * fraction
        if mass != self.mass_scale or damping != self.damping_scale:
            self.set_physics(mass, damping)
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.global_step += 1
        info.update(mass_scale=self.mass_scale, damping_scale=self.damping_scale,
                    global_step=self.global_step)
        return observation, reward, terminated, truncated, info


def make_env(name, total_steps, mode, seed):
    return DriftWrapper(gym.make(ENVIRONMENTS[name]), total_steps, mode, seed)
