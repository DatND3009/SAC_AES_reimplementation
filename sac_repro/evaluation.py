import numpy as np
import gymnasium as gym
import torch
from sac_repro.nonstationary import make_task, maybe_wrap_nonstationary

def evaluate(envs, actor, deterministic=True, device='cuda'):
    with torch.no_grad():
        num_envs = envs.unwrapped.num_envs
        rewards = np.zeros((num_envs,))
        dones = np.zeros((num_envs,)).astype(bool)
        s, _ = envs.reset(seed=range(num_envs))
        while not all(dones):
            if deterministic:
                mean, _ = actor(torch.as_tensor(s, dtype=torch.float32, device=device))
                a = (mean.tanh() * actor.action_scale + actor.action_bias).cpu().numpy()
            else:
                action, _, _ = actor.get_action(torch.as_tensor(s, dtype=torch.float32, device=device))
                a = action.cpu().numpy()
            s_, r, terminated, truncated, _ = envs.step(a)
            done = terminated | truncated
            rewards += r * (1-dones)
            dones |= done
            s = s_
    return rewards.mean()


def make_env(env_id, seed, idx, capture_video, run_name, args=None):
    def thunk():
        if capture_video and idx == 0:
            env = make_task(env_id, args, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = make_task(env_id, args)
        if args is not None:
            env = maybe_wrap_nonstationary(env, args)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk

