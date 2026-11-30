"""Run one independent SAC experiment. See README.md for examples."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from environment import ENVIRONMENTS, MODES, make_env
from model import ReplayBuffer, SAC, SACConfig


def evaluate(agent, env_name, total_steps, train_env, episodes, seed):
    env = make_env(env_name, total_steps, "steady", seed)
    env.set_physics(train_env.mass_scale, train_env.damping_scale)
    rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    returns = []
    try:
        for i in range(episodes):
            state, _ = env.env.reset(seed=seed + i)
            done, episode_return = False, 0.0
            while not done:
                action = agent.select_action(state, deterministic=True)
                state, reward, terminated, truncated, _ = env.env.step(action)
                episode_return += reward
                done = terminated or truncated
            returns.append(episode_return)
    finally:
        env.close()
        torch.set_rng_state(rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    return returns


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = SACConfig()
    output = Path(args.output_dir) / args.env / args.mode / args.algorithm / f"seed_{args.seed}"
    # Reserve the run directory atomically: concurrent runs cannot overwrite each other.
    output.mkdir(parents=True, exist_ok=False)
    env = make_env(args.env, args.total_steps, args.mode, args.seed)
    try:
        env.action_space.seed(args.seed)
        state_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]
        agent = SAC(state_dim, action_dim, config, device, use_aes=args.algorithm == "sac_aes")
        buffer = ReplayBuffer(state_dim, action_dim, config.buffer_size, device)
        metadata = {"arguments": vars(args), "sac_config": asdict(config),
                    "environment_id": ENVIRONMENTS[args.env], "device": str(device),
                    "drift_mass": env.drift_mass, "drift_damping": env.drift_damping}
        (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        history = []

        def record(step):
            returns = evaluate(agent, args.env, args.total_steps, env, args.eval_episodes, args.seed)
            history.append({"step": step, "return_mean": float(np.mean(returns)),
                            "episode_returns": returns, "alpha": float(agent.alpha),
                            "mass_scale": env.mass_scale, "damping_scale": env.damping_scale,
                            "mean_proxy": (agent.aes.cumulative_proxy / agent.aes.t
                                           if agent.use_aes and agent.aes.t else None)})
            # Keep evaluation data if the process is interrupted later.
            (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        state, _ = env.reset(seed=args.seed)
        record(0)
        progress = tqdm(range(args.total_steps), desc=f"{args.env} {args.mode} {args.algorithm}")
        for t in progress:
            action = env.action_space.sample() if t < args.learning_starts else agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            buffer.add(state, action, reward, next_state, float(terminated))
            state = next_state
            if terminated or truncated:
                state, _ = env.reset()
            if t >= args.learning_starts and len(buffer) >= config.batch_size:
                agent.update(buffer.sample(config.batch_size))
            if (t + 1) % args.eval_freq == 0 or t + 1 == args.total_steps:
                record(t + 1)
                progress.set_postfix(return_=round(history[-1]["return_mean"], 2),
                                     alpha=round(float(agent.alpha), 4))
        # Trapezoidal AUC, independent of other experiment results.
        auc = sum((b["step"] - a["step"]) * (a["return_mean"] + b["return_mean"]) / 2
                  for a, b in zip(history, history[1:]))
        (output / "summary.json").write_text(json.dumps({"auc": auc}, indent=2), encoding="utf-8")
        print(f"Results: {output} | AUC: {auc:.6g}")
    finally:
        env.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=ENVIRONMENTS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--algorithm", choices=("sac", "sac_aes"), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    if args.total_steps < 5 or args.learning_starts < 0 or args.eval_freq < 1 or args.eval_episodes < 1:
        parser.error("total-steps must be >= 5; learning-starts >= 0; eval-freq and eval-episodes >= 1")
    return args


if __name__ == "__main__":
    train(parse_args())
