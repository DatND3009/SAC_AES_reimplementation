"""Run one author's portable SAC experiment with Hydra configuration."""

import json
from pathlib import Path

import hydra
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig

from sac_repro.training import train


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    if cfg.sac.total_timesteps <= 0 or cfg.sac.eval_frequency <= 0:
        raise ValueError("sac.total_timesteps and sac.eval_frequency must be positive")
    directory = (Path(to_absolute_path(cfg.output_dir)) / cfg.env.name / cfg.drift.pattern /
                 cfg.variant.name / f"seed_{cfg.seed}")
    args = instantiate(
        cfg.sac,
        env_id=cfg.env.id,
        drift_pattern=cfg.drift.pattern,
        use_nonstationary_env=True,
        use_aes=cfg.variant.use_aes,
        seed=cfg.seed,
        description=str(directory),
    )
    train(args)
    evaluations = [json.loads(line) for line in (directory / "evaluations.jsonl").read_text().splitlines()]
    auc = sum((b["step"] - a["step"]) * (a["return"] + b["return"]) / 2
              for a, b in zip(evaluations, evaluations[1:]))
    (directory / "summary.json").write_text(json.dumps({"auc": auc}, indent=2) + "\n")
    print(f"Results: {directory} | AUC: {auc:.6g}")


if __name__ == "__main__":
    main()
