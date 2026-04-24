"""GNN-base: Multimodal Graph Baseline.

Unified entry point for Node Classification and Link Prediction tasks.

Usage:
    # Node Classification (default)
    python src/main.py

    # Switch model/dataset/task via command line
    python src/main.py model=gat dataset=books_nc task=nc
    python src/main.py model=graphsage dataset=books_lp task=lp

    # Override specific parameters
    python src/main.py model=gcn model.hidden_dim=128 task.n_epochs=50
"""

import hydra
from omegaconf import DictConfig, OmegaConf
import os
import sys

# Ensure src/ is on the path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


@hydra.main(config_path="../configs", config_name="config", version_base="1.2")
def main(cfg: DictConfig):
    print("=" * 60)
    print("GNN-base Configuration")
    print("=" * 60)
    print(OmegaConf.to_yaml(cfg))

    dataset_task = cfg.dataset.get("task_type", None)
    if dataset_task is not None and dataset_task != cfg.task.name:
        raise ValueError(
            f"Task/dataset mismatch: task={cfg.task.name!r}, "
            f"but dataset {cfg.dataset.name!r} declares task_type={dataset_task!r}"
        )

    if cfg.task.name == "nc":
        from tasks.nc_runner import run_nc
        run_nc(cfg)
    elif cfg.task.name == "lp":
        from tasks.lp_runner import run_lp
        run_lp(cfg)
    else:
        raise ValueError(f"Unknown task: {cfg.task.name}")


if __name__ == "__main__":
    main()
