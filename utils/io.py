import csv
import yaml
from pathlib import Path
from omegaconf import OmegaConf, DictConfig


def save_results_csv(all_results, avg_results, std_results, output_path, cfg=None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    keys = list(all_results[0].keys())

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold"] + keys)

        for i, res in enumerate(all_results, start=1):
            writer.writerow([i] + [res[k] for k in keys])

        writer.writerow([])
        writer.writerow(["mean"] + [avg_results[k] for k in keys])
        writer.writerow(["std"]  + [std_results[k] for k in keys])

    if cfg is not None:
        config_path = output_path.parent / f"config_{cfg.experiment_id}.yaml"
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        cfg_dict["dataset"].pop("splits", None)
        with open(config_path, "w") as f:
            yaml.dump(cfg_dict, f, default_flow_style=False)