import itertools
import json
from pathlib import Path

search_space = {
    "num_conv": [1, 2, 3],
    "num_fc": [1, 2],
    "num_filters": [16, 32, 64, 128],
    "batch_size": [32, 64, 128, 256],
    "lr": [1e-2, 1e-3, 1e-4],
    "l2_param": [1e-3, 1e-4, 1e-5]
}

keys = list(search_space.keys())
values = [search_space[k] for k in keys]

configs = []
for trial_id, combo in enumerate(itertools.product(*values)):
    cfg = {"trial_id": trial_id, **dict(zip(keys, combo))}
    configs.append(cfg)

Path("configs").mkdir(exist_ok=True)
for cfg in configs:
    with open(f"configs/config_{cfg['trial_id']:04d}.json", "w") as f:
        json.dump(cfg, f, indent=2)