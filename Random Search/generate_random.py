import json
import random
from pathlib import Path

search_space = {
    "num_conv": [1, 2, 3],
    "num_fc": [1, 2],
    "num_filters": [16, 32, 64, 128],
    "batch_size": [32, 64, 128, 256],
    "lr": [1e-2, 1e-3, 1e-4],
    "l2_param": [1e-3, 1e-4, 1e-5]
}

N_TRIALS = 864

configs = []

for trial_id in range(N_TRIALS):

    num_conv = random.randint(1,3)
    num_fc = random.randint(1,2)
    num_filters = round(2.0**random.uniform(a=4.0, b=7.0))
    batch_size = 2**random.randint(5,8)
    lr = 10.0**(random.uniform(a=-4.0, b=-2.0))
    l2_param = 10.0**(random.uniform(a=-5.0, b=-3.0))

    cfg = {
        "trial_id" : trial_id,
        "num_conv" : num_conv,
        "num_fc" : num_fc,
        "num_filters" : num_filters,
        "batch_size" : batch_size,
        "lr" : lr,
        "l2_param" : l2_param
    }
    configs.append(cfg)

Path("configs").mkdir(exist_ok=True)

for cfg in configs:
    with open(f"configs/config_{cfg['trial_id']:04d}.json", "w") as f:
        json.dump(cfg, f, indent=2)