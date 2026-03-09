import os
import json
import torch
from torchvision import datasets
from cnn import CNN_GD
import time

def load_config(path):
    with open(path, "r") as f:
        return json.load(f)

def main():
    trial_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    config_path = f"configs/config_{trial_id:04d}.json"
    result_path = f"results/result_{trial_id:04d}.json"
    os.makedirs("results", exist_ok=True)
    
    cfg = load_config(config_path)

    # Load Data
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_DIR = "../datasets"

    X_train = torch.load(f"{DATA_DIR}/X_train.pt", map_location=device).float()
    y_train = torch.load(f"{DATA_DIR}/y_train.pt", map_location=device).long()
    X_val = torch.load(f"{DATA_DIR}/X_val.pt", map_location=device).float()
    y_val = torch.load(f"{DATA_DIR}/y_val.pt", map_location=device).long()

    start_time = time.time()
    model = CNN_GD(
        channels=3,
        img_size=32,
        num_classes=10,
        num_conv=cfg["num_conv"],
        num_fc=cfg["num_fc"],
        num_filters=cfg["num_filters"],
        pool_size=2,
    )

    val_acc = model.train_model(
        X_train, y_train, X_val, y_val,
        lr=cfg["lr"],
        batch_size=cfg["batch_size"],
        l2_param=cfg["l2_param"],
        epochs=50,
        stop_early=3,
        max_time=300
    )
    runtime = time.time() - start_time

    result = {
        "trial_id": cfg["trial_id"],
        "config": cfg,
        "val_acc": val_acc,
        "runtime_sec": runtime
    }

    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

if __name__ == "__main__":
    main()