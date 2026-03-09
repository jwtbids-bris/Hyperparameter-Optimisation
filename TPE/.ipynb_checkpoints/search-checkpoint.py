from tpe import TPE
from cnn import CNN_GD
import json
import os
import time

# To be called from main.py
def run_tpe_search(X_train, y_train, X_val, y_val,
                   channels, img_size, num_classes,
                   n_trials=30, epochs=50, seed=42,
                   log_file="tpe_trials.json"):

    tpe = TPE(seed=seed)

    for trial_id in range(n_trials):
        cfg = tpe.suggest()

        model = CNN_GD(
            channels=channels,
            img_size=img_size,
            num_classes=num_classes,
            num_conv=cfg["num_conv"],
            num_fc=cfg["num_fc"],
            num_filters=cfg["num_filters"],
            pool_size=2,
            seed=seed + trial_id # for randomisation
        )
        start_time = time.time()
        val_loss, val_acc = model.train_model(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            lr=cfg["lr"],
            batch_size=cfg["batch_size"],
            l2_param=cfg["l2_param"],
            epochs=epochs,
            stop_early=3,
            return_best_val_loss=True
        )
        runtime = time.time() - start_time
        tpe.observe(cfg, val_loss)
        trial_record = {
            "trial_id": trial_id,
            "config": {
                "trial_id": trial_id,
                **cfg
            },
            "val_acc": val_acc,
            "val_loss": val_loss,
            "runtime_sec": runtime
        }
        log_trial_json(log_file, trial_record)
        print(f"Trial {trial_id} | loss={val_loss:.4f} | acc={val_acc:.4f} | time={runtime:.2f}s")

    return tpe
    
# write trial to json file
def log_trial_json(file_path, trial_data):
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            data = json.load(f)
    else:
        data = []

    data.append(trial_data)

    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)