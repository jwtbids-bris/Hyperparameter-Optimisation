from tpe import TPE
from cnn import CNN_GD
import json
import os
import time


def load_previous_trials(log_file):
    if not os.path.exists(log_file):
        return []

    with open(log_file, "r") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"{log_file} must contain a list of trial records")

    return data


def hydrate_tpe_from_log(tpe, trial_records):
    for rec in trial_records:
        cfg = rec["config"].copy()

        # remove nested trial_id if present inside config
        cfg.pop("trial_id", None)

        tpe.observe(cfg, float(rec["val_loss"]))


def log_trial_json(file_path, trial_data):
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            data = json.load(f)
    else:
        data = []

    data.append(trial_data)

    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)


def run_tpe_search(
    X_train, y_train, X_val, y_val,
    channels, img_size, num_classes,
    n_trials=30, epochs=50, seed=42,
    log_file="tpe_trials.json",
    resume=True
):
    tpe = TPE(seed=seed)

    previous_trials = load_previous_trials(log_file) if resume else []
    hydrate_tpe_from_log(tpe, previous_trials)

    start_trial_id = len(previous_trials)
    end_trial_id = start_trial_id + n_trials

    print(f"Loaded {start_trial_id} previous trials from {log_file}")

    for trial_id in range(start_trial_id, end_trial_id):
        cfg = tpe.suggest()

        model = CNN_GD(
            channels=channels,
            img_size=img_size,
            num_classes=num_classes,
            num_conv=cfg["num_conv"],
            num_fc=cfg["num_fc"],
            num_filters=cfg["num_filters"],
            pool_size=2,
            seed=seed + trial_id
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
                **cfg
            },
            "val_acc": float(val_acc),
            "val_loss": float(val_loss),
            "runtime_sec": float(runtime)
        }

        log_trial_json(log_file, trial_record)
        print(f"Trial {trial_id} | loss={val_loss:.4f} | acc={val_acc:.4f} | time={runtime:.2f}s")

    best_cfg, best_loss = tpe.best_trial()
    return tpe, best_cfg, best_loss