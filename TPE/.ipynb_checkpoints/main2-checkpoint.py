import torch
from search2 import run_tpe_search

X_train = torch.load("../datasets/X_train.pt")
y_train = torch.load("../datasets/y_train.pt")
X_val = torch.load("../datasets/X_val.pt")
y_val = torch.load("../datasets/y_val.pt")

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

tpe, best_cfg, best_loss = run_tpe_search(
    X_train, y_train,
    X_val, y_val,
    channels=3,
    img_size=32,
    num_classes=10,
    n_trials=100,          
    epochs=50,
    log_file="tpe_trials.json",
    resume=True
)

print("Best config:", best_cfg)
print("Best loss:", best_loss)