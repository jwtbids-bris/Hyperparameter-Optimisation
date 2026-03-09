import os
import torch
from torchvision import datasets

os.makedirs("datasets", exist_ok=True)

train = datasets.CIFAR10(root="./data", train=True, download=True)
test = datasets.CIFAR10(root="./data", train=False, download=True)

X_train = torch.from_numpy(train.data).float().permute(0, 3, 1, 2) / 255.0
X_test = torch.from_numpy(test.data).float().permute(0, 3, 1, 2) / 255.0
y_train = torch.tensor(train.targets).long()
y_test = torch.tensor(test.targets).long()

mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

g = torch.Generator().manual_seed(42)
perm = torch.randperm(len(X_test), generator=g)
val_idx = perm[:5000]
test_idx = perm[5000:]

torch.save(X_train, "datasets/X_train.pt")
torch.save(y_train, "datasets/y_train.pt")
torch.save(X_test[val_idx], "datasets/X_val.pt")
torch.save(y_test[val_idx], "datasets/y_val.pt")
torch.save(X_test[test_idx], "datasets/X_test.pt")
torch.save(y_test[test_idx], "datasets/y_test.pt")