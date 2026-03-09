import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import time

class CNN_GD(nn.Module): ## Inherets from torch.nn.Module for optimisation
    
    def __init__(self, channels, img_size, num_classes,
                 num_conv, num_fc, num_filters, pool_size, seed = 42): # Hyperparameters
        
        super().__init__() # Inherit parent class properties
        torch.manual_seed(seed)

        # Store hyperparameters
        self.num_conv = num_conv
        self.num_fc = num_fc
        self.num_filters = num_filters
        self.pool_size = pool_size

        self.convs = nn.ModuleList()
        self.pool = nn.MaxPool2d(pool_size)

        ## Initialise Conv layers
        for i in range(num_conv):
            in_ch = channels if i == 0 else num_filters
            self.convs.append(nn.Conv2d(in_ch, num_filters, kernel_size=3, padding=1))

        # Flatten dim after pooling each conv
        h = img_size // (pool_size ** num_conv)
        w = img_size // (pool_size ** num_conv)
        self.flat_dim = num_filters * h * w

        self.fcs = nn.ModuleList()
        in_dim = self.flat_dim
        for i in range(num_fc):
            out_dim = num_filters if i < num_fc - 1 else num_classes
            self.fcs.append(nn.Linear(in_dim, out_dim))
            in_dim = out_dim

    ## Forward Pass ###
    def forward(self, X):

        # Conv Layers
        for conv in self.convs:
            X = F.relu(conv(X))
            X = self.pool(X)

        X = X.view(X.size(0), -1) # Flatten

        # FC Layers
        for i, fc in enumerate(self.fcs):
            X = fc(X)
            if i < len(self.fcs) - 1:
                X = F.relu(X)

        return X  # logits

    ### TRAIN MODEL ###
    def train_model(self, X_train, y_train, X_val, y_val,
                    lr, batch_size, l2_param,
                    epochs, stop_early=None, max_time=None,
                    return_best_val_loss=False):    # Added this so TPE can track loss 
        # Use GPU if possible
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
    
        # Enable cudnn autotuner
        torch.backends.cudnn.benchmark = True
    
        # Move full dataset to device once
        X_train = X_train.to(device)
        y_train = y_train.to(device)
        X_val = X_val.to(device)
        y_val = y_val.to(device)
    
        # Use Adam optimiser and log loss
        optimiser = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=l2_param)
        criterion = nn.CrossEntropyLoss()
    
        # initialise:
        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0
        start_time = time.time()
    
        n_train = X_train.shape[0]
        n_val = X_val.shape[0]
    
        # Every epoch:
        for epoch in range(epochs):
    
            self.train()  # train mode
    
            # Shuffle training data indices
            perm = torch.randperm(n_train, device=device)
    
            # Batch data
            for i in range(0, n_train, batch_size):
    
                idx = perm[i:i+batch_size]
                Xb = X_train[idx]
                yb = y_train[idx]
    
                optimiser.zero_grad(set_to_none=True)
    
                logits = self.forward(Xb)
                loss = criterion(logits, yb)
    
                loss.backward()
                optimiser.step()
    
            # Validation loss for early stopping
            self.eval()
            val_loss = 0.0
            total_val = 0
    
            # Batch when calculating loss
            with torch.no_grad():
                for i in range(0, n_val, batch_size):
    
                    xb = X_val[i:i+batch_size]
                    yb = y_val[i:i+batch_size]
    
                    logits = self.forward(xb)
                    loss = criterion(logits, yb)
    
                    val_loss += loss.item() * yb.size(0)
                    total_val += yb.size(0)
    
            val_loss /= total_val
    
            # Count epochs without improvement
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
    
            # Early stopping
            if stop_early is not None and stop_early > 0 and epochs_no_improve >= stop_early:
                break
    
            # Cutoff time
            elapsed = time.time() - start_time
            if max_time is not None and elapsed >= max_time:
                break
    
        if best_state is not None:
            self.load_state_dict(best_state)
            
        final_val_acc = self.accuracy(X_val, y_val)
            
        if return_best_val_loss:
            return best_val_loss, final_val_acc
        return final_val_acc

    # Predict using trained model:
    def predict(self, X):
        device = next(self.parameters()).device
        self.eval()
        with torch.no_grad():
            logits = self.forward(X.to(device))
            return torch.argmax(logits, dim=1).cpu()

    # Print accuracy from some true labels:
    def accuracy(self, X, y_true, batch_size=1000):
        device = next(self.parameters()).device
        self.eval()
        correct = 0
        total = 0
    
        with torch.no_grad():
            for i in range(0, X.shape[0], batch_size):
                xb = X[i:i+batch_size].to(device)
                yb = y_true[i:i+batch_size].to(device)
    
                logits = self.forward(xb)
                preds = torch.argmax(logits, dim=1)
    
                correct += (preds == yb).sum().item()
                total += yb.size(0)
    
        return correct / total