import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class ChurnMLP(nn.Module):
    """A small feed-forward network: Linear -> ReLU -> Dropout, repeated, then one output logit."""

    def __init__(self, n_in, hidden=(64, 32), dropout=0.3):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)  # raw logits, not probabilities


def to_tensor(a, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a, dtype="float32" if dtype == torch.float32 else "float64"))


def train_mlp(X_tr, y_tr, X_va, y_va, hidden=(64, 32), dropout=0.3, lr=1e-3, weight_decay=1e-4,
              batch_size=128, max_epochs=200, patience=15, seed=0):
    """Train with mini-batches, Adam and early stopping on validation loss. Returns (best model, history)."""
    torch.manual_seed(seed)
    Xt, yt, Xv, yv = map(to_tensor, (X_tr, y_tr, X_va, y_va))
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = ChurnMLP(Xt.shape[1], hidden, dropout)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            opt.zero_grad()                  # 1. clear old gradients
            loss = loss_fn(model(xb), yb)    # 2. forward pass and loss
            loss.backward()                  # 3. backpropagation: fill .grad of every parameter
            opt.step()                       # 4. update the weights
            running += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()
        history["train_loss"].append(running / len(Xt))
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-5:
            best_val, best_state, best_epoch, wait = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    history["best_epoch"], history["best_val_loss"], history["epochs_run"] = best_epoch, best_val, epoch
    return model, history


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(to_tensor(X))).numpy()


