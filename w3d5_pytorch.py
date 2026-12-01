import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.churn.evaluate import best_threshold, load_config, net_value
from src.churn.explain import to_dense
from src.churn.features import build_preprocess, load_telco
from src.churn.mlp import ChurnMLP, predict_proba, train_mlp

torch.set_num_threads(2)
pd.set_option("display.width", 120)
cfg = load_config()
biz, SEED = cfg["business"], cfg["modelling"]["seed"]

# ---- Step 2: tensors
a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("shape", tuple(a.shape), "| dtype", a.dtype, "| sum over rows:", a.sum(dim=0).tolist(), "| mean of all:", a.mean().item())
col = torch.tensor([[10.0], [20.0]])
print("broadcasting (2x3) + (2x1):", (a + col).tolist())
W = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
print("matrix product (2x3) @ (3x2):", (a @ W).tolist())
x64 = torch.from_numpy(np.array([1.0, 2.0]))
print("numpy default dtype becomes:", x64.dtype, "| after .float():", x64.float().dtype)



# ---- Step 3: autograd on one neuron, checked against hand-derived gradients
x, target = torch.tensor(2.0), torch.tensor(1.0)
w, b = torch.tensor(0.5, requires_grad=True), torch.tensor(-1.0, requires_grad=True)
p = torch.sigmoid(w * x + b)                       # forward: z = 0, so p = 0.5
loss = -(target * torch.log(p) + (1 - target) * torch.log(1 - p))
loss.backward()                                    # backward: fills w.grad and b.grad
print(f"forward p = {p.item():.3f} | loss = {loss.item():.4f}")
print(f"autograd: dL/dw = {w.grad.item():.4f}, dL/db = {b.grad.item():.4f}")
print(f"by hand : dL/dw = {((p - target) * x).item():.4f}, dL/db = {(p - target).item():.4f}")



# ---- Step 4: backprop through a 2-layer network written by hand, checked against autograd
g = torch.Generator().manual_seed(0)
Xs = torch.randn(5, 3, generator=g)
ys = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
W1 = torch.randn(3, 4, generator=g, requires_grad=True)
b1 = torch.zeros(4, requires_grad=True)
W2 = torch.randn(4, 1, generator=g, requires_grad=True)
b2 = torch.zeros(1, requires_grad=True)
h_pre = Xs @ W1 + b1
h = torch.relu(h_pre)
z = (h @ W2 + b2).squeeze(1)
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, ys)
loss.backward()                                    # autograd's answer
with torch.no_grad():                              # our answer, applying the chain rule by hand
    n = len(ys)
    dz = (torch.sigmoid(z) - ys) / n               # dL/dz for BCE with logits
    dW2 = h.T @ dz.unsqueeze(1)
    db2 = dz.sum().unsqueeze(0)
    dh = dz.unsqueeze(1) @ W2.T
    dh_pre = dh * (h_pre > 0).float()              # ReLU passes the gradient only where input > 0
    dW1 = Xs.T @ dh_pre
    db1 = dh_pre.sum(dim=0)
worst = max((W1.grad - dW1).abs().max().item(), (b1.grad - db1).abs().max().item(),
            (W2.grad - dW2).abs().max().item(), (b2.grad - db2).abs().max().item())
print(f"loss = {loss.item():.4f} | largest difference between hand-made and autograd gradients: {worst:.1e}")
n_params = sum(t.numel() for t in (W1, b1, W2, b2))
print("parameters in this tiny network:", n_params)


# ---- Step 5: data, same split as Days 2 to 4, preprocessing learned on training rows only
df = load_telco()
X, y = df.drop(columns="churned"), df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=SEED)
prep = build_preprocess().fit(X_train)
Xtr_all, Xte = to_dense(prep.transform(X_train)), to_dense(prep.transform(X_test))
ytr_all, yte = y_train.to_numpy(), y_test.to_numpy()
print("input features:", Xtr_all.shape[1], "| train rows:", len(Xtr_all), "| test rows:", len(Xte))
Xtr, Xva, ytr, yva = train_test_split(Xtr_all, ytr_all, test_size=0.2, stratify=ytr_all, random_state=1)
print("fit / validation / test rows:", len(Xtr), len(Xva), len(Xte))
base_loss = -(ytr.mean() * np.log(ytr.mean()) + (1 - ytr.mean()) * np.log(1 - ytr.mean()))
print(f"loss of always predicting the base rate: {base_loss:.3f}")


# ---- Step 6: training loop, two configurations
configs = {
    "Big, no regularization": dict(hidden=(256, 128), dropout=0.0, weight_decay=0.0, patience=1000, max_epochs=60),
    "Small + dropout + early stopping": dict(hidden=(64, 32), dropout=0.3, weight_decay=1e-4, patience=15, max_epochs=200),
}
curves, rows = {}, []
for name, kw in configs.items():
    m, h = train_mlp(Xtr, ytr, Xva, yva, seed=0, **kw)
    curves[name] = h
    n_par = sum(p.numel() for p in m.parameters())
    rows.append({"config": name, "parameters": n_par, "best epoch": h["best_epoch"], "epochs run": h["epochs_run"],
                 "train loss (last)": h["train_loss"][-1], "val loss (best)": h["best_val_loss"],
                 "val loss (last)": h["val_loss"][-1], "val PR-AUC (best model)": average_precision_score(yva, predict_proba(m, Xva))})
print(pd.DataFrame(rows).round(3).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for axis, (name, h) in zip(ax, curves.items()):
    axis.plot(h["train_loss"], label="train")
    axis.plot(h["val_loss"], label="validation")
    axis.axvline(h["best_epoch"] - 1, color="grey", ls="--")
    axis.set(title=name, xlabel="epoch", ylabel="log loss")
    axis.legend()
plt.tight_layout()
plt.savefig("reports/mlp_learning_curves.png", dpi=150)
plt.close()



# ---- Step 7: honest evaluation, out-of-fold threshold, five seeds
cv = StratifiedKFold(n_splits=cfg["modelling"]["cv_folds"], shuffle=True, random_state=0)
oof = np.zeros(len(Xtr_all))
for tr_idx, va_idx in cv.split(Xtr_all, ytr_all):
    inner_tr, inner_va = train_test_split(tr_idx, test_size=0.2, stratify=ytr_all[tr_idx], random_state=1)
    m, _ = train_mlp(Xtr_all[inner_tr], ytr_all[inner_tr], Xtr_all[inner_va], ytr_all[inner_va], seed=0)
    oof[va_idx] = predict_proba(m, Xtr_all[va_idx])
thr, _ = best_threshold(ytr_all, oof, X_train["MonthlyCharges"], biz)
print(f"MLP out-of-fold PR-AUC {average_precision_score(ytr_all, oof):.3f} | ROC-AUC {roc_auc_score(ytr_all, oof):.3f} | threshold {thr}")

seed_rows, test_probs = [], []
for seed in range(5):
    m, h = train_mlp(Xtr, ytr, Xva, yva, seed=seed)
    p = predict_proba(m, Xte)
    test_probs.append(p)
    flag = p >= thr
    seed_rows.append({"seed": seed, "best epoch": h["best_epoch"], "test PR-AUC": average_precision_score(yte, p),
                      "test ROC-AUC": roc_auc_score(yte, p), "Brier": brier_score_loss(yte, p),
                      "net value": net_value(yte, flag, X_test["MonthlyCharges"], biz)})
seeds = pd.DataFrame(seed_rows)
print(seeds.round(3).to_string(index=False))
print("mean over 5 seeds:", seeds[["test PR-AUC", "test ROC-AUC", "Brier", "net value"]].mean().round(3).to_dict())
print("std  over 5 seeds:", seeds[["test PR-AUC", "test ROC-AUC", "Brier", "net value"]].std().round(3).to_dict())
p_ens = np.mean(test_probs, axis=0)
ens = {"test PR-AUC": average_precision_score(yte, p_ens), "test ROC-AUC": roc_auc_score(yte, p_ens),
       "Brier": brier_score_loss(yte, p_ens), "net value": float(net_value(yte, p_ens >= thr, X_test["MonthlyCharges"], biz))}
print("average of the 5 networks:", {k: round(v, 3) for k, v in ens.items()})



# ---- Step 8: one results table for the project
prev = pd.read_csv("reports/model_comparison.csv").set_index("model")
table = pd.DataFrame([
    {"model": "Logistic regression", "test PR-AUC": prev.loc["Logistic regression", "test PR-AUC"], "test ROC-AUC": prev.loc["Logistic regression", "test ROC-AUC"],
     "Brier": prev.loc["Logistic regression", "Brier"], "net value": prev.loc["Logistic regression", "net value"]},
    {"model": "XGBoost (tuned)", "test PR-AUC": prev.loc["XGBoost (tuned)", "test PR-AUC"], "test ROC-AUC": prev.loc["XGBoost (tuned)", "test ROC-AUC"],
     "Brier": prev.loc["XGBoost (tuned)", "Brier"], "net value": prev.loc["XGBoost (tuned)", "net value"]},
    {"model": "MLP (mean of 5 seeds)", **seeds[["test PR-AUC", "test ROC-AUC", "Brier", "net value"]].mean().to_dict()},
    {"model": "MLP (average of 5 nets)", **ens},
])
print(table.round(3).to_string(index=False))
table.to_csv("reports/final_model_comparison.csv", index=False)



# ---- Step 9: save and reload the network, checking that predictions are identical
m, h = train_mlp(Xtr, ytr, Xva, yva, seed=0)
torch.save({"state_dict": m.state_dict(), "n_in": Xtr.shape[1], "hidden": (64, 32), "dropout": 0.3, "threshold": thr},
           "models/churn_mlp.pt")
joblib.dump(prep, "models/churn_mlp_prep.joblib")
ckpt = torch.load("models/churn_mlp.pt", weights_only=True)
m2 = ChurnMLP(ckpt["n_in"], ckpt["hidden"], ckpt["dropout"])
m2.load_state_dict(ckpt["state_dict"])
print("reloaded network gives identical test predictions:", bool(np.allclose(predict_proba(m, Xte), predict_proba(m2, Xte), atol=1e-6)))



# ---- Exercises (solutions)
n_params_mlp = sum(p.numel() for p in ChurnMLP(Xtr.shape[1], (64, 32), 0.3).parameters())
assert n_params_mlp == (Xtr.shape[1] * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)

t = torch.tensor(3.0, requires_grad=True)
(t ** 2 + 2 * t).backward()
assert abs(t.grad.item() - 8.0) < 1e-6

big = curves["Big, no regularization"]
gap_big = big["val_loss"][-1] - big["val_loss"][big["best_epoch"] - 1]
assert gap_big > 0

best_xgb_pr = prev.loc["XGBoost (tuned)", "test PR-AUC"]
mlp_beats_xgb = bool(seeds["test PR-AUC"].mean() > best_xgb_pr)
spread = float(seeds["test PR-AUC"].max() - seeds["test PR-AUC"].min())
assert spread < 0.05
print(f"parameters: {n_params_mlp} | d/dt (t^2 + 2t) at t=3: {t.grad.item():.0f} | big net val loss rose by {gap_big:.3f} after its best epoch")
print(f"MLP mean PR-AUC beats XGBoost: {mlp_beats_xgb} | seed spread in PR-AUC: {spread:.3f}")
print("All exercises passed!")



