#!/usr/bin/env python
"""
Giải thích mô hình (XAI) cho Baseline và Student (FGL) trên Mackey-Glass.

Hai giai đoạn, chạy từ repro/build/mackey_glass:

  # 1) Huấn luyện lại đúng cấu hình `diag` của ablation_exp.py và lưu checkpoint (~45 phút / lần)
  PYTHONPATH=. python exp/xai_exp.py --stage train   --arch rnn --lookback 1  --seed 42

  # 2) Tính độ nhạy / Integrated Gradients từ checkpoint (vài giây)
  PYTHONPATH=. python exp/xai_exp.py --stage explain --arch rnn --lookback 1  --seed 42

Đầu ra: results/xai/<arch>_lb<L>_seed<s>.pt (checkpoint, gitignore) và
        results/xai/<arch>_lb<L>_seed<s>_xai.npz (số liệu để vẽ trong hinh_luanvan.ipynb).

Đại lượng được giải thích là "bin kỳ vọng" E[k] = sum_k k * softmax(logits)_k, một đại lượng khả vi
theo đầu vào (khác với argmax). Tất cả chỉ đúng cho Mackey-Glass và một seed.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from exp.base_exp import train_student_model, device
from utils.utils import RNN, create_time_series_dataset

OUT = Path("results/xai")
HIDDEN, LAYERS, NUM_BINS, HORIZON = 128, 2, 50, 5


def tag(a):
    return f"{a.arch}_lb{a.lookback}_seed{a.seed}"


def stage_train(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = train_student_model(
        student_horizon=HORIZON, alpha=a.alpha, num_bins=NUM_BINS, val_size=0.2, test_size=0.2,
        epochs=20, temperature=4, lookback_window=a.lookback, batch_size=1, seed=a.seed,
        arch=a.arch, return_models=True,
    )
    torch.save({k: m.state_dict() for k, m in r["models"].items()}, OUT / f"{tag(a)}.pt")
    meta = {k: r[k] for k in ("teacher", "baseline", "student")}
    meta["seconds"] = round(time.time() - t0, 1)
    json.dump(meta, open(OUT / f"{tag(a)}_metrics.json", "w"), indent=1)
    print("SAVED", tag(a), meta, flush=True)


def expected_bin(model, x):
    p = torch.softmax(model(x), dim=1)
    k = torch.arange(p.size(1), device=p.device, dtype=p.dtype)
    return (p * k).sum(dim=1)


def load_models(a):
    ck = torch.load(OUT / f"{tag(a)}.pt", map_location=device)
    ms = {}
    for k in ("baseline", "student"):
        m = RNN(a.lookback, HIDDEN, NUM_BINS, LAYERS, cell_type=a.arch).to(device)
        m.load_state_dict(ck[k]); m.eval()
        ms[k] = m
    return ms


def stage_explain(a):
    ms = load_models(a)
    with open("data.pkl", "rb") as f:
        data = pickle.load(f)
    student_train, _, student_test, _, _ = create_time_series_dataset(
        data=data, lookback_window=a.lookback, forecasting_horizon=HORIZON, num_bins=NUM_BINS,
        val_size=0.2, test_size=0.2, offset=0, batch_size=1)
    X, Y = [], []
    for _, x, y in student_test:
        X.append(x.float().view(1, a.lookback).numpy()); Y.append(float(y.view(-1)[0]))
    X = np.concatenate(X); Y = np.array(Y)
    Xt = torch.tensor(X, dtype=torch.float32, device=device).view(-1, 1, a.lookback)
    res = {"x_test": X, "y_test": Y}

    # đầu vào nền của IG: trung bình đầu vào tập huấn luyện, cùng đơn vị (chỉ số bin) với đầu vào mô hình
    Xtr, Ytr = [], []
    for _, x, y in student_train:
        Xtr.append(x.float().view(1, a.lookback).numpy()); Ytr.append(float(y.view(-1)[0]))
    res["x_train"] = np.concatenate(Xtr); res["y_train"] = np.array(Ytr)
    mu = float(res["x_train"].mean())
    res["x_mean"] = mu

    for name, m in ms.items():
        with torch.no_grad():
            res[f"{name}_argbin"] = m(Xt).argmax(1).cpu().numpy()
            res[f"{name}_ebin"] = expected_bin(m, Xt).cpu().numpy()
            res[f"{name}_p"] = torch.softmax(m(Xt), dim=1).cpu().numpy().astype(np.float32)

    if a.lookback == 1:
        # độ nhạy cục bộ dE[k]/dx và đường đáp ứng trên lưới đều
        grid = np.linspace(X.min(), X.max(), 200, dtype=np.float32)
        G = torch.tensor(grid, device=device).view(-1, 1, 1)
        res["grid"] = grid
        for name, m in ms.items():
            g = G.clone().requires_grad_(True)
            e = expected_bin(m, g)
            (grad,) = torch.autograd.grad(e.sum(), g)
            res[f"{name}_grid_ebin"] = e.detach().cpu().numpy()
            res[f"{name}_grid_grad"] = grad.view(-1).cpu().numpy()
    else:
        from captum.attr import IntegratedGradients
        n = min(500, len(Xt))
        idx = np.linspace(0, len(Xt) - 1, n).astype(int)
        xs = Xt[idx]
        base = torch.full_like(xs, mu)
        for name, m in ms.items():
            m.train()  # cuDNN RNN chỉ cho backward ở train mode; dropout tắt bên dưới
            for mod in m.modules():
                if isinstance(mod, torch.nn.RNNBase):
                    mod.dropout = 0.0
            ig = IntegratedGradients(lambda z, mm=m: expected_bin(mm, z))
            attr, delta = ig.attribute(xs, baselines=base, n_steps=64, return_convergence_delta=True)
            attr = attr.view(n, a.lookback).detach().cpu().numpy()
            res[f"{name}_ig"] = attr
            res[f"{name}_ig_delta"] = delta.detach().cpu().numpy()
            m.eval()
        res["ig_idx"] = idx

    np.savez(OUT / f"{tag(a)}_xai.npz", **res)
    print("SAVED", OUT / f"{tag(a)}_xai.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "explain"])
    ap.add_argument("--arch", default="rnn", choices=["rnn", "lstm", "gru"])
    ap.add_argument("--lookback", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alpha", type=float, default=0.5)
    a = ap.parse_args()
    (stage_train if a.stage == "train" else stage_explain)(a)
