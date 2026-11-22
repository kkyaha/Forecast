"""Phân tích thí nghiệm đổi lõi LSTM -> GRU trên CHB-MIT (core_swap_chbmit.py, bản v2).

Đọc kết quả trong results_core_swap/, in mọi số liệu dùng trong luận văn (Chương 6, 7) và vẽ hình.
Chạy từ repro/build/CHBMIT/:
    python exp/analyze_core_swap.py --fig ../../../docs/mau-latex-tieu-luan/hinh/kq-chbmit-coreswap

Tệp đầu vào:
  v2_noshuffle.csv  - shuffle=False (như code tác giả), 5 trial, AUC trên logit
  v2_shuffle.csv    - shuffle=True, 5 trial, AUC trên logit (BN 3 chạy bù ở phiên riêng do hết RAM)
  logs_v2/*.log     - log chẩn đoán: số mẫu mỗi lớp, tỉ lệ dự đoán lớp 1
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_core_swap")
PATIENTS = [1, 3, 5]
STAGES = [("baseline", "Baseline"), ("fgl", "FGL")]
CORES = [("lstm", "LSTM", "#2a78d6", "o"), ("gru", "GRU", "#eb6834", "s")]


def load(name):
    return pd.read_csv(os.path.join(HERE, name))


def summary(d, title):
    x = d[d.stage != "teacher"]
    print(f"\n===== {title} =====")
    print(x.groupby(["patient", "stage", "core"]).auc.agg(["mean", "std", "min", "max"])
          .round(3).unstack("core").to_string())
    m = x.groupby(["patient", "stage", "core"]).auc.mean().unstack(["stage", "core"])
    print("Trung bình 3 bệnh nhân (mỗi BN một điểm):")
    print(m.mean().round(3).unstack().to_string())
    print("Teacher:")
    print(d[d.stage == "teacher"].pivot(index="patient", columns="core", values="auc").round(3).to_string())


def paired(d, title):
    """Kiểm định ghép cặp theo trial (cùng seed): GRU vs LSTM và FGL vs Baseline."""
    x = d[d.stage != "teacher"]
    print(f"\n===== Kiểm định ghép cặp ({title}) =====")
    for (p, s), g in x.groupby(["patient", "stage"]):
        w = g.pivot(index="trial", columns="core", values="auc")
        diff = w.gru - w.lstm
        ci = stats.t.interval(0.95, len(diff) - 1, diff.mean(), stats.sem(diff))
        print(f"BN{p} {s:8s} GRU-LSTM={diff.mean():+.3f} KTC95=[{ci[0]:+.3f};{ci[1]:+.3f}] "
              f"t p={stats.ttest_rel(w.gru, w.lstm).pvalue:.3f} "
              f"Wilcoxon p={stats.wilcoxon(w.gru, w.lstm).pvalue:.3f} GRU thắng {(diff > 0).sum()}/{len(diff)}")
    for (p, c), g in x.groupby(["patient", "core"]):
        w = g.pivot(index="trial", columns="stage", values="auc")
        diff = w.fgl - w.baseline
        ci = stats.t.interval(0.95, len(diff) - 1, diff.mean(), stats.sem(diff))
        print(f"BN{p} {c:4s} FGL-Base={diff.mean():+.3f} KTC95=[{ci[0]:+.3f};{ci[1]:+.3f}] "
              f"t p={stats.ttest_rel(w.fgl, w.baseline).pvalue:.3f} FGL thắng {(diff > 0).sum()}/{len(diff)}")


def collapse():
    """Đếm số lần chạy mà mô hình dự đoán gần như toàn bộ tập test về một lớp."""
    print("\n===== Suy biến về một lớp (tỉ lệ dự đoán lớp 1 <= 0.01 hoặc >= 0.99) =====")
    pat = re.compile(r"\[test (baseline|fgl) \d\].*tỉ lệ dự đoán lớp 1: ([0-9.]+)")
    for shuf in (0, 1):
        n = k = 0
        for f in sorted(glob.glob(os.path.join(HERE, "logs_v2", f"P*_shuffle{shuf}.log"))):
            for line in open(f, encoding="utf-8"):
                mt = pat.search(line)
                if mt:
                    r = float(mt.group(2)); n += 1; k += (r <= 0.01 or r >= 0.99)
        print(f"shuffle={bool(shuf)}: {k}/{n} lần chạy Baseline/FGL suy biến")
    print("Kích thước tập test (từ log):")
    seen = set()
    for f in sorted(glob.glob(os.path.join(HERE, "logs_v2", "P*_shuffle0.log"))):
        for line in open(f, encoding="utf-8"):
            mt = re.search(r"\[test (teacher|baseline 0)\] lớp (\{.*?\})", line)
            if mt and (f, mt.group(1)) not in seen:
                seen.add((f, mt.group(1))); print(" ", os.path.basename(f)[:2], mt.group(1), mt.group(2))


def figure(dn, ds, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    groups = [(p, s, sl) for p in PATIENTS for s, sl in STAGES]
    for ax, d, title in [(axes[0], dn, "(a) shuffle=False (như mã gốc)"),
                         (axes[1], ds, "(b) shuffle=True")]:
        for gi, (p, s, _) in enumerate(groups):
            for ci, (c, cl, col, mk) in enumerate(CORES):
                v = d[(d.patient == p) & (d.stage == s) & (d.core == c)].auc.values
                xc = gi + (ci - 0.5) * 0.34
                jit = np.linspace(-0.07, 0.07, len(v))
                ax.scatter(xc + jit, v, s=22, color=col, marker=mk, edgecolor="white", linewidth=0.8,
                           zorder=3, label=cl if gi == 0 else None)
                ax.plot([xc - 0.13, xc + 0.13], [v.mean()] * 2, color="#333333", lw=1.6, zorder=4)
        ax.axhline(0.5, color="#999999", ls=":", lw=1)
        for b in (1.5, 3.5):
            ax.axvline(b, color="#dddddd", lw=0.8)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{sl}\nBN {p}" for p, _, sl in groups])
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("AUC-ROC (mỗi điểm một trial)")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#333333", lw=1.6)); l.append("Trung bình 5 trial")
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    print(f"\nĐã lưu hình: {out}.pdf / .png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default=None, help="đường dẫn (không đuôi) để lưu hình")
    a = ap.parse_args()
    dn, ds = load("v2_noshuffle.csv"), load("v2_shuffle.csv")
    summary(dn, "shuffle=False"); summary(ds, "shuffle=True")
    paired(dn, "shuffle=False"); paired(ds, "shuffle=True")
    collapse()
    if a.fig:
        figure(dn, ds, a.fig)


if __name__ == "__main__":
    main()
