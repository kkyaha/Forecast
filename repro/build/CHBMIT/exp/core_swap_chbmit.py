"""Cải tiến: thay lõi hồi quy của CNN-LSTM (LSTM -> GRU) trên CHB-MIT, giống cải tiến đã làm với Mackey-Glass.

Chạy từ repro/build/CHBMIT/:
    PYTHONPATH=. python exp/core_swap_chbmit.py --patient 1 --core gru

Mỗi lần chạy, cho một bệnh nhân và một lõi:
  1. Teacher (phát hiện cơn)       — như seizure_detection.py: SGD, tối đa 50 epoch, early stopping 5
  2. Baseline (dự báo, không FGL)  — như seizure_prediction.py: Adam, 25 epoch
  3. Student FGL                   — như FGL_CHBMIT.py: Adam, 30 epoch, alpha 0.5, T 4
Mọi thứ giữ như code tác giả, chỉ đổi lõi hồi quy. Thêm: cố định seed theo trial để LSTM và GRU được
so sánh trên cùng điều kiện khởi tạo. Kết quả ghi vào core_swap_out/results.csv; phần đã có thì bỏ qua.

Chẩn đoán (bổ sung sau lần chạy đầu cho nhiều AUC tròn bất thường 0.75 / 0.25 / 0.0):
  - AUC tính trên hiệu logit (logit[1] - logit[0]) thay cho softmax, để tránh hòa điểm khi softmax bão hòa.
    AUC trên softmax vẫn được in ra để đối chiếu.
  - In số mẫu mỗi lớp của tập test và số giá trị dự đoán khác nhau.
  - --shuffle: xáo trộn batch khi huấn luyện (LỆCH khỏi code tác giả, vốn dùng shuffle=False). Khi bật,
    mặc định ghi vào core_swap_v2_shuffle/ để không lẫn với kết quả bám sát tác giả.
  - Thư mục mặc định đổi thành core_swap_v2/ (AUC logit) để không trộn với core_swap_out/ cũ (AUC softmax).
    Có thể chép teacher_P*_*.pt cũ vào core_swap_v2/ để khỏi train lại: teacher sẽ chỉ được đánh giá lại.

Bản v3 (sửa lỗi tầng hồi quy chạy dọc theo chiều batch, xem luận văn mục sec:lstm-batch):
  - --arch batch (mặc định): mô hình gốc của tác giả. Sau hai khối tích chập, mỗi mẫu bị làm phẳng thành
    vector 1920 chiều rồi đưa cả batch (B, 1920) vào nn.LSTM; PyTorch coi đó là MỘT chuỗi dài B, nên
    dự đoán của một mẫu phụ thuộc các mẫu đứng trước nó trong batch.
  - --arch time: giữ nguyên phần tích chập, nhưng giữ lại trục thời gian của đặc trưng (B, 32, 1, 5, 12)
    -> (B, 5, 32*12): tầng hồi quy chạy qua 5 bước thời gian TRONG mỗi cửa sổ EEG, lấy đầu ra bước cuối.
    Mỗi mẫu được xử lý độc lập. Thư mục mặc định: core_swap_v3_time_{shuffle|noshuffle}_{core}.
  - Mỗi lần đánh giá in "phụ thuộc batch": chênh lệch logit lớn nhất giữa chạy cả lô và chạy từng mẫu
    (arch time phải ~0).
  - Dữ liệu được ép float32 một lần lúc nạp và dùng chung bộ nhớ với tensor (torch.from_numpy), giảm RAM
    gần một nửa so với bản v2 (bản v2 bị hết RAM ở BN 3 khi chạy song song). Kết quả số không đổi vì
    bản v2 cũng đổi sang float32 trước khi huấn luyện.
"""
import argparse
import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

from models.model import CNN_LSTM_Model
from utils.model_stuff import EarlyStopping
from utils.load_signals_teacher import PrepDataTeacher
from utils.prep_data_teacher import train_val_test_split_continual_t
from utils.load_signals_student import PrepDataStudent
from utils.prep_data_student import train_val_test_split_continual_s

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


RNN_CORES = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}  # rnn: RNN thuần (tanh), như Mackey-Glass


class CNN_RNN_Time(CNN_LSTM_Model):
    """CNN-LSTM của tác giả, sửa để tầng hồi quy chạy dọc theo trục thời gian của từng cửa sổ EEG.

    Phần tích chập, fc1, fc2, dropout giữ nguyên. Đặc trưng sau pool2 có dạng (B, C, 1, T', F')
    (với CHB-MIT: C=32, T'=5, F'=12); được sắp lại thành chuỗi (B, T', C*F') cho tầng hồi quy
    (3 lớp, 512 đơn vị như bản gốc), rồi lấy đầu ra ở bước thời gian cuối.
    """

    def __init__(self, X_shape, core="lstm"):
        super().__init__(X_shape)
        self.eval()
        with torch.no_grad():
            c, d, t, f = self.features(torch.zeros(2, *X_shape[1:])).shape[1:]
        self.train()
        assert d == 1, f"trục kênh EEG chưa gộp hết sau tích chập: {d}"
        self.lstm = RNN_CORES[core](input_size=c * f, hidden_size=512, num_layers=3, batch_first=True)
        self.seq_len = t

    def features(self, x):
        x = self.pool1(F.relu(self.conv1(self.bn1(x))))
        return self.pool2(F.relu(self.conv2(self.bn2(x))))

    def forward(self, x, verbose=False):
        x = self.features(x).squeeze(2)                       # (B, C, T', F')
        x = x.permute(0, 2, 1, 3).flatten(2)                  # (B, T', C*F')
        x, _ = self.lstm(x)
        x = self.fc1(x[:, -1])                                # đầu ra bước thời gian cuối
        return self.fc2(self.dropout(x))


def make_model(core, X_shape, arch="batch"):
    """arch='batch': mô hình gốc của tác giả (core='gru' thì thay nn.LSTM bằng nn.GRU cùng kích thước).
    arch='time': tầng hồi quy chạy theo trục thời gian trong mỗi cửa sổ (CNN_RNN_Time).
    core: 'lstm' (gốc), 'gru' hoặc 'rnn' (RNN thuần), cùng kích thước 3 lớp x 512 đơn vị."""
    if arch == "time":
        return CNN_RNN_Time(X_shape, core).to(DEVICE)
    model = CNN_LSTM_Model(X_shape)
    if core != "lstm":
        model.lstm = RNN_CORES[core](input_size=32 * 60, hidden_size=512, num_layers=3, batch_first=True)
    return model.to(DEVICE)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def test_auc(model, X, y, tag=""):
    """AUC trên hiệu logit; in kèm AUC softmax và vài chẩn đoán về độ suy biến của dự đoán."""
    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(X), 256):  # chia lô để không tràn bộ nhớ GPU
            logits.append(model(torch.from_numpy(X[i:i + 256]).to(DEVICE)).cpu())
        logits = torch.cat(logits)
        # dự đoán có phụ thuộc các mẫu khác trong lô không? (arch time phải ~0)
        k = min(16, len(X))
        one = torch.cat([model(torch.from_numpy(X[j:j + 1]).to(DEVICE)).cpu() for j in range(k)])
        batch_dep = (one - logits[:k]).abs().max().item()
    score = (logits[:, 1] - logits[:, 0]).numpy().astype(np.float64)
    prob = F.softmax(logits, dim=1)[:, 1].numpy()
    auc_logit, auc_prob = roc_auc_score(y, score), roc_auc_score(y, prob)
    classes, counts = np.unique(y, return_counts=True)
    print(f"  [test{tag}] lớp {dict(zip(classes.tolist(), counts.tolist()))} | "
          f"giá trị khác nhau: softmax {len(np.unique(prob))}, logit {len(np.unique(score))} | "
          f"AUC softmax {auc_prob:.4f} -> logit {auc_logit:.4f} | "
          f"tỉ lệ dự đoán lớp 1: {(score > 0).mean():.3f} | phụ thuộc batch: {batch_dep:.2e}", flush=True)
    return auc_logit


def load(patient, kind):
    if kind == "teacher":
        st = json.load(open("teacher_settings.json"))
        i = PrepDataTeacher(patient, type="ictal", settings=st).apply()
        n = PrepDataTeacher(patient, type="interictal", settings=st).apply()
        out = train_val_test_split_continual_t(*i, *n, 0.35)
    else:
        st = json.load(open("student_settings.json"))
        i = PrepDataStudent(patient, type="ictal", settings=st).apply()
        n = PrepDataStudent(patient, type="interictal", settings=st).apply()
        out = train_val_test_split_continual_s(*i, *n, 0.35)
    del i, n
    Xtr, ytr, Xte, yte = out
    # ép float32 một lần (bản gốc đổi sang float32 ở mỗi lần train -> cùng giá trị, nhưng tốn gấp đôi RAM)
    return (np.ascontiguousarray(Xtr, dtype=np.float32), np.asarray(ytr, dtype=np.int64),
            np.ascontiguousarray(Xte, dtype=np.float32), np.asarray(yte, dtype=np.int64))


def train(model, X, y, epochs, optimizer, teacher=None, alpha=0.5, T=4.0, patience=None, shuffle=False):
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=32, shuffle=shuffle)
    ce = nn.CrossEntropyLoss()
    stopper = EarlyStopping(patience=patience, mode="min") if patience else None
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = ce(logits, yb)
            if teacher is not None:  # FGL: alpha*CE + (1-alpha)*T^2*KL(teacher || student)
                with torch.no_grad():
                    t_logits = teacher(xb)
                kd = F.kl_div(F.log_softmax(logits / T, dim=1), F.softmax(t_logits / T, dim=1),
                              reduction="batchmean") * T * T
                loss = alpha * loss + (1 - alpha) * kd
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item()
        if stopper:
            stopper.step(total / len(loader), epoch)
            if stopper.is_stopped():
                break
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", required=True)
    ap.add_argument("--core", choices=["lstm", "gru", "rnn"], default="lstm")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--shuffle", action="store_true", help="xáo trộn batch khi huấn luyện (lệch khỏi code tác giả)")
    ap.add_argument("--arch", choices=["batch", "time"], default="batch",
                    help="batch: mô hình gốc (hồi quy theo chiều batch); time: hồi quy theo trục thời gian")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None and a.arch == "batch":
        a.out = "core_swap_v2_shuffle" if a.shuffle else "core_swap_v2"
    elif a.out is None:  # mỗi lõi một thư mục để hai GPU không cùng ghi một CSV
        a.out = f"core_swap_v3_time_{'shuffle' if a.shuffle else 'noshuffle'}_{a.core}"
    os.makedirs(a.out, exist_ok=True)
    csv_f = os.path.join(a.out, "results.csv")
    done = set()
    if os.path.exists(csv_f):
        done = {(r["patient"], r["core"], r["stage"], r["trial"]) for r in csv.DictReader(open(csv_f))}

    def save(stage, trial, auc):
        new = not os.path.exists(csv_f)
        with open(csv_f, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["patient", "core", "stage", "trial", "auc"])
            w.writerow([a.patient, a.core, stage, trial, round(float(auc), 6)])
        print(f"[BN {a.patient} | {a.core} | {a.arch}] {stage:8s} trial {trial}: AUC = {auc:.4f}", flush=True)

    # đã đủ teacher + mọi trial -> bỏ qua ngay, không train lại teacher dù thiếu checkpoint
    keys = [(a.patient, a.core, "teacher", "0")] + [(a.patient, a.core, s, str(t))
                                                    for t in range(a.trials) for s in ("baseline", "fgl")]
    if all(k in done for k in keys):
        print(f"[BN {a.patient} | {a.core} | {a.arch}] đã đủ teacher và {a.trials} trial, bỏ qua", flush=True)
        return

    # 1. Teacher (một teacher cho mỗi bệnh nhân và lõi, seed 0)
    ckpt = os.path.join(a.out, f"teacher_P{a.patient}_{a.core}.pt")
    t_key = (a.patient, a.core, "teacher", "0")
    if not os.path.exists(ckpt) and t_key in done:
        # có dòng teacher nhưng mất checkpoint (vd. chỉ nạp lại CSV) -> train lại và thay dòng cũ, không ghi trùng
        print(f"[BN {a.patient} | {a.core}] mất checkpoint teacher -> train lại, bỏ dòng teacher cũ trong CSV")
        rows = [r for r in csv.DictReader(open(csv_f))
                if (r["patient"], r["core"], r["stage"], r["trial"]) != t_key]
        with open(csv_f, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["patient", "core", "stage", "trial", "auc"])
            w.writeheader(); w.writerows(rows)
        done.discard(t_key)
    if not os.path.exists(ckpt):
        Xtr, ytr, Xte, yte = load(a.patient, "teacher")
        set_seed(0)
        teacher = make_model(a.core, Xtr.shape, a.arch)
        opt = torch.optim.SGD(teacher.parameters(), lr=5e-4, momentum=0.9)
        train(teacher, Xtr, ytr, 50, opt, patience=5, shuffle=a.shuffle)
        torch.save(teacher.state_dict(), ckpt)
        save("teacher", 0, test_auc(teacher, Xte, yte, " teacher"))
        del Xtr, ytr, Xte, yte
    elif (a.patient, a.core, "teacher", "0") not in done:  # checkpoint có sẵn (vd. chép từ lần chạy cũ)
        _, _, Xte, yte = load(a.patient, "teacher")
        teacher = make_model(a.core, Xte.shape, a.arch)
        teacher.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        save("teacher", 0, test_auc(teacher, Xte, yte, " teacher"))
        del Xte, yte

    # 2-3. Baseline và FGL, cùng seed cho từng trial
    if all((a.patient, a.core, s, str(t)) in done for t in range(a.trials) for s in ("baseline", "fgl")):
        print(f"[BN {a.patient} | {a.core} | {a.arch}] đã đủ {a.trials} trial, bỏ qua", flush=True)
        return
    Xtr, ytr, Xte, yte = load(a.patient, "student")
    teacher = make_model(a.core, Xtr.shape, a.arch)
    teacher.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    teacher.eval()
    for trial in range(a.trials):
        if (a.patient, a.core, "baseline", str(trial)) not in done:
            set_seed(trial)
            m = make_model(a.core, Xtr.shape, a.arch)
            train(m, Xtr, ytr, 25, torch.optim.Adam(m.parameters(), lr=5e-4), shuffle=a.shuffle)
            save("baseline", trial, test_auc(m, Xte, yte, f" baseline {trial}"))
        if (a.patient, a.core, "fgl", str(trial)) not in done:
            set_seed(trial)
            m = make_model(a.core, Xtr.shape, a.arch)
            train(m, Xtr, ytr, 30, torch.optim.Adam(m.parameters(), lr=5e-4), teacher=teacher, shuffle=a.shuffle)
            save("fgl", trial, test_auc(m, Xte, yte, f" fgl {trial}"))


if __name__ == "__main__":
    main()
