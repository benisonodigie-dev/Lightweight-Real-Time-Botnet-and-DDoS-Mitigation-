import copy
import os
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluate_and_mitigate import compute_gorodkin_mcc
from models import Student1DCNNLSTM, Teacher1DCNNLSTM


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weighted_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    tau: float = 4.0,
    alpha: float = 0.7,
) -> torch.Tensor:
    """
    Composite distillation objective (Eqs. 5-8):
      L_total = (1 - alpha) * L_WCE(y, p_S(1)) + alpha * tau^2 * D_KL(p_T(tau) || p_S(tau))
    """
    loss_wce = F.cross_entropy(student_logits, targets, weight=class_weights)
    if alpha <= 0.0:
        return loss_wce

    p_t = F.softmax(teacher_logits / tau, dim=-1)
    log_p_s = F.log_softmax(student_logits / tau, dim=-1)
    loss_kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (tau ** 2)
    return (1.0 - alpha) * loss_wce + alpha * loss_kl


def train_teacher(
    model: Teacher1DCNNLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Teacher1DCNNLSTM:
    """Trains the FP32 Teacher (M_T) with AdamW, cosine annealing, and MCC early stopping."""
    model.to(device)
    cw = class_weights.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_mcc = -1.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(X_b)
            loss = F.cross_entropy(logits, y_b, weight=cw)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validation MCC check
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                logits = model(X_b.to(device))
                preds.append(logits.argmax(dim=-1).cpu().numpy())
                trues.append(y_b.numpy())
        val_mcc = compute_gorodkin_mcc(np.concatenate(trues), np.concatenate(preds))
        if val_mcc > best_mcc:
            best_mcc = val_mcc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return model


def distill_student(
    teacher: Teacher1DCNNLSTM,
    student: Student1DCNNLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    tau: float = 4.0,
    alpha: float = 0.7,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Student1DCNNLSTM:
    """Trains Student (M_S) via temperature-scaled inverse-frequency weighted KD."""
    teacher.to(device).eval()
    student.to(device)
    cw = class_weights.to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_mcc = -1.0
    best_weights = copy.deepcopy(student.state_dict())

    for epoch in range(1, epochs + 1):
        student.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                t_logits = teacher(X_b)
            s_logits = student(X_b)
            loss = class_weighted_kd_loss(s_logits, t_logits, y_b, cw, tau=tau, alpha=alpha)
            loss.backward()
            optimizer.step()
        scheduler.step()

        student.eval()
        preds, trues = [], []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                logits = student(X_b.to(device))
                preds.append(logits.argmax(dim=-1).cpu().numpy())
                trues.append(y_b.numpy())
        val_mcc = compute_gorodkin_mcc(np.concatenate(trues), np.concatenate(preds))
        if val_mcc > best_mcc:
            best_mcc = val_mcc
            best_weights = copy.deepcopy(student.state_dict())

    student.load_state_dict(best_weights)
    return student


class StratifiedCalibrationReader(CalibrationDataReader):
    """Feeds stratified calibration windows (|D_cal| = 1,000) for static Conv1D/Dense PTQ."""
    def __init__(self, X_cal: np.ndarray, input_name: str = "flow_window"):
        self.data = [{input_name: X_cal[i:i + 1].astype(np.float32)} for i in range(len(X_cal))]
        self.iterator = iter(self.data)

    def get_next(self):
        return next(self.iterator, None)

    def rewind(self):
        self.iterator = iter(self.data)


def sample_stratified_calibration(X_train: np.ndarray, y_train: np.ndarray, n_cal: int = 1000, seed: int = 42) -> np.ndarray:
    """Selects |D_cal| = 1,000 stratified flow windows from D_train."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y_train)
    per_cls = max(1, n_cal // len(classes))
    indices = []
    for c in classes:
        c_idx = np.where(y_train == c)[0]
        take = min(len(c_idx), per_cls)
        indices.extend(rng.choice(c_idx, size=take, replace=False))
    return X_train[indices[:n_cal]]


def export_hybrid_int8_onnx(
    student: Student1DCNNLSTM,
    X_cal: np.ndarray,
    fp32_onnx_path: str = "student_fp32.onnx",
    hybrid_int8_onnx_path: str = "student_hybrid_int8.onnx",
    W: int = 10,
    D: int = 46,
) -> str:
    """
    Stage I Step 6-7:
      1. Fold BatchNorm into Conv1D weights.
      2. Export clean FP32 ONNX graph.
      3. Apply static per-channel INT8 PTQ to Conv1D & Gemm/MatMul (Dense) via QLinear operators.
      4. Apply per-channel INT8 weight quantisation + runtime dynamic activations to LSTM (DynamicQuantizeLSTM).
    """
    student_folded = copy.deepcopy(student).cpu().eval()
    student_folded.fold_batchnorm()

    dummy_input = torch.randn(1, W, D, dtype=torch.float32)
    torch.onnx.export(
        student_folded,
        dummy_input,
        fp32_onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["flow_window"],
        output_names=["logits"],
    )

    tmp_static_path = fp32_onnx_path.replace(".onnx", "_conv_static.onnx")
    reader = StratifiedCalibrationReader(X_cal, input_name="flow_window")

    # Static INT8 quantisation for Conv1D and Dense (Gemm/MatMul) layers
    quantize_static(
        model_input=fp32_onnx_path,
        model_output=tmp_static_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QOperator,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
    )

    # Dynamic activation + static per-channel INT8 weights for the recurrent LSTM cell
    quantize_dynamic(
        model_input=tmp_static_path,
        model_output=hybrid_int8_onnx_path,
        op_types_to_quantize=["LSTM"],
        per_channel=True,
        weight_type=QuantType.QInt8,
    )

    if os.path.exists(tmp_static_path):
        os.remove(tmp_static_path)

    onnx.checker.check_model(onnx.load(hybrid_int8_onnx_path))
    size_kb = os.path.getsize(hybrid_int8_onnx_path) / 1024.0
    print(f"Exported Hybrid INT8 ONNX model -> {hybrid_int8_onnx_path} ({size_kb:.2f} KB)")
    return hybrid_int8_onnx_path