from collections import deque
import time
from typing import Deque, Dict, List, Set, Tuple
import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_gorodkin_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes the Gorodkin multiclass Matthews correlation coefficient (Eq. 15):
      MCC = (c*s - sum_k p_k*t_k) / sqrt((s^2 - sum_k p_k^2)*(s^2 - sum_k t_k^2))
    """
    C_mat = confusion_matrix(y_true, y_pred).astype(np.float64)
    s = np.sum(C_mat)
    c = np.trace(C_mat)
    p_k = np.sum(C_mat, axis=0)
    t_k = np.sum(C_mat, axis=1)

    num = c * s - np.sum(p_k * t_k)
    den = np.sqrt((s ** 2 - np.sum(p_k ** 2)) * (s ** 2 - np.sum(t_k ** 2)))
    return float(num / den) if den > 0 else 0.0


def evaluate_onnx_multiclass(
    onnx_path: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    balanced_per_class: int = 2500,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluates the INT8 ONNX model across both natural holdout prevalence
    and the class-balanced distribution-shift regime (2,500 windows/class).
    """
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(onnx_path, sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    preds = np.empty(len(X_test), dtype=np.int64)
    for i in range(len(X_test)):
        logits = session.run(None, {input_name: X_test[i:i + 1].astype(np.float32)})[0]
        preds[i] = int(np.argmax(logits, axis=-1)[0])

    # 1. Natural Holdout Metrics
    acc = accuracy_score(y_test, preds) * 100.0
    w_f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
    m_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    imb_mcc = compute_gorodkin_mcc(y_test, preds)
    per_cls_f1 = f1_score(y_test, preds, average=None, zero_division=0)

    # 2. Balanced-Shift Evaluation (2,500 windows/class via stratified bootstrap from D_test)
    rng = np.random.default_rng(seed)
    bal_true, bal_pred = [], []
    for c_idx in range(len(class_names)):
        idx_c = np.where(y_test == c_idx)[0]
        if len(idx_c) == 0:
            continue
        sampled = rng.choice(idx_c, size=balanced_per_class, replace=True)
        bal_true.append(y_test[sampled])
        bal_pred.append(preds[sampled])
    bal_mcc = compute_gorodkin_mcc(np.concatenate(bal_true), np.concatenate(bal_pred))

    results = {
        "accuracy_pct": acc,
        "weighted_f1": w_f1,
        "macro_f1": m_f1,
        "imbalanced_mcc": imb_mcc,
        "balanced_shift_mcc": bal_mcc,
    }
    for name, val in zip(class_names, per_cls_f1):
        results[f"f1_{name}"] = float(val)
    return results


def benchmark_single_thread_latency(
    onnx_path: str,
    W: int = 10,
    D: int = 46,
    n_warmup: int = 1000,
    n_runs: int = 10000,
) -> Dict[str, float]:
    """
    Profiles single-thread single-batch (batch_size=1) streaming latency
    over N=10,000 windows against the 1.0 ms edge SLA.
    """
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(onnx_path, sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    rng = np.random.default_rng(42)
    samples = rng.random((n_runs, 1, W, D), dtype=np.float32)

    for i in range(n_warmup):
        session.run(None, {input_name: samples[i % n_runs]})

    latencies_ms = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: samples[i]})
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(np.mean(latencies_ms))
    return {
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "mean_ms": mean_ms,
        "std_ms": float(np.std(latencies_ms)),
        "throughput_flows_per_sec": 1000.0 / mean_ms,
        "sla_1ms_pass": float(np.percentile(latencies_ms, 99)) < 1.0,
    }


class EdgeGatewayMitigator:
    """
    Stage II — Real-Time Per-/24 Subnet Streaming Inference & Mitigation Engine (Algorithm 1).
    """
    def __init__(
        self,
        onnx_path: str,
        x_min: np.ndarray,
        x_max: np.ndarray,
        class_names: List[str],
        W: int = 10,
        tau_conf: float = 0.85,
        eps: float = 1e-8,
    ):
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, sess_opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        self.x_min = x_min.astype(np.float32)
        self.denom = (x_max - x_min).astype(np.float32) + eps
        self.class_names = class_names
        self.benign_idx = class_names.index("Benign")
        self.W = W
        self.tau_conf = tau_conf

        self.subnet_buffers: Dict[str, Deque[np.ndarray]] = {}
        self.blocklist: Set[str] = set()

    @staticmethod
    def _subnet_key(src_ip: str, dst_ip: str) -> str:
        src_24 = ".".join(src_ip.split(".")[:3]) + ".0/24"
        dst_24 = ".".join(dst_ip.split(".")[:3]) + ".0/24"
        return f"{src_24}->{dst_24}"

    def process_flow(self, src_ip: str, dst_ip: str, raw_features: np.ndarray) -> Tuple[str, str, float]:
        """
        Executes Lines 10-18 of Algorithm 1 for each completed ingress flow.
        Returns: (mitigation_action, predicted_class, confidence)
        """
        if src_ip in self.blocklist:
            return ("DROP_BLOCKLISTED", "Blocked", 1.0)

        x_norm = np.clip((raw_features.astype(np.float32) - self.x_min) / self.denom, 0.0, 1.0)
        key = self._subnet_key(src_ip, dst_ip)
        if key not in self.subnet_buffers:
            self.subnet_buffers[key] = deque(maxlen=self.W)
        self.subnet_buffers[key].append(x_norm)

        if len(self.subnet_buffers[key]) < self.W:
            return ("BUFFERING_FORWARD", "Pending", 0.0)

        window = np.expand_dims(np.stack(self.subnet_buffers[key], axis=0), axis=0)  # (1, W, D)
        logits = self.session.run(None, {self.input_name: window})[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)

        pred_idx = int(np.argmax(probs))
        p_max = float(probs[pred_idx])
        pred_label = self.class_names[pred_idx]

        if pred_idx != self.benign_idx and p_max >= self.tau_conf:
            self.blocklist.add(src_ip)
            return ("INLINE_DROP_AND_BLOCKLIST", pred_label, p_max)
        elif pred_idx != self.benign_idx and p_max < self.tau_conf:
            return ("RATE_LIMIT_AND_SOAR_ALERT", pred_label, p_max)
        return ("FORWARD_BENIGN", pred_label, p_max)