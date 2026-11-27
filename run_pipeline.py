import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline import prepare_ciciot2023_splits
from evaluate_and_mitigate import (
    EdgeGatewayMitigator,
    benchmark_single_thread_latency,
    evaluate_onnx_multiclass,
)
from models import Student1DCNNLSTM, Teacher1DCNNLSTM
from train_distill_quantize import (
    distill_student,
    export_hybrid_int8_onnx,
    sample_stratified_calibration,
    set_seed,
    train_teacher,
)


def main():
    parser = argparse.ArgumentParser(description="Two-Stage Class-Weighted KD + INT8 Edge IDS Pipeline")
    parser.add_argument("--csv_dir", type=str, required=True, help="Directory containing CICIoT2023 CSV files")
    parser.add_argument("--taxonomy", type=str, default="8class", choices=["8class", "34class"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 8 if args.taxonomy == "8class" else 34

    # 1. Leak-Free Data Preparation
    data = prepare_ciciot2023_splits(args.csv_dir, taxonomy=args.taxonomy, W=10, seed=args.seed)
    train_loader = DataLoader(data["train"], batch_size=256, shuffle=True)
    val_loader = DataLoader(data["val"], batch_size=256, shuffle=False)

    # 2. Stage I: Train FP32 Teacher & Distill Class-Weighted Student
    teacher = Teacher1DCNNLSTM(in_features=46, num_classes=num_classes)
    teacher = train_teacher(teacher, train_loader, val_loader, data["class_weights"], device, epochs=args.epochs)

    student = Student1DCNNLSTM(in_features=46, num_classes=num_classes)
    student = distill_student(
        teacher, student, train_loader, val_loader, data["class_weights"],
        device=device, tau=4.0, alpha=0.7, epochs=args.epochs,
    )

    # 3. Stage I: Stratified Calibration & Hybrid INT8 ONNX Export
    X_cal = sample_stratified_calibration(data["X_train"], data["y_train"], n_cal=1000, seed=args.seed)
    onnx_int8_path = export_hybrid_int8_onnx(
        student, X_cal,
        fp32_onnx_path=f"student_{args.taxonomy}_fp32.onnx",
        hybrid_int8_onnx_path=f"student_{args.taxonomy}_int8.onnx",
    )

    # 4. Stage II: Multiclass Gorodkin MCC & Balanced-Shift Evaluation
    metrics = evaluate_onnx_multiclass(onnx_int8_path, data["X_test"], data["y_test"], data["classes"], seed=args.seed)
    print("\n--- Multiclass Discrimination Metrics ---")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # 5. Stage II: Single-Thread Streaming Latency & 1.0 ms SLA Verification
    latency = benchmark_single_thread_latency(onnx_int8_path, W=10, D=46, n_warmup=1000, n_runs=10000)
    print("\n--- Single-Thread Latency & Throughput (N=10,000, batch_size=1) ---")
    for k, v in latency.items():
        print(f"  {k}: {v}")

    # 6. Stage II: Real-Time Gateway Mitigation Demonstration
    mitigator = EdgeGatewayMitigator(
        onnx_path=onnx_int8_path,
        x_min=data["x_min"],
        x_max=data["x_max"],
        class_names=data["classes"],
        W=10,
        tau_conf=0.85,
    )
    sample_raw = np.random.uniform(data["x_min"], data["x_max"], size=(12, 46)).astype(np.float32)
    for step in range(12):
        action, label, conf = mitigator.process_flow("192.168.10.45", "10.0.5.12", sample_raw[step])
        if step >= 9:
            print(f"  Flow {step + 1} -> Action: {action} | Class: {label} | Conf: {conf:.4f}")


if __name__ == "__main__":
    main()