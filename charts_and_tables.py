import os
from typing import Dict, List
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Global publication styling
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8


def export_table_formats(df: pd.DataFrame, base_name: str, output_dir: str = "outputs/tables") -> None:
    """Saves any benchmark DataFrame simultaneously to CSV, Markdown, and LaTeX."""
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, f"{base_name}.csv"), index=False)

    md_path = os.path.join(output_dir, f"{base_name}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False) + "\n")

    tex_path = os.path.join(output_dir, f"{base_name}.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, escape=False) + "\n")


def generate_all_tables(
    compression_rows: List[Dict],
    latency_rows: List[Dict],
    ablation_rows: List[Dict],
    output_dir: str = "outputs/tables",
) -> Dict[str, pd.DataFrame]:
    """
    Generates Tables III, IV, and V from empirical pipeline dictionaries.

    Expected keys per list:
      - compression_rows: variant, precision, params, macs, size_kb, act_ram_kb, reduction_summary
      - latency_rows: variant_runtime, p50_ms, p95_ms, p99_ms, mean_ms, std_ms, throughput
      - ablation_rows: variant, acc_mean, acc_std, wf1_mean, wf1_std, mf1_mean, mf1_std,
                       imb_mcc_mean, imb_mcc_std, bal_mcc_mean, bal_mcc_std, minority_f1_str
    """
    # --- TABLE III: Parameter Count, MAC Complexity & Memory Footprint ---
    t3_records = []
    for r in compression_rows:
        t3_records.append({
            "Model Variant (Taxonomy)": r["variant"],
            "Precision": r["precision"],
            "Parameters": f"{r['params']:,}",
            "Exact MACs / Win": f"{r['macs']:,}" + (" (INT8)" if r["precision"] == "INT8" else ""),
            "Serialised Size": f"{r['size_kb']:.1f} KB",
            "Peak Act. RAM": f"{r['act_ram_kb']:.1f} KB",
            "Size & MAC Reduction": r["reduction_summary"],
        })
    df_table3 = pd.DataFrame(t3_records)
    export_table_formats(df_table3, "table3_compression_footprint", output_dir)

    # --- TABLE IV: Single-Thread Streaming Latency & Throughput ---
    t4_records = []
    for r in latency_rows:
        sla_status = (
            f"Passes ({r['p99_ms']:.2f} ms p99)"
            if r["p99_ms"] < 1.0
            else f"Fails at p99 ({r['p99_ms']:.2f} ms > 1.0 ms)"
        )
        t4_records.append({
            "Model Variant & Runtime": r["variant_runtime"],
            "Median L_p50": f"{r['p50_ms']:.4f} ms",
            "95th Pct L_p95": f"{r['p95_ms']:.4f} ms",
            "99th Pct L_p99": f"{r['p99_ms']:.4f} ms",
            "Mean ± Std (ms)": f"{r['mean_ms']:.4f} ± {r['std_ms']:.3f}",
            "Throughput": f"{r['throughput']:,.1f} flows/s",
            "1.0 ms SLA Status": sla_status,
        })
    df_table4 = pd.DataFrame(t4_records)
    export_table_formats(df_table4, "table4_streaming_latency", output_dir)

    # --- TABLE V: Gorodkin Multiclass MCC & Ablations ---
    t5_records = []
    for r in ablation_rows:
        t5_records.append({
            "Model Variant & Ablation": r["variant"],
            "Accuracy": f"{r['acc_mean']:.2f} ± {r['acc_std']:.2f}%",
            "Weighted-F1": f"{r['wf1_mean']:.4f} ± {r['wf1_std']:.4f}",
            "Macro-F1": f"{r['mf1_mean']:.4f} ± {r['mf1_std']:.4f}",
            "Imbalanced MCC": f"{r['imb_mcc_mean']:.4f} ± {r['imb_mcc_std']:.4f}",
            "Balanced-Shift MCC": f"{r['bal_mcc_mean']:.4f} ± {r['bal_mcc_std']:.4f}",
            "Web / BruteForce F1": r["minority_f1_str"],
        })
    df_table5 = pd.DataFrame(t5_records)
    export_table_formats(df_table5, "table5_gorodkin_mcc_ablations", output_dir)

    print(f"Exported Tables III, IV, and V (CSV, MD, TEX) to -> {output_dir}/")
    return {"table3": df_table3, "table4": df_table4, "table5": df_table5}


def plot_figure2_latency_and_ablations(
    latency_8cls: List[Dict],
    ablation_8cls: List[Dict],
    save_path: str = "outputs/figures/fig2_benchmarks.png",
) -> str:
    """
    Generates Figure 2 (300 DPI):
      (a) Single-thread streaming latency percentiles (p50, p95, p99) vs. 1.0 ms SLA
      (b) Gorodkin multiclass MCC (Imbalanced & Balanced-Shift) and Macro-F1 across ablations
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=300)
    fig.suptitle(
        "Figure 2 — Edge Tail-Latency Compliance and Multiclass Discrimination Under Class-Weighted Compression",
        fontsize=11,
        fontweight="bold",
        color="#142D55",
        y=0.97,
    )

    # --- Panel (a): Latency Percentiles vs. 1.0 ms Edge SLA ---
    labels_a = [r["short_label"] for r in latency_8cls]
    p50 = [r["p50_ms"] for r in latency_8cls]
    p95 = [r["p95_ms"] for r in latency_8cls]
    p99 = [r["p99_ms"] for r in latency_8cls]

    x1 = np.arange(len(labels_a))
    w1 = 0.25
    ax1.bar(x1 - w1, p50, width=w1, label="Median (p50)", color="#3B6998")
    ax1.bar(x1, p95, width=w1, label="95th Pct (p95)", color="#2A7B76")
    ax1.bar(x1 + w1, p99, width=w1, label="Tail (p99)", color="#142D55")

    ax1.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.3, label="1.0 ms Edge SLA")
    for idx, val in enumerate(p99):
        col = "#DC2626" if val > 1.0 else "#142D55"
        ax1.text(x1[idx] + w1, val + 0.03, f"{val:.2f}", ha="center", va="bottom",
                 fontsize=8, fontweight="bold", color=col)

    ax1.set_title("(a) Single-Thread Latency vs. 1.0 ms SLA (8-Cls)", fontsize=9.5, fontweight="bold", color="#142D55", pad=8)
    ax1.set_ylabel("Inference Latency (ms / window)", fontsize=8.5, color="#1E293B")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_a, fontsize=8)
    ax1.set_ylim(0, max(max(p99) * 1.2, 1.35))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (b): Gorodkin Multiclass MCC & Macro-F1 Across Ablations ---
    labels_b = [r["short_label"] for r in ablation_8cls]
    imb_mcc = [r["imb_mcc_mean"] for r in ablation_8cls]
    bal_mcc = [r["bal_mcc_mean"] for r in ablation_8cls]
    macro_f1 = [r["mf1_mean"] for r in ablation_8cls]

    x2 = np.arange(len(labels_b))
    w2 = 0.25
    ax2.bar(x2 - w2, imb_mcc, width=w2, label="Imbalanced MCC", color="#64748B")
    ax2.bar(x2, bal_mcc, width=w2, label="Balanced-Shift MCC", color="#0F766E")
    ax2.bar(x2 + w2, macro_f1, width=w2, label="Macro-F1", color="#C26D1F")

    for idx, val in enumerate(bal_mcc):
        ax2.text(x2[idx], val + 0.015, f"{val:.2f}", ha="center", va="bottom",
                 fontsize=8, fontweight="bold", color="#0F766E")

    ax2.set_title("(b) Minority Discrimination & Ablations (8-Cls)", fontsize=9.5, fontweight="bold", color="#142D55", pad=8)
    ax2.set_ylabel("Score", fontsize=8.5, color="#1E293B")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b, fontsize=7.5)
    ax2.set_ylim(0.50, 1.05)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved Figure 2 -> {save_path}")
    return save_path


def plot_figure3_footprint_and_taxonomy_scaling(
    compression_rows: List[Dict],
    save_path: str = "outputs/figures/fig3_footprint_scaling.png",
) -> str:
    """
    Generates Figure 3 (300 DPI):
      Log-scale comparison of Serialised Storage (KB) vs. Peak Runtime Activation RAM (KB)
      across Teacher FP32, Student FP32, and Student INT8 for both 8-Class and 34-Class taxonomies.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)

    variants = [r["variant"] + f"\n({r['precision']})" for r in compression_rows]
    serialised = [r["size_kb"] for r in compression_rows]
    act_ram = [r["act_ram_kb"] for r in compression_rows]

    x = np.arange(len(variants))
    w = 0.34
    b1 = ax.bar(x - w / 2, serialised, width=w, label="Serialised ONNX Storage (KB)", color="#142D55")
    b2 = ax.bar(x + w / 2, act_ram, width=w, label="Peak Runtime Activation RAM (KB)", color="#0F766E")

    ax.set_yscale("log")
    ax.set_ylim(5, 6000)
    ax.axhline(256, color="#DC2626", linestyle=":", linewidth=1.2, label="256 KB MCU On-Chip SRAM Budget")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#142D55")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.5, color="#0F766E")

    ax.set_title("Figure 3 — Serialised Storage vs. Runtime Activation SRAM Across Taxonomies (Log Scale)",
                 fontsize=10, fontweight="bold", color="#142D55", pad=10)
    ax.set_ylabel("Memory Footprint (KB, log scale)", fontsize=8.5, color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=7.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved Figure 3 -> {save_path}")
    return save_path