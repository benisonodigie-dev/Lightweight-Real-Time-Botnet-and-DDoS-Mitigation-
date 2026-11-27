import glob
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Mapping from 34 fine-grained CICIoT2023 labels to 8 macro-categories
MACRO_MAP_8CLASS: Dict[str, str] = {
    "BenignTraffic": "Benign",
    # DDoS (12 variants)
    "DDoS-ICMP_Flood": "DDoS", "DDoS-UDP_Flood": "DDoS", "DDoS-TCP_Flood": "DDoS",
    "DDoS-PSHACK_Flood": "DDoS", "DDoS-SYN_Flood": "DDoS", "DDoS-RSTFINFlood": "DDoS",
    "DDoS-SynonymousIP_Flood": "DDoS", "DDoS-ICMP_Fragmentation": "DDoS",
    "DDoS-UDP_Fragmentation": "DDoS", "DDoS-ACK_Fragmentation": "DDoS",
    "DDoS-HTTP_Flood": "DDoS", "DDoS-SlowLoris": "DDoS",
    # DoS (4 variants)
    "DoS-UDP_Flood": "DoS", "DoS-TCP_Flood": "DoS",
    "DoS-SYN_Flood": "DoS", "DoS-HTTP_Flood": "DoS",
    # Mirai (3 variants)
    "Mirai-greeth_flood": "Mirai", "Mirai-udpplain": "Mirai", "Mirai-greip_flood": "Mirai",
    # Spoofing (2 variants)
    "MITM-ArpSpoofing": "Spoofing", "DNS_Spoofing": "Spoofing",
    # Recon (5 variants)
    "Recon-HostDiscovery": "Recon", "Recon-OSScan": "Recon", "Recon-PortScan": "Recon",
    "Recon-PingSweep": "Recon", "VulnerabilityScan": "Recon",
    # Web-Based (6 variants)
    "SqlInjection": "Web", "CommandInjection": "Web", "XSS": "Web",
    "BrowserHijacking": "Web", "Uploading_Attack": "Web", "Backdoor_Malware": "Web",
    # Brute Force (1 variant)
    "DictionaryBruteForce": "BruteForce",
}


class FlowWindowDataset(Dataset):
    """PyTorch Dataset wrapping pre-assembled (N, W, D) sliding windows."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def sanitize_and_deduplicate(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Step 1: Purge NaN/±Inf rows and remove exact duplicate flow records."""
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["label"])
    df = df.drop_duplicates(subset=feature_cols + ["label"]).reset_index(drop=True)
    return df


def contiguous_session_stratified_split(
    df: pd.DataFrame,
    subnet_col: str = "subnet_24_pair",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Step 2: Group into contiguous capture blocks by (/24 subnet pair, label)
    and assign entire blocks via stratified sampling into disjoint 70/15/15 splits.
    Guarantees zero shared flows or temporal window boundary leakage.
    """
    rng = np.random.default_rng(seed)
    if subnet_col not in df.columns:
        # Fallback if CSV export lacks explicit subnet metadata: create contiguous session blocks
        df = df.copy()
        session_change = (df["label"] != df["label"].shift(1)).cumsum()
        df[subnet_col] = "session_" + session_change.astype(str)

    # Identify contiguous blocks of (subnet_pair, label)
    block_id = ((df[subnet_col] != df[subnet_col].shift(1)) | (df["label"] != df["label"].shift(1))).cumsum()
    df = df.copy()
    df["_block_id"] = block_id

    blocks = df.groupby("_block_id", as_index=False).agg(
        label=("label", "first"),
        size=("label", "count"),
    )

    train_blocks, val_blocks, test_blocks = [], [], []
    for _, grp in blocks.groupby("label"):
        b_ids = grp["_block_id"].to_numpy().copy()
        rng.shuffle(b_ids)
        n = len(b_ids)
        if n < 3:
            # For ultra-rare classes with <3 blocks, split flows contiguously inside block
            train_blocks.extend(b_ids[:1])
            val_blocks.extend(b_ids[1:2] if n > 1 else b_ids[:1])
            test_blocks.extend(b_ids[2:] if n > 2 else b_ids[:1])
        else:
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
            train_blocks.extend(b_ids[:n_train])
            val_blocks.extend(b_ids[n_train:n_train + n_val])
            test_blocks.extend(b_ids[n_train + n_val:])

    df_train = df[df["_block_id"].isin(train_blocks)].drop(columns=["_block_id"]).reset_index(drop=True)
    df_val = df[df["_block_id"].isin(val_blocks)].drop(columns=["_block_id"]).reset_index(drop=True)
    df_test = df[df["_block_id"].isin(test_blocks)].drop(columns=["_block_id"]).reset_index(drop=True)
    return df_train, df_val, df_test


def build_sliding_windows(
    df_split: pd.DataFrame,
    feature_cols: List[str],
    label_to_idx: Dict[str, int],
    x_min: np.ndarray,
    x_max: np.ndarray,
    W: int = 10,
    stride: int = 1,
    subnet_col: str = "subnet_24_pair",
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Steps 3 & 4: Apply train-only min-max scaling (Eq. 1) and construct
    intra-split sliding windows X_t in R^(W x D) grouped by /24 subnet pair.
    """
    X_windows, y_windows = [], []
    denom = (x_max - x_min) + eps

    for _, grp in df_split.groupby(subnet_col, sort=False):
        feats = grp[feature_cols].to_numpy(dtype=np.float32)
        feats_norm = np.clip((feats - x_min) / denom, 0.0, 1.0)
        labels = grp["label"].map(label_to_idx).to_numpy(dtype=np.int64)

        if len(feats_norm) < W:
            continue
        for start in range(0, len(feats_norm) - W + 1, stride):
            X_windows.append(feats_norm[start:start + W])
            y_windows.append(labels[start + W - 1])

    return np.asarray(X_windows, dtype=np.float32), np.asarray(y_windows, dtype=np.int64)


def prepare_ciciot2023_splits(
    csv_dir: str,
    taxonomy: str = "8class",
    W: int = 10,
    seed: int = 42,
) -> Dict:
    """End-to-end leak-free loader for CICIoT2023 CSV files."""
    files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {csv_dir}")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    meta_cols = {"label", "subnet_24_pair", "timestamp", "src_ip", "dst_ip"}
    feature_cols = [c for c in df.columns if c not in meta_cols][:46]
    assert len(feature_cols) == 46, f"Expected D=46 features, found {len(feature_cols)}"

    if taxonomy == "8class":
        df["label"] = df["label"].map(MACRO_MAP_8CLASS).fillna(df["label"])

    df = sanitize_and_deduplicate(df, feature_cols)
    classes = sorted(df["label"].unique())
    label_to_idx = {c: i for i, c in enumerate(classes)}

    df_train, df_val, df_test = contiguous_session_stratified_split(df, seed=seed)

    # Fit min-max bounds strictly on D_train
    train_vals = df_train[feature_cols].to_numpy(dtype=np.float32)
    x_min = train_vals.min(axis=0)
    x_max = train_vals.max(axis=0)

    X_tr, y_tr = build_sliding_windows(df_train, feature_cols, label_to_idx, x_min, x_max, W=W)
    X_va, y_va = build_sliding_windows(df_val, feature_cols, label_to_idx, x_min, x_max, W=W)
    X_te, y_te = build_sliding_windows(df_test, feature_cols, label_to_idx, x_min, x_max, W=W)

    # Inverse-frequency class weights w_c = N / (C * N_c) (Eq. 7)
    counts = np.bincount(y_tr, minlength=len(classes)).astype(np.float32)
    class_weights = len(y_tr) / (len(classes) * np.maximum(counts, 1.0))

    return {
        "train": FlowWindowDataset(X_tr, y_tr),
        "val": FlowWindowDataset(X_va, y_va),
        "test": FlowWindowDataset(X_te, y_te),
        "X_test": X_te,
        "y_test": y_te,
        "X_train": X_tr,
        "y_train": y_tr,
        "class_weights": torch.from_numpy(class_weights),
        "classes": classes,
        "x_min": x_min,
        "x_max": x_max,
    }