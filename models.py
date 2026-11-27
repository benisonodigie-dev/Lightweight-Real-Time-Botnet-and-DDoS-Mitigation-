import torch
import torch.nn as nn


class Teacher1DCNNLSTM(nn.Module):
    """
    High-capacity FP32 Teacher (M_T):
      Conv1D(46->128, K=3, pad=1) + BN + ReLU
      Conv1D(128->256, K=3, pad=1) + BN + ReLU
      MaxPool1D(2) -> W'=5
      BiLSTM(256 -> 128/dir = 256)
      Dense(256->128) + ReLU + Dropout(0.3) + Dense(128->C)
    Total parameters (C=8): 546,312 | Exact MACs: 3,159,552
    """
    def __init__(self, in_features: int = 46, num_classes: int = 8):
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, 128, kernel_size=3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(128, 256, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm1d(256)
        self.relu2 = nn.ReLU()

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fc1 = nn.Linear(256, 128)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, D) -> transpose to (B, D, W) for Conv1d
        x = x.transpose(1, 2)
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.pool(x)                    # (B, 256, W')
        x = x.transpose(1, 2)               # (B, W', 256)
        out, _ = self.lstm(x)               # (B, W', 256)
        last_step = out[:, -1, :]           # (B, 256)
        h = self.dropout(self.relu3(self.fc1(last_step)))
        return self.fc2(h)


class Student1DCNNLSTM(nn.Module):
    """
    Compact Student (M_S):
      Conv1D(46->32, K=3, pad=1) + BN + ReLU
      Conv1D(32->64, K=3, pad=1) + BN + ReLU
      MaxPool1D(2) -> W'=5
      Unidirectional LSTM(64 -> 32)
      Dense(32->32) + ReLU + Dense(32->C)
    Total parameters (C=8): 24,712 | Exact MACs: 168,320
    """
    def __init__(self, in_features: int = 46, num_classes: int = 8):
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, 32, kernel_size=3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU()

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=32,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.fc1 = nn.Linear(32, 32)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, D) -> (B, D, W)
        x = x.transpose(1, 2)
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.pool(x)                    # (B, 64, W')
        x = x.transpose(1, 2)               # (B, W', 64)
        out, _ = self.lstm(x)               # (B, W', 32)
        last_step = out[:, -1, :]           # (B, 32)
        h = self.relu3(self.fc1(last_step))
        return self.fc2(h)

    def fold_batchnorm(self) -> None:
        """Folds BatchNorm1d parameters into Conv1d weights/biases prior to INT8 PTQ."""
        self.eval()
        torch.ao.quantization.fuse_modules(
            self,
            [["conv1", "bn1", "relu1"], ["conv2", "bn2", "relu2"]],
            inplace=True,
        )


def compute_exact_macs(W: int = 10, D: int = 46, num_classes: int = 8, is_teacher: bool = False) -> int:
    """Computes exact MACs per sliding window using Eqs. (13) and (14)."""
    W_prime = W // 2
    if is_teacher:
        mac_c1 = W * 3 * D * 128
        mac_c2 = W * 3 * 128 * 256
        mac_lstm = 8 * W_prime * 128 * (256 + 128)
        mac_fc = (256 * 128) + (128 * num_classes)
    else:
        mac_c1 = W * 3 * D * 32
        mac_c2 = W * 3 * 32 * 64
        mac_lstm = 4 * W_prime * 32 * (64 + 32)
        mac_fc = (32 * 32) + (32 * num_classes)
    return mac_c1 + mac_c2 + mac_lstm + mac_fc


if __name__ == "__main__":
    t_8 = Teacher1DCNNLSTM(46, 8)
    s_8 = Student1DCNNLSTM(46, 8)
    print(f"Teacher (8-Cls) Params: {sum(p.numel() for p in t_8.parameters()):,} | MACs: {compute_exact_macs(10, 46, 8, True):,}")
    print(f"Student (8-Cls) Params: {sum(p.numel() for p in s_8.parameters()):,} | MACs: {compute_exact_macs(10, 46, 8, False):,}")