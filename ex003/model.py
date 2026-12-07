"""論文再現実験（ex003）およびフェーズ別実験（ex004）用の将棋対局者分類モデル定義モジュール．

参考文献:
  渡部 朔冶, 安藤 慎吾, "2DCNNとLSTMを用いた将棋対局者の人間とAIの分類手法",
  2026年 電子情報通信学会ソサイエティ大会, N-1-35, p. 262, 2026.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ResNetBlock(nn.Module):
    """structure.md に基づく 2D ResNet 残差ブロック．"""

    def __init__(self, filters: int = 128) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + residual
        return F.relu(x)


class SADMEncoder(nn.Module):
    """各局面 (105, 9, 9) から 81 次元空間特徴マップ (1, 9, 9) を抽出する 2DCNN エンコーダ．"""

    def __init__(
        self,
        filters: int = 128,
        blocks: int = 10,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.input_conv = nn.Conv2d(105, filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.input_bn = nn.BatchNorm2d(filters)
        self.blocks = nn.ModuleList([ResNetBlock(filters) for _ in range(blocks)])
        self.output_conv = nn.Conv2d(filters, 1, kernel_size=1, stride=1, bias=False)
        self.output_bn = nn.BatchNorm2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = F.relu(self.input_bn(self.input_conv(x)))
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                output = checkpoint(block, output, use_reentrant=False)
            else:
                output = block(output)
        output = F.relu(self.output_bn(self.output_conv(output)))
        return output


class SADM(nn.Module):
    """提案手法：2DCNN (ResNet) + LSTM + MLP による将棋対局者分類モデル（structure.md 準拠）．"""

    def __init__(
        self,
        feature_dim: int = 128,
        hidden_dim: int = 128,
        seq_len: int = 128,
        blocks: int = 10,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.encoder = SADMEncoder(
            filters=feature_dim,
            blocks=blocks,
            use_checkpoint=use_checkpoint,
        ).to(memory_format=torch.channels_last)
        # output_conv が (B*T, 1, 9, 9) を出力するため平坦化後の入力次元は 1 * 9 * 9 = 81
        self.lstm = nn.LSTM(input_size=81, hidden_size=hidden_dim, batch_first=True)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(hidden_dim * seq_len, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w).to(memory_format=torch.channels_last)
        x = self.encoder(x).contiguous()
        x = x.view(b, t, -1)
        x, _ = self.lstm(x)
        x = F.relu(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.dropout(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        y = self.fc3(x)
        return y


class Shogi3DCNN(nn.Module):
    """従来手法 [1]（Patria et al. 2021）の 3DCNN を将棋入力 (T, 105, 9, 9) に適応したモデル．"""

    def __init__(
        self,
        seq_len: int = 128,
        in_channels: int = 105,
        dropout_p: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=3, padding=0),
            nn.ReLU(),
        )
        # (T, 9, 9) に 3x3x3 Conv3d を 3 回適用すると (T-6, 3, 3) になる
        flat_dim = (seq_len - 6) * 3 * 3 * 128
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 32),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, C, H, W) -> (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = self.conv(x)
        # (B, C, T', H', W') -> (B, T', H', W', C) で平坦化
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        x = x.flatten(start_dim=1)
        return self.fc(x)


def build_shogi_model(
    model_name: str,
    seq_len: int = 128,
    use_checkpoint: bool = False,
) -> nn.Module:
    """モデル名から実験3/4の将棋対局者分類モデルを生成する．"""
    if model_name == "従来手法 (3DCNN)":
        return Shogi3DCNN(seq_len=seq_len)
    if model_name == "提案手法 (2DCNN+LSTM)":
        return SADM(feature_dim=128, hidden_dim=128, seq_len=seq_len, blocks=10, use_checkpoint=use_checkpoint)
    raise ValueError(f"未知のモデル名です: {model_name}")
