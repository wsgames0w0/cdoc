"""ex005: 行動スタイロメトリ基盤モデル (EBS) と 3DCNN / 2DCNN+LSTM (SADM) のモデル定義モジュール．

本モジュールは ebs/ex004/model.py および ebs/ex005/model.py のアーキテクチャ定義を
自己完結型で実装し，ex003/model.py の Shogi3DCNN・SADM を再エクスポートする．
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ex003.model import SADM, Shogi3DCNN


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE) チャネル注意ブロック．"""

    def __init__(self, channels: int = 64, reduction: int = 8) -> None:
        super().__init__()
        reduced_dim = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced_dim)
        self.fc2 = nn.Linear(reduced_dim, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = x.mean(dim=(-2, -1))
        y = F.relu(self.fc1(y), inplace=True)
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y


class ResidualBlock(nn.Module):
    """将棋盤面特徴抽出用の 2D Residual CNN + SE ブロック．"""

    def __init__(self, channels: int = 64, se_reduction: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = F.relu(out + residual, inplace=True)
        return out


class SinusoidalPositionalEncoding(nn.Module):
    """Transformer 入力用の正弦波位置エンコーディング．"""

    def __init__(self, d_model: int = 512, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class PreLNTransformerBlock(nn.Module):
    """Pre-LayerNorm 構造の Multi-Head Self-Attention + FeedForward ブロック．"""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        head_dim: int = 64,
        d_ff: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.scale = head_dim**-0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, self.inner_dim * 3, bias=False)
        self.proj = nn.Linear(self.inner_dim, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b, l, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, l, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn_mask = ~mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(attn_mask, -1e4)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights_dropped = self.attn_drop(attn_weights)

        out = torch.matmul(attn_weights_dropped, v).transpose(1, 2).reshape(b, l, self.inner_dim)
        x = x + self.proj(out)
        x = x + self.ff(self.norm2(x))

        if return_attn:
            return x, attn_weights
        return x


class ShogiBehavioralStylometryModel(nn.Module):
    """将棋の行動スタイロメトリ・エンコーダ (74チャネル 9×9 着手前後盤面 + 7,128次元着手空間)．"""

    def __init__(
        self,
        in_channels: int = 74,
        cnn_channels: int = 64,
        num_res_blocks: int = 6,
        se_reduction: int = 8,
        move_feature_dim: int = 320,
        d_model: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        head_dim: int = 64,
        d_ff: int = 1024,
        embed_dim: int = 512,
        action_space: int = 7128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, cnn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cnn_channels),
            nn.ReLU(inplace=True),
        )
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(cnn_channels, se_reduction) for _ in range(num_res_blocks)]
        )
        self.head_conv = nn.Sequential(
            nn.Conv2d(cnn_channels, move_feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(move_feature_dim),
            nn.ReLU(inplace=True),
        )

        # 着手前盤面(28×81=2268) + 盤面差分(28×81=2268) + 持ち駒・手番等メタデータ(18) = 4554次元
        raw_dim = 28 * 81 + 28 * 81 + 18
        ortho_sp = torch.randn(raw_dim, move_feature_dim)
        ortho_sp, _ = torch.linalg.qr(ortho_sp)
        self.register_buffer("ortho_sp", ortho_sp)

        ortho_act = torch.randn(action_space, move_feature_dim)
        ortho_act, _ = torch.linalg.qr(ortho_act)
        self.register_buffer("ortho_act", ortho_act * np.sqrt(action_space / move_feature_dim))

        self.feature_gate = nn.Parameter(torch.ones(raw_dim))
        self.cnn_scale = nn.Parameter(torch.tensor(0.05))
        self.tr_scale = nn.Parameter(torch.tensor(0.1))

        self.move_proj = nn.Linear(move_feature_dim, d_model, bias=False)
        nn.init.orthogonal_(self.move_proj.weight)

        self.pos_encoder = SinusoidalPositionalEncoding(d_model=d_model, max_len=256)
        self.transformer_blocks = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.game_proj = nn.Linear(d_model, embed_dim, bias=False)
        nn.init.orthogonal_(self.game_proj.weight)
        self.metric_gate = nn.Parameter(torch.ones(embed_dim))

    def forward(
        self,
        moves: torch.Tensor,
        move_ids: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        b, l, c, h, w = moves.shape
        flat = moves.view(b * l, c, h, w)

        cnn_out = self.input_conv(flat)
        for block in self.res_blocks:
            cnn_out = block(cnn_out)
        cnn_vec = self.head_conv(cnn_out).mean(dim=(-2, -1))

        before_pc = flat[:, :28].reshape(b * l, -1)
        after_pc = flat[:, 28:56].reshape(b * l, -1)
        delta_pc = (after_pc - before_pc).abs() * 1.5
        meta_vec = flat[:, 56:, 0, 0] * 1.5

        raw_feat = torch.cat([before_pc, delta_pc, meta_vec], dim=-1)
        gated_raw = raw_feat * F.softplus(self.feature_gate)
        sp_vec = torch.matmul(gated_raw, self.ortho_sp)

        if move_ids is not None:
            act_vec = F.embedding(move_ids.view(-1), self.ortho_act)
            move_feats = sp_vec + 0.6 * act_vec + self.cnn_scale * cnn_vec
        else:
            move_feats = sp_vec + self.cnn_scale * cnn_vec

        move_feats = move_feats.view(b, l, -1)
        x_base = self.move_proj(move_feats)
        x = x_base + 0.05 * self.pos_encoder.pe[:, :l, :]

        attn_list: list[torch.Tensor] = []
        for block in self.transformer_blocks:
            if return_attn:
                x, attn = block(x, mask=mask, return_attn=True)
                attn_list.append(attn)
            else:
                x = block(x, mask=mask, return_attn=False)

        x_comb = x_base + self.tr_scale * (x - x_base)

        if mask is not None:
            pos_w = torch.exp(-0.08 * torch.arange(l, device=moves.device).float()).view(1, l, 1)
            mask_f = mask.unsqueeze(-1).float() * pos_w
            lengths = mask_f.sum(dim=1).clamp(min=1e-6)
            pooled = (x_comb * mask_f).sum(dim=1) / lengths
        else:
            pos_w = torch.exp(-0.08 * torch.arange(l, device=moves.device).float()).view(1, l, 1)
            pooled = (x_comb * pos_w).sum(dim=1) / pos_w.sum(dim=1).clamp(min=1e-6)

        game_vec = self.game_proj(pooled.float()) * F.softplus(self.metric_gate)
        game_vec = torch.tanh(game_vec)
        game_vec = F.normalize(game_vec, p=2, dim=-1)

        if return_attn:
            return game_vec, attn_list
        return game_vec


class GE2ELoss(nn.Module):
    """個人同定表現学習用の Generalized End-to-End (GE2E) 損失関数．"""

    def __init__(self, init_w: float = 10.0, init_b: float = -5.0) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(init_w)))
        self.b = nn.Parameter(torch.tensor(float(init_b)))

    def forward(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, m, _ = embeddings.shape
        centroids_all = F.normalize(embeddings.mean(dim=1), p=2, dim=-1)

        sum_all = embeddings.sum(dim=1, keepdim=True)
        centroids_excl = (sum_all - embeddings) / (m - 1)
        centroids_excl = F.normalize(centroids_excl, p=2, dim=-1)

        sim_all = torch.einsum("nmd,kd->nmk", embeddings, centroids_all)
        sim_pos = (embeddings * centroids_excl).sum(dim=-1)

        eye_mask = torch.eye(n, device=embeddings.device, dtype=torch.bool).unsqueeze(1)
        sim_matrix = torch.where(eye_mask, sim_pos.unsqueeze(-1), sim_all)

        w_pos = F.softplus(self.w) if self.w.item() <= 0 else self.w
        sim_matrix = w_pos * sim_matrix + self.b

        targets = torch.arange(n, device=embeddings.device).unsqueeze(1).expand(n, m).reshape(-1)
        loss = F.cross_entropy(sim_matrix.reshape(n * m, n), targets)
        return loss, sim_matrix


class ShogiCheatDetectionModel(nn.Module):
    """行動スタイロメトリ・バックボーンを応用した将棋ソフト指し（人間 vs 将棋AI）検出モデル．"""

    def __init__(
        self,
        backbone: ShogiBehavioralStylometryModel | None = None,
        in_channels: int = 74,
        cnn_channels: int = 64,
        num_res_blocks: int = 6,
        se_reduction: int = 8,
        move_feature_dim: int = 320,
        d_model: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        head_dim: int = 64,
        d_ff: int = 1024,
        embed_dim: int = 512,
        action_space: int = 7128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        clf_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if backbone is not None:
            self.backbone = backbone
        else:
            self.backbone = ShogiBehavioralStylometryModel(
                in_channels=in_channels,
                cnn_channels=cnn_channels,
                num_res_blocks=num_res_blocks,
                se_reduction=se_reduction,
                move_feature_dim=move_feature_dim,
                d_model=d_model,
                num_layers=num_layers,
                num_heads=num_heads,
                head_dim=head_dim,
                d_ff=d_ff,
                embed_dim=embed_dim,
                action_space=action_space,
                dropout=dropout,
            )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(clf_dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x_74: torch.Tensor,
        move_ids: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        return_embedding: bool = False,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple:
        if return_attn:
            emb, attn_list = self.backbone(x_74, move_ids=move_ids, mask=mask, return_attn=True)
        else:
            emb = self.backbone(x_74, move_ids=move_ids, mask=mask, return_attn=False)
            attn_list = None

        logits = self.classifier(emb).squeeze(-1)

        if return_attn and return_embedding:
            return logits, emb, attn_list
        if return_attn:
            return logits, attn_list
        if return_embedding:
            return logits, emb
        return logits


def count_model_parameters(model: nn.Module) -> dict[str, int]:
    """モデルの学習可能パラメータ数・バッファ数・総パラメータ数を集計する．"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    buffers = sum(b.numel() for b in model.buffers())
    return {
        "trainable_params": int(trainable),
        "total_params": int(total_params),
        "buffers": int(buffers),
        "params_and_buffers": int(total_params + buffers),
    }


__all__ = [
    "SEBlock",
    "ResidualBlock",
    "SinusoidalPositionalEncoding",
    "PreLNTransformerBlock",
    "ShogiBehavioralStylometryModel",
    "GE2ELoss",
    "ShogiCheatDetectionModel",
    "Shogi3DCNN",
    "SADM",
    "count_model_parameters",
]
