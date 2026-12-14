"""ex005: ebs/ex005 と cdoc/ex003-004 のクロスプロジェクト横断比較用ユーティリティ．"""

from __future__ import annotations

import os
import random
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from tqdm.auto import tqdm

from ex001.utils import configure_japanese_font, set_seed
from ex003.utils import (
    UNPROMOTE_TO_HAND,
    build_initial_tensor_and_board,
    create_shogi_dataloaders,
    load_shogi_splits,
    train_and_evaluate_shogi,
)
from ex004.utils import compute_dynamic_phase_ranges, fit_progress_estimator
from ex005.model import GE2ELoss, ShogiBehavioralStylometryModel, ShogiCheatDetectionModel

# ebs 準拠定数 (HAND_TYPES = ["FU", "KY", "KE", "GI", "KI", "KA", "HI"])
HAND_MAX_NORM = np.array([18.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.0], dtype=np.float32)

# 平手初期盤面の ebs 形式 (0=空, 1..14=先手駒, 15..28=後手駒; col=0 が 1筋, col=8 が 9筋)
_CDOC_INIT_STATE, _CDOC_INIT_BOARD = build_initial_tensor_and_board()


def _init_ebs_board() -> tuple[np.ndarray, np.ndarray]:
    """平手初期盤面 (owner: int8 9x9, ptype: uint8 9x9) を生成する．
    col=0 が 1筋，col=8 が 9筋（ebs/ex004/utils.py 準拠）．
    """
    owner = np.zeros((9, 9), dtype=np.int8)
    ptype = np.zeros((9, 9), dtype=np.uint8)
    back_rank = [2, 3, 4, 5, 8, 5, 4, 3, 2]
    for f in range(9):
        owner[0, f] = -1
        ptype[0, f] = back_rank[f]
        owner[2, f] = -1
        ptype[2, f] = 1
        owner[8, f] = 1
        ptype[8, f] = back_rank[f]
        owner[6, f] = 1
        ptype[6, f] = 1

    # 後手: 2二角(col=1), 8二飛(col=7), 先手: 8八角(col=7), 2八飛(col=1)
    owner[1, 1] = -1
    ptype[1, 1] = 6
    owner[1, 7] = -1
    ptype[1, 7] = 7
    owner[7, 7] = 1
    ptype[7, 7] = 6
    owner[7, 1] = 1
    ptype[7, 1] = 7
    return owner, ptype


_BASE_EBS_OWNER, _BASE_EBS_PTYPE = _init_ebs_board()


def _encode_ebs_compact(owner: np.ndarray, ptype: np.ndarray, persp: int) -> np.ndarray:
    """手番視点 (persp=1: 先手, -1: 後手) に正規化した 9x9 uint8 コンパクト盤面を生成する．"""
    arr = np.zeros((9, 9), dtype=np.uint8)
    own_mask = owner == persp
    opp_mask = owner == -persp
    arr[own_mask] = ptype[own_mask]
    arr[opp_mask] = ptype[opp_mask] + 14
    if persp == -1:
        arr = arr[::-1, ::-1].copy()
    return arr


def convert_single_game_to_ebs(moves: np.ndarray, num_moves: int) -> dict[str, Any]:
    """cdoc 形式の 1 局配列 (320, 4) を ebs 形式の視点正規化先後手データへ厳密変換する．

    座標仕様:
      - cdoc: sq = row * 9 + cdoc_col (cdoc_col: 0=9筋 .. 8=1筋), pid: 0..13, turn: 0=先手, 1=後手
      - ebs : ebs_col = 8 - cdoc_col (ebs_col: 0=1筋 .. 8=9筋), ebs_pid = pid + 1 (1..14)
    """
    n_plies = min(int(num_moves), len(moves))
    owner = _BASE_EBS_OWNER.copy()
    ptype = _BASE_EBS_PTYPE.copy()
    hands = {1: np.zeros(7, dtype=np.float32), -1: np.zeros(7, dtype=np.float32)}

    rec = {
        1: {"bef": [], "aft": [], "meta": [], "mids": [], "plies": [], "rook_files": []},
        -1: {"bef": [], "aft": [], "meta": [], "mids": [], "plies": [], "rook_files": []},
    }

    for ply_idx in range(n_plies):
        f_sq = int(moves[ply_idx, 0])
        t_sq = int(moves[ply_idx, 1])
        cdoc_pid = int(moves[ply_idx, 2])
        cdoc_turn = int(moves[ply_idx, 3])
        persp = 1 if cdoc_turn == 0 else -1
        new_ebs_pid = cdoc_pid + 1

        to_r = t_sq // 9
        to_cdoc_col = t_sq % 9
        to_ebs_col = 8 - to_cdoc_col

        is_drop = f_sq == -1
        if not is_drop:
            from_r = f_sq // 9
            from_ebs_col = 8 - (f_sq % 9)
        else:
            from_r, from_ebs_col = -1, -1

        if persp == 1:
            norm_to = to_r * 9 + to_ebs_col
            norm_from = from_r * 9 + from_ebs_col if not is_drop else -1
        else:
            norm_to = (8 - to_r) * 9 + (8 - to_ebs_col)
            norm_from = (8 - from_r) * 9 + (8 - from_ebs_col) if not is_drop else -1

        if is_drop:
            move_id = 6561 + cdoc_pid * 81 + norm_to
        else:
            move_id = norm_from * 81 + norm_to

        b_before = _encode_ebs_compact(owner, ptype, persp)
        own_hand_norm = np.minimum(hands[persp] / HAND_MAX_NORM, 1.0)
        opp_hand_norm = np.minimum(hands[-persp] / HAND_MAX_NORM, 1.0)

        is_capture = 0.0
        is_promote_or_drop = 1.0 if is_drop else 0.0

        if is_drop:
            hands[persp][cdoc_pid] = max(0.0, hands[persp][cdoc_pid] - 1.0)
            owner[to_r, to_ebs_col] = persp
            ptype[to_r, to_ebs_col] = new_ebs_pid
        else:
            old_pid = int(ptype[from_r, from_ebs_col])
            if old_pid != new_ebs_pid:
                is_promote_or_drop = 1.0
            if owner[to_r, to_ebs_col] == -persp and ptype[to_r, to_ebs_col] > 0:
                is_capture = 1.0
                cap_cdoc_pid = int(ptype[to_r, to_ebs_col]) - 1
                if 0 <= cap_cdoc_pid < len(UNPROMOTE_TO_HAND):
                    hands[persp][UNPROMOTE_TO_HAND[cap_cdoc_pid]] += 1.0
            owner[from_r, from_ebs_col] = 0
            ptype[from_r, from_ebs_col] = 0
            owner[to_r, to_ebs_col] = persp
            ptype[to_r, to_ebs_col] = new_ebs_pid

        # 振り飛車判定 (各手番の最初の15手以内に飛・竜が5筋以降へ展開)
        if cdoc_pid in (6, 13) and len(rec[persp]["bef"]) < 15:
            tf_sente = to_ebs_col + 1  # 1..9 (1=1筋, 9=9筋)
            rel_file = tf_sente if persp == 1 else (10 - tf_sente)
            rec[persp]["rook_files"].append(rel_file)

        b_after = _encode_ebs_compact(owner, ptype, persp)
        side_flag = 1.0 if persp == 1 else 0.0
        meta_vec = np.concatenate(
            [
                own_hand_norm,
                opp_hand_norm,
                np.array([side_flag, is_capture, is_promote_or_drop], dtype=np.float32),
            ]
        ).astype(np.float16)

        rec[persp]["bef"].append(b_before)
        rec[persp]["aft"].append(b_after)
        rec[persp]["meta"].append(meta_vec)
        rec[persp]["mids"].append(move_id)
        rec[persp]["plies"].append(ply_idx + 1)

    out: dict[str, Any] = {}
    for side_key, persp in [("sente", 1), ("gote", -1)]:
        d = rec[persp]
        if len(d["bef"]) > 0:
            out[side_key] = {
                "boards_before": np.stack(d["bef"], axis=0).astype(np.uint8),
                "boards_after": np.stack(d["aft"], axis=0).astype(np.uint8),
                "meta": np.stack(d["meta"], axis=0).astype(np.float16),
                "move_ids": np.asarray(d["mids"], dtype=np.int16),
                "plies": np.asarray(d["plies"], dtype=np.int16),
                "is_furibisha": int(any(f >= 5 for f in d["rook_files"])),
            }
        else:
            out[side_key] = {
                "boards_before": np.zeros((0, 9, 9), dtype=np.uint8),
                "boards_after": np.zeros((0, 9, 9), dtype=np.uint8),
                "meta": np.zeros((0, 17), dtype=np.float16),
                "move_ids": np.zeros((0,), dtype=np.int16),
                "plies": np.zeros((0,), dtype=np.int16),
                "is_furibisha": 0,
            }
    out["is_furibisha_game"] = int(out["sente"]["is_furibisha"] or out["gote"]["is_furibisha"])
    return out


def assign_era_label(year: int) -> str:
    """対局年を年代区分へ変換する．"""
    if year <= 0:
        return "不明"
    if year <= 1999:
        return "~1999"
    if year <= 2009:
        return "2000-2009"
    if year <= 2016:
        return "2010-2016"
    if year <= 2020:
        return "2017-2020"
    return "2021-2024"


def load_enriched_metadata(
    meta_csv: str | Path = "datasets/shogi_metadata.csv",
    zip_path: str | Path = "datasets/shogidb2.zip",
) -> pd.DataFrame:
    """shogi_metadata.csv を読み込み，shogidb2.zip から Human 全対局の $OPENING と年代区分を結合する．"""
    meta = pd.read_csv(meta_csv)
    openings = [""] * len(meta)
    hum_indices = meta.index[meta["label"] == 0].tolist()

    with zipfile.ZipFile(zip_path) as zf:
        znames = set(zf.namelist())
        for idx in hum_indices:
            sf = str(meta.at[idx, "source_file"])
            if sf in znames:
                txt = zf.read(sf).decode("utf-8", errors="ignore")
                for line in txt.splitlines():
                    if line.startswith("$OPENING:"):
                        openings[idx] = line.split(":", 1)[1].strip()
                        break

    meta["opening"] = openings
    meta["era"] = meta["year"].astype(int).apply(assign_era_label)
    return meta


def load_or_build_ebs_dataset(
    npz_path: str | Path = "datasets/shogi_dataset.npz",
    meta_csv: str | Path = "datasets/shogi_metadata.csv",
    zip_path: str | Path = "datasets/shogidb2.zip",
    cache_path: str | Path = "datasets/shogi_ebs_cache.pt",
) -> dict[str, Any]:
    """shogi_dataset.npz から ebs 形式の訓練/テストレコード群を構築（またはキャッシュ読み込み）する．"""
    meta_df = load_enriched_metadata(meta_csv=meta_csv, zip_path=zip_path)
    npz_data = np.load(npz_path)
    moves_all = npz_data["moves"]
    num_moves_all = npz_data["num_moves"]
    y_all = npz_data["y"]
    is_test_all = npz_data["is_test"]

    cache_p = Path(cache_path)
    if cache_p.exists():
        cached = torch.load(cache_p, weights_only=False)
        if cached.get("n_games") == len(moves_all):
            train_games = cached["train_games"]
            test_games = cached["test_games"]
            return {
                "train_games": train_games,
                "test_games": test_games,
                "meta": meta_df,
                "train_meta": meta_df[~is_test_all].reset_index(drop=True),
                "test_meta": meta_df[is_test_all].reset_index(drop=True),
            }

    train_games: list[dict[str, Any]] = []
    test_games: list[dict[str, Any]] = []

    for idx in tqdm(range(len(moves_all)), desc="cdoc -> ebs 形式変換", unit="game"):
        conv = convert_single_game_to_ebs(moves_all[idx], int(num_moves_all[idx]))
        row_meta = meta_df.iloc[idx]
        rec = {
            "game_idx": int(row_meta["game_idx"]),
            "label": int(y_all[idx]),
            "p1": str(row_meta["p1"]),
            "p2": str(row_meta["p2"]),
            "year": int(row_meta["year"]),
            "era": str(row_meta["era"]),
            "opening": str(row_meta["opening"]),
            "num_moves": int(num_moves_all[idx]),
            "is_furibisha_game": conv["is_furibisha_game"],
            "sente": conv["sente"],
            "gote": conv["gote"],
        }
        if bool(is_test_all[idx]):
            test_games.append(rec)
        else:
            train_games.append(rec)

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"n_games": len(moves_all), "train_games": train_games, "test_games": test_games}, cache_p)
    return {
        "train_games": train_games,
        "test_games": test_games,
        "meta": meta_df,
        "train_meta": meta_df[~is_test_all].reset_index(drop=True),
        "test_meta": meta_df[is_test_all].reset_index(drop=True),
    }


def build_side_samples(
    games: list[dict[str, Any]],
    min_player_moves: int = 1,
) -> list[dict[str, Any]]:
    """対局レコード群から各手番視点（先手・後手）の個別サンプル一覧を生成する．"""
    samples: list[dict[str, Any]] = []
    for g_pos, rec in enumerate(games):
        for side_key, player_col in [("sente", "p1"), ("gote", "p2")]:
            seq = rec[side_key]
            if len(seq["boards_before"]) >= min_player_moves:
                samples.append(
                    {
                        "game": seq,
                        "label": rec["label"],
                        "player": rec[player_col],
                        "game_pos": g_pos,
                        "game_idx": rec["game_idx"],
                        "side": side_key,
                        "year": rec["year"],
                        "era": rec["era"],
                        "opening": rec["opening"],
                        "num_moves": rec["num_moves"],
                        "is_furibisha": seq["is_furibisha"],
                        "is_furibisha_game": rec["is_furibisha_game"],
                    }
                )
    return samples


def get_border_plane(device: torch.device, h: int = 9, w: int = 9) -> torch.Tensor:
    """盤端マスクチャネル (1, 1, 1, 9, 9) を生成する．"""
    border = torch.zeros((1, 1, 1, h, w), dtype=torch.float32, device=device)
    border[:, :, :, 0, :] = 1.0
    border[:, :, :, -1, :] = 1.0
    border[:, :, :, :, 0] = 1.0
    border[:, :, :, :, -1] = 1.0
    return border


def expand_shogi_batch_to_74ch(
    boards_before: torch.Tensor,
    boards_after: torch.Tensor,
    meta: torch.Tensor,
    border_plane: torch.Tensor,
) -> torch.Tensor:
    """コンパクト表現を GPU 上で 74チャネルテンソル (B, L, 74, 9, 9) へ一括展開する．"""
    b, l, h, w = boards_before.shape
    oh_before = F.one_hot(boards_before.long(), num_classes=29)[..., 1:].permute(0, 1, 4, 2, 3).float()
    oh_after = F.one_hot(boards_after.long(), num_classes=29)[..., 1:].permute(0, 1, 4, 2, 3).float()
    meta_planes = meta.float().unsqueeze(-1).unsqueeze(-1).expand(b, l, 17, h, w)
    border = border_plane.expand(b, l, 1, h, w)
    return torch.cat([oh_before, oh_after, meta_planes, border], dim=2)


def collate_ebs_batch(
    seq_list: list[dict[str, Any]],
    seq_len: int = 32,
    start_k: int | None = 0,
    is_training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ebs 形式系列群をバッチテンソルへまとめる．"""
    bsz = len(seq_list)
    b_bef = np.zeros((bsz, seq_len, 9, 9), dtype=np.uint8)
    b_aft = np.zeros((bsz, seq_len, 9, 9), dtype=np.uint8)
    meta = np.zeros((bsz, seq_len, 17), dtype=np.float32)
    mids = np.zeros((bsz, seq_len), dtype=np.int64)
    mask = np.zeros((bsz, seq_len), dtype=bool)

    for idx, seq in enumerate(seq_list):
        total_l = len(seq["boards_before"])
        if total_l <= 0:
            mask[idx, 0] = True
            continue

        if start_k is None and is_training:
            max_rand = max(0, min(15, total_l - 6))
            s = random.choice([0, min(15, max(0, total_l - 1)), random.randint(0, max_rand)])
            s = min(s, max(0, total_l - 1))
        else:
            s = 0 if start_k is None else int(start_k)

        if s >= total_l:
            mask[idx, 0] = True
            continue

        cur_l = min(seq_len, total_l - s)
        if cur_l > 0:
            b_bef[idx, :cur_l] = seq["boards_before"][s : s + cur_l]
            b_aft[idx, :cur_l] = seq["boards_after"][s : s + cur_l]
            meta[idx, :cur_l] = seq["meta"][s : s + cur_l]
            mids[idx, :cur_l] = np.clip(seq["move_ids"][s : s + cur_l], 0, 7127)
            mask[idx, :cur_l] = True
        else:
            mask[idx, 0] = True

    return (
        torch.from_numpy(b_bef),
        torch.from_numpy(b_aft),
        torch.from_numpy(meta),
        torch.from_numpy(mids),
        torch.from_numpy(mask),
    )


def compute_cross_project_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    elapsed_sec: float | None = None,
    num_params: int | None = None,
) -> dict[str, float]:
    """cdoc 指標と ebs 運用指標を統合して算出する．"""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_p >= 0.5).astype(np.int64)

    bce = float(log_loss(y_t, y_p, labels=[0, 1]))
    acc = float(accuracy_score(y_t, y_pred)) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(y_t, y_pred, average="binary", zero_division=0)
    roc_auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) == 2 else 0.5
    pr_auc = float(average_precision_score(y_t, y_p)) if len(np.unique(y_t)) == 2 else 0.5

    fpr, tpr, _ = roc_curve(y_t, y_p)
    idx_1pct = np.where(fpr <= 0.01)[0]
    tpr_at_1pct = float(tpr[idx_1pct[-1]]) * 100.0 if len(idx_1pct) > 0 else 0.0
    idx_90tpr = np.where(tpr >= 0.90)[0]
    fpr_at_90tpr = float(fpr[idx_90tpr[0]]) * 100.0 if len(idx_90tpr) > 0 else 100.0

    out = {
        "Test Loss": bce,
        "Test Acc (%)": acc,
        "Precision (%)": float(prec) * 100.0,
        "Recall (%)": float(rec) * 100.0,
        "F1 (%)": float(f1) * 100.0,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "TPR@FPR<=1% (%)": tpr_at_1pct,
        "FPR@TPR>=90% (%)": fpr_at_90tpr,
    }
    if num_params is not None:
        out["Params"] = int(num_params)
    if elapsed_sec is not None:
        out["Time (s)"] = float(elapsed_sec)
    return out


# ==============================================================================
# 1. GE2E スタイロメトリ事前学習と未見プレイヤー同定評価
# ==============================================================================

def _group_player_sequences(
    games: list[dict[str, Any]],
    min_games: int = 20,
    min_moves: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    """対局レコード群から手番単位系列をプレイヤー別に集約し，規定局数以上を抽出する．"""
    by_player: dict[str, list[dict[str, Any]]] = {}
    for rec in games:
        for side_key, pcol in [("sente", "p1"), ("gote", "p2")]:
            seq = rec[side_key]
            if len(seq["boards_before"]) >= min_moves:
                p = rec[pcol]
                by_player.setdefault(p, []).append(seq)
    return {p: seqs for p, seqs in by_player.items() if len(seqs) >= min_games}


@torch.no_grad()
def extract_ebs_embeddings(
    model: nn.Module,
    seq_list: list[dict[str, Any]],
    seq_len: int = 32,
    start_k: int = 0,
    batch_size: int = 256,
    device: torch.device = torch.device("cuda"),
    is_detector: bool = False,
) -> dict[str, np.ndarray]:
    """モデルから 512次元対局埋め込み（および検出器の場合は確率・ロジット）を抽出する．"""
    model.eval()
    border_plane = get_border_plane(device, 9, 9)
    embs_all: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []

    for i in range(0, len(seq_list), batch_size):
        chunk = seq_list[i : i + batch_size]
        b_bef, b_aft, meta, mids, mask = collate_ebs_batch(
            chunk, seq_len=seq_len, start_k=start_k, is_training=False
        )
        b_bef = b_bef.to(device, non_blocking=True)
        b_aft = b_aft.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        mids = mids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            x_74 = expand_shogi_batch_to_74ch(b_bef, b_aft, meta, border_plane)
            if is_detector:
                logits, emb = model(x_74, mids, mask=mask, return_embedding=True)
                logits_all.append(logits.float().cpu().numpy())
            else:
                emb = model(x_74, mids, mask=mask)
        embs_all.append(emb.float().cpu().numpy())

    out: dict[str, np.ndarray] = {"embeddings": np.concatenate(embs_all, axis=0)}
    if is_detector:
        logits_np = np.concatenate(logits_all, axis=0)
        out["logits"] = logits_np
        out["probs"] = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
    return out


def evaluate_stylometry_identification(
    backbone: ShogiBehavioralStylometryModel,
    test_games: list[dict[str, Any]],
    label_filter: int,
    min_games: int = 10,
    start_k: int = 15,
    seq_len: int = 32,
    device: torch.device = torch.device("cuda"),
) -> dict[str, float]:
    """未見の Test 分割プレイヤーを前半 Ref・後半 Query に分け個人同定 P@1 / P@5 / MRR を算出する．"""
    sub_games = [g for g in test_games if g["label"] == label_filter]
    by_p = _group_player_sequences(sub_games, min_games=min_games, min_moves=max(20, start_k + 8))
    players = sorted(by_p.keys())
    if len(players) < 5:
        return {"num_players": len(players), "P@1": 0.0, "P@5": 0.0, "MRR": 0.0}

    ref_seqs, qry_seqs = [], []
    ref_counts, qry_counts = [], []
    for p in players:
        seqs = by_p[p]
        half = len(seqs) // 2
        r = seqs[:half]
        q = seqs[half:]
        ref_counts.append((len(ref_seqs), len(ref_seqs) + len(r)))
        qry_counts.append((len(qry_seqs), len(qry_seqs) + len(q)))
        ref_seqs.extend(r)
        qry_seqs.extend(q)

    ref_embs = extract_ebs_embeddings(backbone, ref_seqs, seq_len=seq_len, start_k=start_k, device=device)["embeddings"]
    qry_embs = extract_ebs_embeddings(backbone, qry_seqs, seq_len=seq_len, start_k=start_k, device=device)["embeddings"]

    ref_mat = []
    for s, e in ref_counts:
        c = ref_embs[s:e].mean(axis=0)
        ref_mat.append(c / (np.linalg.norm(c) + 1e-8))
    ref_matrix = np.stack(ref_mat, axis=0)

    qry_mat = []
    for s, e in qry_counts:
        q = qry_embs[s:e].mean(axis=0)
        qry_mat.append(q / (np.linalg.norm(q) + 1e-8))
    qry_matrix = np.stack(qry_mat, axis=0)

    sim = qry_matrix @ ref_matrix.T
    order = np.argsort(-sim, axis=1)
    targets = np.arange(len(players))[:, None]
    ranks = np.argmax(order == targets, axis=1) + 1
    return {
        "num_players": len(players),
        "P@1": float(np.mean(ranks == 1)),
        "P@5": float(np.mean(ranks <= 5)),
        "MRR": float(np.mean(1.0 / ranks)),
    }


def train_ge2e_backbone(
    train_games: list[dict[str, Any]],
    label_filter: int,
    num_steps: int = 260,
    n_players: int = 32,
    m_games: int = 8,
    seq_len: int = 32,
    lr: float = 3e-4,
    min_player_games: int = 20,
    device: torch.device = torch.device("cuda"),
    seed: int = 42,
    desc: str = "GE2E Pretraining",
) -> tuple[ShogiBehavioralStylometryModel, float]:
    """Train 分割のみのプレイヤーデータを用いて GE2E スタイロメトリ・バックボーンを学習する．"""
    set_seed(seed)
    sub_games = [g for g in train_games if g["label"] == label_filter]
    by_p = _group_player_sequences(sub_games, min_games=min_player_games, min_moves=20)
    eligible = sorted(by_p.keys())
    n_p = min(n_players, len(eligible))

    model = ShogiBehavioralStylometryModel().to(device)
    criterion = GE2ELoss().to(device)
    border_plane = get_border_plane(device, 9, 9)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": lr, "weight_decay": 1e-2},
            {"params": criterion.parameters(), "lr": 5e-3, "weight_decay": 0.0},
        ]
    )

    t0 = time.perf_counter()
    pbar = tqdm(range(1, num_steps + 1), desc=desc, leave=True)
    for step in pbar:
        model.train()
        criterion.train()
        if step <= 30:
            scale = step / 30.0
            optimizer.param_groups[0]["lr"] = lr * scale
            optimizer.param_groups[1]["lr"] = 5e-3 * scale

        chosen_players = random.sample(eligible, n_p)
        batch_seqs = []
        for p in chosen_players:
            batch_seqs.extend(random.sample(by_p[p], m_games))

        b_bef, b_aft, meta, mids, mask = collate_ebs_batch(
            batch_seqs, seq_len=seq_len, start_k=None, is_training=True
        )
        b_bef = b_bef.to(device, non_blocking=True)
        b_aft = b_aft.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        mids = mids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            x_74 = expand_shogi_batch_to_74ch(b_bef, b_aft, meta, border_plane)
            embs = model(x_74, mids, mask=mask).view(n_p, m_games, -1)

        loss, sim_mat = criterion(embs.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 20 == 0 or step == num_steps:
            acc = (sim_mat.argmax(dim=-1) == torch.arange(n_p, device=device).unsqueeze(1)).float().mean().item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", batch_acc=f"{acc:.3f}")

    elapsed = time.perf_counter() - t0
    return model, float(elapsed)


# ==============================================================================
# 2. 対局単位集約推論・ベースライン・線形プローブ・EBS検出器学習
# ==============================================================================

def _probs_to_game_level(
    side_probs: np.ndarray,
    side_samples: list[dict[str, Any]],
    n_games: int,
) -> np.ndarray:
    """手番別サンプルの予測確率を各対局の有効手番平均 (p_sente + p_gote)/2 に集約する．"""
    sums = np.zeros(n_games, dtype=np.float64)
    cnts = np.zeros(n_games, dtype=np.int32)
    for prob, samp in zip(side_probs, side_samples):
        g_pos = samp["game_pos"]
        sums[g_pos] += float(prob)
        cnts[g_pos] += 1
    out = np.full(n_games, 0.5, dtype=np.float64)
    valid = cnts > 0
    out[valid] = sums[valid] / cnts[valid]
    return out


def predict_ebs_games(
    model: nn.Module,
    games: list[dict[str, Any]],
    seq_len: int = 32,
    start_k: int = 0,
    batch_size: int = 256,
    device: torch.device = torch.device("cuda"),
    is_detector: bool = True,
) -> dict[str, Any]:
    """対局リストに対して手番単体確率および対局単位（先後平均）確率を返す．"""
    side_samples = build_side_samples(games, min_player_moves=1)
    seqs = [s["game"] for s in side_samples]
    ext = extract_ebs_embeddings(
        model, seqs, seq_len=seq_len, start_k=start_k, batch_size=batch_size, device=device, is_detector=is_detector
    )
    res: dict[str, Any] = {
        "side_samples": side_samples,
        "side_y_true": np.array([s["label"] for s in side_samples], dtype=np.int64),
        "side_embeddings": ext["embeddings"],
    }
    if is_detector:
        res["side_probs"] = ext["probs"]
        res["side_logits"] = ext["logits"]
        res["game_probs"] = _probs_to_game_level(ext["probs"], side_samples, len(games))
        res["game_y_true"] = np.array([g["label"] for g in games], dtype=np.int64)
    return res


def _extract_move_freq_csr(
    side_samples: list[dict[str, Any]],
    start_k: int = 0,
    seq_len: int = 32,
    action_space: int = 7128,
) -> csr_matrix:
    rows, cols, data = [], [], []
    for i, s in enumerate(side_samples):
        mids = s["game"]["move_ids"][start_k : start_k + seq_len]
        if len(mids) == 0:
            continue
        vals, counts = np.unique(np.clip(mids, 0, action_space - 1), return_counts=True)
        norm = np.linalg.norm(counts) + 1e-8
        for v, c in zip(vals, counts):
            rows.append(i)
            cols.append(int(v))
            data.append(float(c / norm))
    return csr_matrix((data, (rows, cols)), shape=(len(side_samples), action_space), dtype=np.float32)


def evaluate_move_freq_lr(
    train_games: list[dict[str, Any]],
    test_games: list[dict[str, Any]],
    start_k: int = 0,
    seq_len: int = 64,
) -> dict[str, Any]:
    """7,128次元着手頻度ベクトル上の LogisticRegression ベースライン．"""
    t0 = time.perf_counter()
    tr_s = build_side_samples(train_games, min_player_moves=1)
    te_s = build_side_samples(test_games, min_player_moves=1)

    x_tr = _extract_move_freq_csr(tr_s, start_k=start_k, seq_len=seq_len)
    y_tr = np.array([s["label"] for s in tr_s], dtype=np.int64)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf.fit(x_tr, y_tr)

    x_te = _extract_move_freq_csr(te_s, start_k=start_k, seq_len=seq_len)
    y_te_side = np.array([s["label"] for s in te_s], dtype=np.int64)
    side_probs = clf.predict_proba(x_te)[:, 1]
    game_probs = _probs_to_game_level(side_probs, te_s, len(test_games))
    elapsed = time.perf_counter() - t0
    return {
        "side_y_true": y_te_side,
        "side_probs": side_probs,
        "game_y_true": np.array([g["label"] for g in test_games], dtype=np.int64),
        "game_probs": game_probs,
        "elapsed_sec": float(elapsed),
    }


def evaluate_frozen_ge2e_probe(
    backbone: ShogiBehavioralStylometryModel,
    train_games: list[dict[str, Any]],
    test_games: list[dict[str, Any]],
    start_k: int = 0,
    seq_len: int = 32,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    """凍結 GE2E バックボーンの 512次元埋め込みを用いた線形プローブ（教師なし転移検証）．"""
    t0 = time.perf_counter()
    tr_out = predict_ebs_games(backbone, train_games, seq_len=seq_len, start_k=start_k, device=device, is_detector=False)
    te_out = predict_ebs_games(backbone, test_games, seq_len=seq_len, start_k=start_k, device=device, is_detector=False)

    y_tr_side = tr_out["side_y_true"]
    clf = LogisticRegression(C=5.0, max_iter=1000, random_state=42)
    clf.fit(tr_out["side_embeddings"], y_tr_side)

    side_probs = clf.predict_proba(te_out["side_embeddings"])[:, 1]
    game_probs = _probs_to_game_level(side_probs, te_out["side_samples"], len(test_games))
    elapsed = time.perf_counter() - t0
    return {
        "side_y_true": te_out["side_y_true"],
        "side_probs": side_probs,
        "game_y_true": np.array([g["label"] for g in test_games], dtype=np.int64),
        "game_probs": game_probs,
        "te_embeddings": te_out["side_embeddings"],
        "elapsed_sec": float(elapsed),
    }


def train_ebs_detector(
    train_games: list[dict[str, Any]],
    backbone_state_dict: dict[str, torch.Tensor] | None = None,
    num_steps: int = 800,
    batch_size: int = 128,
    grad_accum: int = 1,
    seq_len: int = 32,
    start_k: int | None = None,
    lr_backbone: float = 3e-4,
    lr_head: float = 5e-4,
    device: torch.device = torch.device("cuda"),
    seed: int = 42,
    desc: str = "Training EBS Detector",
) -> tuple[ShogiCheatDetectionModel, float]:
    """1:1 クラス均衡サンプリングと BCEWithLogitsLoss で EBS 分類器を学習する．"""
    set_seed(seed)
    model = ShogiCheatDetectionModel().to(device)
    if backbone_state_dict is not None:
        model.backbone.load_state_dict(
            {k: v.to(device) for k, v in backbone_state_dict.items()}, strict=True
        )

    border_plane = get_border_plane(device, 9, 9)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": lr_backbone, "weight_decay": 1e-2},
            {"params": model.classifier.parameters(), "lr": lr_head, "weight_decay": 1e-2},
        ]
    )
    base_lrs = [lr_backbone, lr_head]

    all_sides = build_side_samples(train_games, min_player_moves=1)
    pro_seqs = [s["game"] for s in all_sides if s["label"] == 0]
    ai_seqs = [s["game"] for s in all_sides if s["label"] == 1]

    micro_bsz = max(2, batch_size // max(1, grad_accum))
    half_micro = micro_bsz // 2
    warmup_steps = min(50, max(10, num_steps // 10))

    t0 = time.perf_counter()
    pbar = tqdm(range(1, num_steps + 1), desc=desc, leave=True)
    for step in pbar:
        model.train()
        if step <= warmup_steps:
            scale = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, num_steps - warmup_steps)
            scale = 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * scale

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_acc = 0.0

        for _ in range(grad_accum):
            s_pro = random.sample(pro_seqs, min(half_micro, len(pro_seqs)))
            s_ai = random.sample(ai_seqs, min(half_micro, len(ai_seqs)))
            b_seqs = s_pro + s_ai
            b_lbl = torch.tensor([0.0] * len(s_pro) + [1.0] * len(s_ai), dtype=torch.float32, device=device)

            b_bef, b_aft, meta, mids, mask = collate_ebs_batch(
                b_seqs, seq_len=seq_len, start_k=start_k, is_training=(start_k is None)
            )
            b_bef = b_bef.to(device, non_blocking=True)
            b_aft = b_aft.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            mids = mids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                x_74 = expand_shogi_batch_to_74ch(b_bef, b_aft, meta, border_plane)
                logits = model(x_74, mids, mask=mask)
                loss = criterion(logits.float(), b_lbl) / float(grad_accum)

            loss.backward()
            step_loss += loss.item()
            with torch.no_grad():
                step_acc += ((logits.float() >= 0.0).float() == b_lbl).float().mean().item() / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 25 == 0 or step == num_steps:
            pbar.set_postfix(loss=f"{step_loss:.4f}", acc=f"{step_acc:.3f}")

    elapsed = time.perf_counter() - t0
    return model, float(elapsed)


# ==============================================================================
# 3. ex004 フェーズ分割の ebs スライス生成（固定・非重複・動的進行度）
# ==============================================================================

def slice_ebs_games_by_ply_range(
    games: list[dict[str, Any]],
    start_plies: np.ndarray | int,
    end_plies: np.ndarray | int,
) -> list[dict[str, Any]]:
    """指定された全体手数区間 [start_ply, end_ply] に該当する各手番の手のみを切り出す．"""
    n = len(games)
    if isinstance(start_plies, int):
        sp_arr = np.full(n, start_plies, dtype=np.int32)
    else:
        sp_arr = np.asarray(start_plies, dtype=np.int32)
    if isinstance(end_plies, int):
        ep_arr = np.full(n, end_plies, dtype=np.int32)
    else:
        ep_arr = np.asarray(end_plies, dtype=np.int32)

    sliced: list[dict[str, Any]] = []
    for idx, rec in enumerate(games):
        sp = int(sp_arr[idx])
        ep = int(ep_arr[idx])
        new_rec = dict(rec)
        for side_key in ("sente", "gote"):
            seq = rec[side_key]
            plies = seq["plies"]
            keep = (plies >= sp) & (plies <= ep)
            new_rec[side_key] = {
                "boards_before": seq["boards_before"][keep],
                "boards_after": seq["boards_after"][keep],
                "meta": seq["meta"][keep],
                "move_ids": seq["move_ids"][keep],
                "plies": plies[keep],
                "is_furibisha": seq["is_furibisha"],
            }
        sliced.append(new_rec)
    return sliced


def compute_ex004_phase_ranges(npz_path: str | Path = "datasets/shogi_dataset.npz", seed: int = 42) -> dict[str, Any]:
    """ex004 と同一の Ridge 回帰進行度モデルを訓練し，動的フェーズ区間を返す．"""
    splits = load_shogi_splits(npz_path)
    scaler, ridge, reg_metrics = fit_progress_estimator(
        splits["moves_train"], splits["num_moves_train"], max_train_games=4000, seed=seed
    )
    dyn_tr = compute_dynamic_phase_ranges(splits["moves_train"], splits["num_moves_train"], scaler, ridge)
    dyn_te = compute_dynamic_phase_ranges(splits["moves_test"], splits["num_moves_test"], scaler, ridge)
    return {
        "reg_metrics": reg_metrics,
        "dyn_train": dyn_tr,
        "dyn_test": dyn_te,
    }


# ==============================================================================
# 4. 横断評価（部分窓感度・交絡統制・複数対局集約・年代/戦型・Attention/t-SNE）
# ==============================================================================

def evaluate_ebs_window_grid(
    model: ShogiCheatDetectionModel,
    test_games: list[dict[str, Any]],
    k_list: tuple[int, ...] = (0, 5, 10, 15, 20, 25),
    l_list: tuple[int, ...] = (8, 16, 24, 32),
    device: torch.device = torch.device("cuda"),
) -> pd.DataFrame:
    """開始プレイヤー手数 k × 観測手数 L の全組み合わせにおける部分ソフト指し検出性能を計測する．"""
    y_true = np.array([g["label"] for g in test_games], dtype=np.int64)
    rows = []
    for k in k_list:
        for l_len in l_list:
            pred = predict_ebs_games(model, test_games, seq_len=l_len, start_k=k, device=device, is_detector=True)
            m_game = compute_cross_project_metrics(y_true, pred["game_probs"])
            m_side = compute_cross_project_metrics(pred["side_y_true"], pred["side_probs"])
            rows.append(
                {
                    "start_k": k,
                    "start_ply_approx": 2 * k + 1,
                    "window_L": l_len,
                    "window_ply_approx": 2 * l_len,
                    "Game_ROC_AUC": m_game["ROC-AUC"],
                    "Game_Acc (%)": m_game["Test Acc (%)"],
                    "Game_TPR@1%": m_game["TPR@FPR<=1% (%)"],
                    "Side_ROC_AUC": m_side["ROC-AUC"],
                    "Side_Acc (%)": m_side["Test Acc (%)"],
                }
            )
    return pd.DataFrame(rows)


@torch.no_grad()
def compute_ebs_attention_profile(
    model: ShogiCheatDetectionModel,
    test_games: list[dict[str, Any]],
    k_values: tuple[int, ...] = (0, 15),
    seq_len: int = 30,
    max_samples: int = 400,
    device: torch.device = torch.device("cuda"),
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """4層 Transformer 平均 Attention 重みの手数位置ごとの分布を算出する．"""
    model.eval()
    border_plane = get_border_plane(device, 9, 9)
    all_sides = build_side_samples(test_games, min_player_moves=max(k_values) + seq_len)
    rng = np.random.default_rng(42)
    idx_sel = rng.choice(len(all_sides), size=min(max_samples, len(all_sides)), replace=False)
    valid_seqs = [all_sides[i]["game"] for i in idx_sel]

    results: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in k_values:
        b_bef, b_aft, meta, mids, mask = collate_ebs_batch(valid_seqs, seq_len=seq_len, start_k=k, is_training=False)
        b_bef = b_bef.to(device)
        b_aft = b_aft.to(device)
        meta = meta.to(device)
        mids = mids.to(device)
        mask = mask.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            x_74 = expand_shogi_batch_to_74ch(b_bef, b_aft, meta, border_plane)
            _, attn_list = model(x_74, mids, mask=mask, return_attn=True)

        last_attn = torch.stack(attn_list, dim=0).mean(dim=0)  # (B, H, L, L)
        per_move = last_attn.mean(dim=(1, 2)).float().cpu().numpy()  # (B, L)
        mean_attn = per_move.mean(axis=0)
        se_attn = per_move.std(axis=0) / np.sqrt(max(1, len(valid_seqs)))
        results[k] = (mean_attn, se_attn)
    return results


def evaluate_confounders_multi_model(
    probs_dict: dict[str, np.ndarray],
    y_test: np.ndarray,
    test_meta: pd.DataFrame,
    is_furibisha_game: np.ndarray,
) -> pd.DataFrame:
    """全モデル横断で対局長・戦型交絡を統制した 5 条件を評価する．"""
    num_moves = test_meta["num_moves"].to_numpy()
    conditions = [
        ("全対局 (All)", np.ones(len(y_test), dtype=bool)),
        ("対局長統制 (>=96手)", num_moves >= 96),
        ("完全非パディング (>=128手)", num_moves >= 128),
        ("居飛車対局のみ", is_furibisha_game == 0),
        ("振り飛車対局のみ", is_furibisha_game == 1),
    ]
    rows = []
    for cond_name, mask in conditions:
        y_sub = y_test[mask]
        n_hum = int((y_sub == 0).sum())
        n_ai = int((y_sub == 1).sum())
        for m_name, probs in probs_dict.items():
            m = compute_cross_project_metrics(y_sub, probs[mask])
            rows.append(
                {
                    "Condition": cond_name,
                    "Model": m_name,
                    "N_Total": int(mask.sum()),
                    "N_Human": n_hum,
                    "N_AI": n_ai,
                    "Test Acc (%)": m["Test Acc (%)"],
                    "ROC-AUC": m["ROC-AUC"],
                    "PR-AUC": m["PR-AUC"],
                    "TPR@FPR<=1% (%)": m["TPR@FPR<=1% (%)"],
                }
            )
    return pd.DataFrame(rows)


def evaluate_multi_game_aggregation(
    probs_dict: dict[str, np.ndarray],
    test_meta: pd.DataFrame,
    min_player_games: int = 15,
    n_games_list: tuple[int, ...] = (1, 2, 3, 5, 10, 15),
    n_trials: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """未見 Test プレイヤーのうち min_player_games 局以上保有する棋士・AI の N 局平均検出性能を計測する．"""
    # プレイヤーごとに保有テスト対局インデックスを収集
    player_game_indices: dict[str, list[int]] = {}
    player_labels: dict[str, int] = {}
    for row_idx, row in test_meta.iterrows():
        lbl = int(row["label"])
        for pcol in ("p1", "p2"):
            pname = str(row[pcol])
            player_game_indices.setdefault(pname, []).append(row_idx)
            player_labels[pname] = lbl

    eligible_players = [p for p, idxs in player_game_indices.items() if len(idxs) >= min_player_games]
    n_hum_p = sum(1 for p in eligible_players if player_labels[p] == 0)
    n_ai_p = sum(1 for p in eligible_players if player_labels[p] == 1)

    rng = np.random.default_rng(seed)
    rows = []
    for n_take in n_games_list:
        sampled_sets = []
        y_t = np.array([player_labels[p] for p in eligible_players], dtype=np.int64)
        for _ in range(n_trials):
            trial_idxs = [rng.choice(player_game_indices[p], size=n_take, replace=False) for p in eligible_players]
            sampled_sets.append(trial_idxs)

        for m_name, probs in probs_dict.items():
            aucs, accs, tpr1s, fpr90s = [], [], [], []
            for trial_idxs in sampled_sets:
                p_scores = np.array([float(np.mean(probs[idxs])) for idxs in trial_idxs], dtype=np.float64)
                m = compute_cross_project_metrics(y_t, p_scores)
                aucs.append(m["ROC-AUC"])
                accs.append(m["Test Acc (%)"])
                tpr1s.append(m["TPR@FPR<=1% (%)"])
                fpr90s.append(m["FPR@TPR>=90% (%)"])
            rows.append(
                {
                    "Model": m_name,
                    "n_games": int(n_take),
                    "N_Human_Players": n_hum_p,
                    "N_AI_Players": n_ai_p,
                    "ROC-AUC": float(np.mean(aucs)),
                    "ROC-AUC_std": float(np.std(aucs)),
                    "Acc (%)": float(np.mean(accs)),
                    "TPR@FPR<=1% (%)": float(np.mean(tpr1s)),
                    "FPR@TPR>=90% (%)": float(np.mean(fpr90s)),
                }
            )
    return pd.DataFrame(rows)


def evaluate_era_and_opening_bias(
    probs_dict: dict[str, np.ndarray],
    test_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """プロ棋士テスト対局 (2,193局) の年代別・戦型別 AI 類似スコアおよび誤検出率を全モデル横断で算出する．"""
    hum_mask = (test_meta["label"] == 0).to_numpy()
    hum_meta = test_meta[hum_mask].reset_index(drop=True)
    y_all = test_meta["label"].to_numpy()

    # 各モデルの全体 TPR=90% 達成閾値も参考算出
    thr90_dict: dict[str, float] = {}
    for m_name, probs in probs_dict.items():
        fpr, tpr, thrs = roc_curve(y_all, probs)
        idx = np.where(tpr >= 0.90)[0]
        thr90_dict[m_name] = float(thrs[idx[0]]) if len(idx) > 0 else 0.5

    era_order = ["~1999", "2000-2009", "2010-2016", "2017-2020", "2021-2024"]
    era_rows = []
    for era in era_order:
        em = (hum_meta["era"] == era).to_numpy()
        n_g = int(em.sum())
        if n_g == 0:
            continue
        for m_name, probs in probs_dict.items():
            hp = probs[hum_mask][em]
            era_rows.append(
                {
                    "Era": era,
                    "Model": m_name,
                    "N": n_g,
                    "Mean P(AI)": float(np.mean(hp)),
                    "FP@0.5 (%)": float(np.mean(hp >= 0.5)) * 100.0,
                    "FP@TPR90 (%)": float(np.mean(hp >= thr90_dict[m_name])) * 100.0,
                }
            )

    opening_counts = hum_meta["opening"].value_counts()
    openings_sorted = [op for op, cnt in opening_counts.items() if op and cnt >= 50]
    op_rows = []
    for op in openings_sorted:
        om = (hum_meta["opening"] == op).to_numpy()
        n_g = int(om.sum())
        for m_name, probs in probs_dict.items():
            hp = probs[hum_mask][om]
            op_rows.append(
                {
                    "Opening": op,
                    "Model": m_name,
                    "N": n_g,
                    "Mean P(AI)": float(np.mean(hp)),
                    "FP@0.5 (%)": float(np.mean(hp >= 0.5)) * 100.0,
                    "FP@TPR90 (%)": float(np.mean(hp >= thr90_dict[m_name])) * 100.0,
                }
            )
    return pd.DataFrame(era_rows), pd.DataFrame(op_rows)


# ==============================================================================
# 5. 可視化ユーティリティ (report/img/ex005_*.png)
# ==============================================================================

def _save_fig(fig: plt.Figure, save_path: str | Path) -> Path:
    out_p = Path(save_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_main_comparison(
    y_test: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    summary_df: pd.DataFrame,
    save_path: str | Path = "report/img/ex005_main_comparison.png",
) -> Path:
    """主比較（ROC 曲線・PR 曲線・ROC-AUC / TPR@FPR<=1% 棒グラフ）を描画する．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    palette = {
        "3DCNN (128手)": "#1f77b4",
        "2DCNN+LSTM [SADM] (128手)": "#2ca02c",
        "EBS-Transformer (GE2E-FT, L=64)": "#d62728",
        "EBS-Transformer (Scratch, L=64)": "#ff7f0e",
        "EBS-Transformer (GE2E-FT, L=32, k=0)": "#9467bd",
        "EBS-Transformer (GE2E-FT, L=32, k=15)": "#8c564b",
        "GE2E-Pro 凍結プローブ (L=64)": "#e377c2",
        "着手頻度 LR (L=64)": "#7f7f7f",
    }

    for m_name, probs in probs_dict.items():
        color = palette.get(m_name, None)
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{m_name} ({roc_auc:.4f})", lw=1.9, color=color)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, label=f"{m_name} ({pr_auc:.4f})", lw=1.9, color=color)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].axvline(0.01, color="crimson", ls=":", lw=1.2, label="FPR=1% 基準")
    axes[0].set_title("ROC 曲線（未見テスト 4,386局）", fontsize=12)
    axes[0].set_xlabel("False Positive Rate (誤検出率)")
    axes[0].set_ylabel("True Positive Rate (検出率)")
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Precision-Recall 曲線", fontsize=12)
    axes[1].set_xlabel("Recall (再現率)")
    axes[1].set_ylabel("Precision (適合率)")
    axes[1].legend(fontsize=7.5, loc="lower left")
    axes[1].grid(alpha=0.25)

    plot_df = summary_df.sort_values("ROC-AUC", ascending=True)
    y_pos = np.arange(len(plot_df))
    h = 0.38
    axes[2].barh(y_pos + h / 2, plot_df["ROC-AUC"] * 100.0, height=h, color="#4c72b0", label="ROC-AUC (×100)")
    axes[2].barh(y_pos - h / 2, plot_df["TPR@FPR<=1% (%)"], height=h, color="#dd8452", label="TPR@FPR<=1% (%)")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(plot_df["Model"], fontsize=8.5)
    axes[2].set_xlim(0, 108)
    axes[2].set_xlabel("スコア (%)")
    axes[2].set_title("識別性能と厳格運用検出率の対比", fontsize=12)
    axes[2].legend(fontsize=8.5, loc="lower right")
    axes[2].grid(axis="x", alpha=0.25)
    for idx_r, (_, row) in enumerate(plot_df.iterrows()):
        axes[2].text(row["ROC-AUC"] * 100.0 + 0.8, idx_r + h / 2, f"{row['ROC-AUC']:.4f}", va="center", fontsize=7.5)
        axes[2].text(row["TPR@FPR<=1% (%)"] + 0.8, idx_r - h / 2, f"{row['TPR@FPR<=1% (%)']:.1f}%", va="center", fontsize=7.5)

    return _save_fig(fig, save_path)


def plot_phase_3models_comparison(
    phase_df: pd.DataFrame,
    save_path: str | Path = "report/img/ex005_phase_3models.png",
) -> Path:
    """3DCNN vs 2DCNN+LSTM vs EBS-Transformer の全 10 局面フェーズ比較図を描画する．"""
    configure_japanese_font()
    cond_order = [
        "棋譜全体 (1-128手)",
        "固定: 序盤 (1-60手)",
        "固定: 中盤 (31-90手)",
        "固定: 終盤 (61-120手)",
        "非重複固定: 序盤 (1-40手)",
        "非重複固定: 中盤 (41-80手)",
        "非重複固定: 終盤 (81-120手)",
        "動的: 序盤 (進行度 < 1/3)",
        "動的: 中盤 (1/3 <= 進行度 < 2/3)",
        "動的: 終盤 (進行度 >= 2/3)",
    ]
    archs = ["従来手法 (3DCNN)", "提案手法 (2DCNN+LSTM)", "EBS-Transformer (GE2E-FT)"]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    x = np.arange(len(cond_order))
    w = 0.26

    for metric_idx, (col, title, ylim) in enumerate(
        [
            ("Test Acc (%)", "局面フェーズ別 Test Accuracy (%) の 3アーキテクチャ横断比較", (60, 98)),
            ("ROC-AUC", "局面フェーズ別 ROC-AUC の 3アーキテクチャ横断比較", (0.68, 1.00)),
        ]
    ):
        ax = axes[metric_idx]
        for a_idx, arch in enumerate(archs):
            vals = []
            for cond in cond_order:
                sub = phase_df[(phase_df["Condition"] == cond) & (phase_df["Arch"] == arch)]
                vals.append(float(sub[col].iloc[0]) if len(sub) > 0 else np.nan)
            offset = (a_idx - 1) * w
            bars = ax.bar(x + offset, vals, width=w, color=colors[a_idx], label=arch, alpha=0.92)
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    fmt = f"{v:.1f}" if metric_idx == 0 else f"{v:.3f}"
                    ax.text(b.get_x() + b.get_width() / 2, v + (0.4 if metric_idx == 0 else 0.004), fmt,
                            ha="center", va="bottom", fontsize=7.0, rotation=45)
        ax.set_ylabel(col, fontsize=11)
        ax.set_title(title, fontsize=12.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=9.5, loc="upper right")

    short_labels = [
        "全体\n(1-128)",
        "固定重複\n序盤(1-60)",
        "固定重複\n中盤(31-90)",
        "固定重複\n終盤(61-120)",
        "非重複\n序盤(1-40)",
        "非重複\n中盤(41-80)",
        "非重複\n終盤(81-120)",
        "動的進行\n序盤(<1/3)",
        "動的進行\n中盤(1/3-2/3)",
        "動的進行\n終盤(>=2/3)",
    ]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=9.5)
    return _save_fig(fig, save_path)


def plot_window_and_attention(
    grid_df: pd.DataFrame,
    attn_dict: dict[int, tuple[np.ndarray, np.ndarray]],
    save_path: str | Path = "report/img/ex005_window_and_attention.png",
) -> Path:
    """左: 部分ソフト指し窓 k × L の ROC-AUC ヒートマップ / 右: Attention 重み時間分布．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    piv = grid_df.pivot(index="window_L", columns="start_k", values="Game_ROC_AUC").sort_index(ascending=False)
    im = axes[0].imshow(piv.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.80, vmax=0.98)
    axes[0].set_xticks(range(len(piv.columns)))
    axes[0].set_xticklabels([f"k={c}\n(約{2*c+1}手~)" for c in piv.columns], fontsize=9)
    axes[0].set_yticks(range(len(piv.index)))
    axes[0].set_yticklabels([f"L={r}\n({2*r}ply)" for r in piv.index], fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            val = piv.to_numpy()[i, j]
            txt_c = "white" if val > 0.91 else "black"
            axes[0].text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_c, fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel("スキップ手数 k（片側プレイヤー基準）", fontsize=11)
    axes[0].set_ylabel("観測手数 L（片側プレイヤー基準）", fontsize=11)
    axes[0].set_title("EBS-Transformer 部分区間別 ROC-AUC (対局単位)", fontsize=12)
    fig.colorbar(im, ax=axes[0], shrink=0.85, label="ROC-AUC")

    colors = {0: "#1f77b4", 15: "#d62728"}
    for k, (mean_a, se_a) in attn_dict.items():
        t = np.arange(1, len(mean_a) + 1)
        c = colors.get(k, "#2ca02c")
        lbl = f"k={k} (第{2*k+1}手以降)"
        axes[1].plot(t, mean_a, lw=2.2, color=c, label=lbl)
        axes[1].fill_between(t, mean_a - 1.96 * se_a, mean_a + 1.96 * se_a, color=c, alpha=0.18)
    axes[1].set_xlabel("評価窓内の相対手数 t (片側プレイヤー手番)", fontsize=11)
    axes[1].set_ylabel("4層 Transformer 平均 Attention 重み", fontsize=11)
    axes[1].set_title("Transformer Attention の手数別集中度", fontsize=12)
    axes[1].legend(fontsize=9.5)
    axes[1].grid(alpha=0.25)

    return _save_fig(fig, save_path)


def plot_confounder_and_ngames(
    conf_df: pd.DataFrame,
    ngames_df: pd.DataFrame,
    save_path: str | Path = "report/img/ex005_confounder_and_ngames.png",
) -> Path:
    """左: 交絡因子統制 5 条件比較 / 右: 複数対局集約 (N=1..15) の 3 アーキテクチャ横断比較．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))

    models = list(conf_df["Model"].unique())
    conds = list(conf_df["Condition"].unique())
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    x = np.arange(len(conds))
    w = 0.8 / max(1, len(models))

    for m_idx, m_name in enumerate(models):
        sub = conf_df[conf_df["Model"] == m_name]
        vals = [float(sub[sub["Condition"] == c]["ROC-AUC"].iloc[0]) for c in conds]
        axes[0].bar(x + (m_idx - (len(models) - 1) / 2) * w, vals, width=w, label=m_name, color=colors[m_idx % len(colors)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace(" ", "\n") for c in conds], fontsize=8.5)
    axes[0].set_ylim(0.85, 1.00)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("交絡統制条件下の ROC-AUC", fontsize=12)
    axes[0].legend(fontsize=7.5, loc="lower left")
    axes[0].grid(axis="y", alpha=0.25)

    for m_idx, m_name in enumerate(models):
        sub = ngames_df[ngames_df["Model"] == m_name].sort_values("n_games")
        c = colors[m_idx % len(colors)]
        axes[1].plot(sub["n_games"], sub["ROC-AUC"], marker="o", lw=2.0, label=m_name, color=c)
        axes[2].plot(sub["n_games"], sub["TPR@FPR<=1% (%)"], marker="s", lw=2.0, label=m_name, color=c)

    axes[1].set_xlabel("集約対局数 N（1プレイヤーあたり）")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0.92, 1.002)
    axes[1].set_title("未見プレイヤー N局集約時の ROC-AUC", fontsize=12)
    axes[1].legend(fontsize=8.0, loc="lower right")
    axes[1].grid(alpha=0.25)

    axes[2].set_xlabel("集約対局数 N（1プレイヤーあたり）")
    axes[2].set_ylabel("TPR @ FPR<=1% (%)")
    axes[2].set_ylim(40, 102)
    axes[2].set_title("誤検出率 1% 未満での真陽性率 (TPR)", fontsize=12)
    axes[2].legend(fontsize=8.0, loc="lower right")
    axes[2].grid(alpha=0.25)

    return _save_fig(fig, save_path)


def plot_era_and_opening_bias(
    era_df: pd.DataFrame,
    op_df: pd.DataFrame,
    save_path: str | Path = "report/img/ex005_era_and_opening.png",
) -> Path:
    """左: 年代別プロ棋士平均 P(AI) / 中: 年代別誤検出率 / 右: 戦型別プロ棋士平均 P(AI)．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))
    models = list(era_df["Model"].unique())
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    eras = list(era_df["Era"].unique())

    for m_idx, m_name in enumerate(models):
        sub = era_df[era_df["Model"] == m_name]
        c = colors[m_idx % len(colors)]
        axes[0].plot(eras, sub["Mean P(AI)"], marker="o", lw=2.2, color=c, label=m_name)
        axes[1].plot(eras, sub["FP@0.5 (%)"], marker="s", lw=2.2, color=c, label=m_name)

    axes[0].set_title("プロ棋士対局の年代別 平均 P(AI) 推移", fontsize=12)
    axes[0].set_xlabel("対局年代")
    axes[0].set_ylabel("プロ棋士対局への平均予測確率 P(AI)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(fontsize=8.0)
    axes[0].grid(alpha=0.25)

    axes[1].set_title("年代別プロ棋士 誤検出率 (閾値 0.50)", fontsize=12)
    axes[1].set_xlabel("対局年代")
    axes[1].set_ylabel("False Positive Rate (%)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(fontsize=8.0)
    axes[1].grid(alpha=0.25)

    ops = list(op_df[op_df["Model"] == models[0]].sort_values("Mean P(AI)", ascending=True)["Opening"])
    y_pos = np.arange(len(ops))
    h = 0.8 / max(1, len(models))
    for m_idx, m_name in enumerate(models):
        sub = op_df[op_df["Model"] == m_name].set_index("Opening").reindex(ops)
        axes[2].barh(y_pos + (m_idx - (len(models) - 1) / 2) * h, sub["Mean P(AI)"], height=h,
                     label=m_name, color=colors[m_idx % len(colors)])
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(ops, fontsize=9)
    axes[2].set_xlabel("プロ棋士対局への平均予測確率 P(AI)")
    axes[2].set_title("主要戦型別プロ棋士の AI 類似度 (戦型別)", fontsize=12)
    axes[2].legend(fontsize=8.0, loc="lower right")
    axes[2].grid(axis="x", alpha=0.25)

    return _save_fig(fig, save_path)


def plot_tsne_comparison(
    emb_frozen: np.ndarray,
    emb_ft: np.ndarray,
    sample_meta: list[dict[str, Any]],
    save_path: str | Path = "report/img/ex005_tsne_embeddings.png",
    seed: int = 42,
) -> Path:
    """凍結 GE2E-Pro 表現と Fine-tuned EBS 表現の t-SNE 2次元射影を比較描画する．"""
    configure_japanese_font()
    categories = []
    for s in sample_meta:
        if s["label"] == 1:
            categories.append("将棋AI (Floodgate)")
        elif s["year"] >= 2017:
            categories.append("現代プロ棋士 (2017-2024)")
        else:
            categories.append("伝統プロ棋士 (~2016)")
    cat_arr = np.array(categories)

    tsne1 = TSNE(n_components=2, perplexity=35, random_state=seed, init="pca", learning_rate="auto")
    z1 = tsne1.fit_transform(emb_frozen)
    tsne2 = TSNE(n_components=2, perplexity=35, random_state=seed, init="pca", learning_rate="auto")
    z2 = tsne2.fit_transform(emb_ft)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    cat_styles = [
        ("伝統プロ棋士 (~2016)", "#1f77b4", "o", 0.55),
        ("現代プロ棋士 (2017-2024)", "#ff7f0e", "^", 0.65),
        ("将棋AI (Floodgate)", "#d62728", "x", 0.65),
    ]
    for ax, z, title in [
        (axes[0], z1, "GE2E-Pro 凍結埋め込み空間 (教師なし人間/AI分離)"),
        (axes[1], z2, "EBS-Transformer (GE2E-FT) 潜在空間"),
    ]:
        for name, color, marker, alpha in cat_styles:
            m = cat_arr == name
            ax.scatter(z[m, 0], z[m, 1], c=color, marker=marker, s=20, alpha=alpha, label=f"{name} ({m.sum()})")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(fontsize=9, loc="best")
        ax.grid(alpha=0.2)

    return _save_fig(fig, save_path)
