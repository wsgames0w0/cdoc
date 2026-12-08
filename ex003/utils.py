"""将棋対局者分類（ex003/ex004）用のオンザフライ盤面展開・GPU学習・評価・可視化ユーティリティ．"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from ex001.utils import configure_japanese_font, set_seed


SHOGI_CLASS_NAMES = ["Human (プロ棋士)", "AI (Floodgate)"]

# 持ち駒種別の最大枚数（合計 38 チャネル）: 歩18, 香4, 桂4, 銀4, 金4, 角2, 飛2
HAND_MAX_COUNTS = [18, 4, 4, 4, 4, 2, 2]
HAND_OFFSETS = [0, 18, 22, 26, 30, 34, 36]  # 52チャネル中の 14 + HAND_OFFSETS[p] が開始位置
UNPROMOTE_TO_HAND = (0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 5, 6)


def build_initial_tensor_and_board() -> tuple[np.ndarray, np.ndarray]:
    """平手初期盤面の 105×9×9 uint8 テンソルと補助盤面配列 (81,) int16 を生成する．"""
    state = np.zeros((105, 9, 9), dtype=np.uint8)
    board = np.full(81, -1, dtype=np.int16)

    # 駒配置のヘルパ
    def put(turn: int, pid: int, row: int, col: int) -> None:
        ch = turn * 52 + pid
        state[ch, row, col] = 1
        board[row * 9 + col] = turn * 14 + pid

    back_row = (1, 2, 3, 4, 7, 4, 3, 2, 1)
    for c, pid in enumerate(back_row):
        put(1, pid, 0, c)
        put(0, pid, 8, c)
    put(1, 6, 1, 1)
    put(1, 5, 1, 7)
    put(0, 5, 7, 1)
    put(0, 6, 7, 7)
    for c in range(9):
        put(1, 0, 2, c)
        put(0, 0, 6, c)

    return state, board


_BASE_STATE, _BASE_BOARD = build_initial_tensor_and_board()


def render_game_tensor(
    moves: np.ndarray,
    num_moves: int,
    start_ply: int = 1,
    seq_len: int = 128,
) -> np.ndarray:
    """1局の指し手配列 (MAX_MOVES, 4) から区間 [start_ply, start_ply + seq_len - 1] の
    105×9×9 バイナリテンソル (seq_len, 105, 9, 9) を生成する．

    Args:
        moves: (MAX_MOVES, 4) の (from_sq, to_sq, piece_id, turn) 配列．
        num_moves: 実際の有効手数．
        start_ply: 出力を開始する 1-indexed の手数（例：1 なら初手後から，31 なら 31 手目後から）．
        seq_len: 出力する時間軸長 T．
    """
    out = np.zeros((seq_len, 105, 9, 9), dtype=np.uint8)
    if num_moves < start_ply or num_moves <= 0:
        return out

    state = _BASE_STATE.copy()
    board = _BASE_BOARD.copy()
    hands = [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]]

    end_ply = min(num_moves, start_ply + seq_len - 1, len(moves))
    for step_idx in range(end_ply):
        f_sq = int(moves[step_idx, 0])
        t_sq = int(moves[step_idx, 1])
        pid = int(moves[step_idx, 2])
        turn = int(moves[step_idx, 3])
        turn_base = turn * 52

        tr, tc = divmod(t_sq, 9)

        if f_sq == -1:
            # 駒打ち：持ち駒を 1 枚減らす（cnt -> cnt - 1）
            cnt = hands[turn][pid] - 1
            hands[turn][pid] = cnt
            h_ch = turn_base + 14 + HAND_OFFSETS[pid] + cnt
            state[h_ch, :, :] = 0
        else:
            # 盤上移動：移動元の駒を削除
            old_val = int(board[f_sq])
            old_pid = old_val % 14
            fr, fc = divmod(f_sq, 9)
            state[turn_base + old_pid, fr, fc] = 0
            board[f_sq] = -1

            # 駒取りがあれば持ち駒を増やす
            dst_val = int(board[t_sq])
            if dst_val >= 0:
                opp_turn = 1 - turn
                cap_pid = dst_val % 14
                state[opp_turn * 52 + cap_pid, tr, tc] = 0
                base_pid = UNPROMOTE_TO_HAND[cap_pid]
                cnt = hands[turn][base_pid]
                h_ch = turn_base + 14 + HAND_OFFSETS[base_pid] + cnt
                state[h_ch, :, :] = 1
                hands[turn][base_pid] = cnt + 1

        # 移動先に手番側の駒を配置
        state[turn_base + pid, tr, tc] = 1
        board[t_sq] = turn * 14 + pid

        # 手を指した直後の手番チャネル (104): 先手が指したら 1 (後手番)，後手が指したら 0 (先手番)
        state[104, :, :] = 1 - turn

        ply = step_idx + 1
        if ply >= start_ply:
            out[ply - start_ply] = state

    return out


class ShogiMovesDataset(Dataset):
    """コンパクトな CSA 指し手配列をそのまま返し，GPU 側で一括展開するための軽量 Dataset．"""

    def __init__(
        self,
        moves: np.ndarray,
        num_moves: np.ndarray,
        y: np.ndarray,
        seq_len: int = 128,
        start_plies: np.ndarray | int = 1,
        end_plies: np.ndarray | int | None = None,
    ) -> None:
        self.moves = torch.from_numpy(moves.astype(np.int64, copy=False))
        self.num_moves = torch.from_numpy(num_moves.astype(np.int64, copy=False))
        self.y = torch.from_numpy(y.astype(np.float32, copy=False))
        self.seq_len = seq_len
        n = len(y)
        if isinstance(start_plies, int):
            self.start_plies = torch.full((n,), start_ply_val := start_plies, dtype=torch.int64)
            del start_ply_val
        else:
            self.start_plies = torch.from_numpy(start_plies.astype(np.int64, copy=False))

        if end_plies is None:
            self.end_plies = self.start_plies + seq_len - 1
        elif isinstance(end_plies, int):
            self.end_plies = torch.full((n,), end_plies, dtype=torch.int64)
        else:
            self.end_plies = torch.from_numpy(end_plies.astype(np.int64, copy=False))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.moves[idx],
            self.num_moves[idx],
            self.start_plies[idx],
            self.end_plies[idx],
            self.y[idx],
        )


_GPU_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _get_gpu_constants(device: torch.device) -> dict[str, torch.Tensor]:
    if device not in _GPU_CACHE:
        _GPU_CACHE[device] = {
            "base_state": torch.from_numpy(_BASE_STATE).to(device=device),
            "base_board": torch.from_numpy(_BASE_BOARD.astype(np.int64)).to(device=device),
            "hand_offsets": torch.tensor(HAND_OFFSETS, dtype=torch.int64, device=device),
            "unpromote": torch.tensor(UNPROMOTE_TO_HAND, dtype=torch.int64, device=device),
        }
    return _GPU_CACHE[device]


@torch.no_grad()
def render_batch_on_gpu(
    moves_batch: torch.Tensor,
    num_moves_batch: torch.Tensor,
    start_plies: torch.Tensor,
    end_plies: torch.Tensor,
    seq_len: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """同期バリア（nonzero/any）を一切発生させずデバイス上で一括展開し (B, seq_len, 105, 9, 9) を返す．"""
    device = moves_batch.device
    consts = _get_gpu_constants(device)
    bs = moves_batch.size(0)

    effective_end = torch.minimum(
        torch.minimum(num_moves_batch, end_plies),
        start_plies + seq_len - 1,
    )
    effective_end = torch.clamp(effective_end, max=moves_batch.size(1))
    valid_game = num_moves_batch >= start_plies
    effective_end = torch.where(valid_game, effective_end, torch.zeros_like(effective_end))

    # 末尾 +1 は無効サンプルの書き込み捨て場 (Trash slot)
    out = torch.zeros((bs, seq_len + 1, 105, 9, 9), dtype=dtype, device=device)
    max_steps = int(effective_end.max().item()) if bs > 0 else 0
    if max_steps <= 0:
        return out[:, :seq_len]

    # ch=105 を書き込み捨て場 (Trash channel) として確保
    state = torch.zeros((bs, 106, 9, 9), dtype=dtype, device=device)
    state[:, :105] = consts["base_state"].to(dtype=dtype).unsqueeze(0)
    board = consts["base_board"].unsqueeze(0).expand(bs, 81).clone()
    hands = torch.zeros((bs, 2, 7), dtype=torch.int64, device=device)
    hand_offsets_t = consts["hand_offsets"]
    unpromote_t = consts["unpromote"]
    b_all = torch.arange(bs, device=device)

    for step_idx in range(max_steps):
        active = step_idx < effective_end
        m = moves_batch[:, step_idx]
        f_sq = m[:, 0]
        t_sq = m[:, 1]
        pid = m[:, 2]
        turn = m[:, 3]

        drop_active = active & (f_sq == -1)
        move_active = active & (f_sq >= 0)
        mt_safe = torch.where(active, t_sq, 0)
        tr = mt_safe // 9
        tc = mt_safe % 9

        # 1. 駒打ち処理
        dpid_safe = torch.where(drop_active, pid, 0)
        dturn_safe = torch.where(drop_active, turn, 0)
        cnt_drop = hands[b_all, dturn_safe, dpid_safe] - 1
        hands[b_all, dturn_safe, dpid_safe] = torch.where(
            drop_active, cnt_drop, hands[b_all, dturn_safe, dpid_safe]
        )
        ch_drop = torch.where(
            drop_active,
            dturn_safe * 52 + 14 + hand_offsets_t[dpid_safe] + cnt_drop.clamp(min=0),
            105,
        )
        state[b_all, ch_drop] = 0

        # 2. 盤上移動・駒取り処理
        mf_safe = torch.where(move_active, f_sq, 0)
        old_val = board[b_all, mf_safe]
        old_pid = (old_val % 14).clamp(min=0)
        mfr = mf_safe // 9
        mfc = mf_safe % 9
        ch_rm = torch.where(move_active, turn * 52 + old_pid, 105)
        state[b_all, ch_rm, mfr, mfc] = 0
        board[b_all, mf_safe] = torch.where(move_active, -1, board[b_all, mf_safe])

        dst_val = board[b_all, mt_safe]
        cap_active = move_active & (dst_val >= 0)
        cap_pid = torch.where(cap_active, dst_val % 14, 0).clamp(0, 13)
        ch_cap = torch.where(cap_active, (1 - turn) * 52 + cap_pid, 105)
        state[b_all, ch_cap, tr, tc] = 0

        base_pid = unpromote_t[cap_pid].clamp(0, 6)
        cnt_cap = hands[b_all, turn, base_pid]
        raw_hadd = (turn * 52 + 14 + hand_offsets_t[base_pid] + cnt_cap).clamp(0, 104)
        ch_hadd = torch.where(cap_active, raw_hadd, 105)
        state[b_all, ch_hadd] = 1
        hands[b_all, turn, base_pid] = hands[b_all, turn, base_pid] + cap_active.long()

        # 3. 移動先配置と手番チャネル更新
        ch_dst = torch.where(active, turn * 52 + pid, 105)
        state[b_all, ch_dst, tr, tc] = 1
        board[b_all, mt_safe] = torch.where(active, turn * 14 + pid, board[b_all, mt_safe])
        state[:, 104] = torch.where(
            active.view(-1, 1, 1),
            (1 - turn).to(dtype).view(-1, 1, 1),
            state[:, 104],
        )

        # 4. 出力コピー
        ply = step_idx + 1
        out_mask = active & (ply >= start_plies)
        t_pos = torch.where(out_mask, ply - start_plies, seq_len)
        out[b_all, t_pos] = state[:, :105]

    return out[:, :seq_len]


class ShogiBoardDataset(Dataset):
    """コンパクトな CSA 指し手配列からオンザフライで (T, 105, 9, 9) テンソルを供給する Dataset．"""

    def __init__(
        self,
        moves: np.ndarray,
        num_moves: np.ndarray,
        y: np.ndarray,
        seq_len: int = 128,
        start_plies: np.ndarray | int = 1,
        end_plies: np.ndarray | int | None = None,
    ) -> None:
        self.moves = moves
        self.num_moves = num_moves
        self.y = y
        self.seq_len = seq_len
        n = len(y)
        if isinstance(start_plies, int):
            self.start_plies = np.full(n, start_plies, dtype=np.int32)
        else:
            self.start_plies = start_plies.astype(np.int32, copy=False)
        if end_plies is None:
            self.end_plies = self.start_plies + seq_len - 1
        elif isinstance(end_plies, int):
            self.end_plies = np.full(n, end_plies, dtype=np.int32)
        else:
            self.end_plies = end_plies.astype(np.int32, copy=False)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sp = int(self.start_plies[idx])
        ep = int(self.end_plies[idx])
        # 各サンプルの有効範囲を min(num_moves, ep) に制限し，さらに seq_len 以内に収める
        effective_n = min(int(self.num_moves[idx]), ep, sp + self.seq_len - 1)
        arr = render_game_tensor(
            self.moves[idx],
            num_moves=effective_n,
            start_ply=sp,
            seq_len=self.seq_len,
        )
        return torch.from_numpy(arr), torch.tensor(int(self.y[idx]), dtype=torch.float32)


def load_shogi_splits(npz_path: str | Path) -> dict[str, np.ndarray]:
    """shogi_dataset.npz を読み込み，Train / Test に分割して返す．"""
    data = np.load(npz_path)
    moves = data["moves"]
    num_moves = data["num_moves"]
    y = data["y"]
    is_test = data["is_test"]

    train_mask = ~is_test
    test_mask = is_test
    return {
        "moves_train": moves[train_mask],
        "num_moves_train": num_moves[train_mask],
        "y_train": y[train_mask],
        "moves_test": moves[test_mask],
        "num_moves_test": num_moves[test_mask],
        "y_test": y[test_mask],
        "train_mask": train_mask,
        "test_mask": test_mask,
    }


def create_shogi_dataloaders(
    splits: dict[str, np.ndarray],
    seq_len: int = 128,
    batch_size: int = 64,
    start_plies_train: np.ndarray | int = 1,
    end_plies_train: np.ndarray | int | None = None,
    start_plies_test: np.ndarray | int = 1,
    end_plies_test: np.ndarray | int | None = None,
    num_workers: int = 6,
) -> tuple[DataLoader, DataLoader]:
    """論文設定（batch_size=64）に基づく並列オンザフライ展開用 DataLoader を生成する．"""
    train_ds = ShogiBoardDataset(
        splits["moves_train"],
        splits["num_moves_train"],
        splits["y_train"],
        seq_len=seq_len,
        start_plies=start_plies_train,
        end_plies=end_plies_train,
    )
    test_ds = ShogiBoardDataset(
        splits["moves_test"],
        splits["num_moves_test"],
        splits["y_test"],
        seq_len=seq_len,
        start_plies=start_plies_test,
        end_plies=end_plies_test,
    )
    pin = torch.cuda.is_available()
    pw = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=pw,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=pw,
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate_shogi_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    seq_len: int = 128,
    use_amp: bool = True,
) -> dict[str, Any]:
    """テストローダで損失・正解率・F1・ROC-AUC・予測確率を算出する．"""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    amp_enabled = use_amp and device.type == "cuda"
    tensor_dtype = torch.bfloat16 if amp_enabled else torch.float32

    for x, targets in loader:
        x = x.to(device, non_blocking=True).to(dtype=tensor_dtype)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(x).squeeze(-1)
            loss = criterion(logits.float(), targets)
        probs = torch.sigmoid(logits.float())

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets).astype(np.int64)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else 0.5
    cm = confusion_matrix(y_true, y_pred)

    return {
        "loss": avg_loss,
        "acc": acc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": auc,
        "cm": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def train_and_evaluate_shogi(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 1e-3,
    use_amp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """論文設定（BCE, Adam lr=1e-3, 10 epochs）で学習し，履歴と最終評価結果を返す．"""
    set_seed(seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    amp_enabled = use_amp and device.type == "cuda"
    tensor_dtype = torch.bfloat16 if amp_enabled else torch.float32
    seq_len = int(getattr(train_loader.dataset, "seq_len", 128))

    history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    pbar = tqdm(range(1, epochs + 1), desc=f"[{model_name}]", leave=True)
    for epoch in pbar:
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x, targets in train_loader:
            x = x.to(device, non_blocking=True).to(dtype=tensor_dtype)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(x).squeeze(-1)
                loss = criterion(logits.float(), targets)

            loss.backward()
            optimizer.step()

            bs = targets.size(0)
            running_loss += loss.item() * bs
            preds = (logits.detach() >= 0.0).float()
            running_correct += int((preds == targets).sum().item())
            running_total += bs

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        test_res = evaluate_shogi_model(
            model, test_loader, criterion, device, seq_len=seq_len, use_amp=use_amp
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_res["loss"],
                "test_acc": test_res["acc"],
                "test_f1": test_res["f1"],
                "test_auc": test_res["roc_auc"],
            }
        )
        pbar.set_postfix(
            train_acc=f"{train_acc:.4f}",
            test_loss=f"{test_res['loss']:.4f}",
            test_acc=f"{test_res['acc']:.4f}",
        )

    elapsed_sec = time.perf_counter() - start_time
    final_eval = evaluate_shogi_model(
        model, test_loader, criterion, device, seq_len=seq_len, use_amp=use_amp
    )
    hist_df = pd.DataFrame(history)
    best_loss_row = hist_df.loc[hist_df["test_loss"].idxmin()]

    return {
        "model_name": model_name,
        "num_params": sum(p.numel() for p in model.parameters()),
        "history": hist_df,
        "final_train_loss": float(hist_df["train_loss"].iloc[-1]),
        "final_train_acc": float(hist_df["train_acc"].iloc[-1]),
        "test_loss": float(final_eval["loss"]),
        "test_acc": float(final_eval["acc"]),
        "best_test_acc": float(hist_df["test_acc"].max()),
        "min_test_loss": float(hist_df["test_loss"].min()),
        "best_loss_epoch": int(best_loss_row["epoch"]),
        "acc_at_min_loss": float(best_loss_row["test_acc"]),
        "precision": final_eval["precision"],
        "recall": final_eval["recall"],
        "f1": final_eval["f1"],
        "roc_auc": final_eval["roc_auc"],
        "confusion_matrix": final_eval["cm"],
        "y_true": final_eval["y_true"],
        "y_pred": final_eval["y_pred"],
        "y_prob": final_eval["y_prob"],
        "elapsed_sec": elapsed_sec,
    }


def summarize_shogi_results(results: list[dict[str, Any]]) -> pd.DataFrame:
    """将棋分類実験の結果をまとめた DataFrame を生成する．"""
    rows = []
    for res in results:
        hist_df = res.get("history")
        min_loss = float(res["min_test_loss"]) if "min_test_loss" in res else float("nan")
        if "best_loss_epoch" in res and "acc_at_min_loss" in res:
            best_loss_ep = int(res["best_loss_epoch"])
            acc_at_min_loss = float(res["acc_at_min_loss"]) * 100.0
        elif hist_df is not None and len(hist_df) > 0:
            row_min = hist_df.loc[hist_df["test_loss"].idxmin()]
            best_loss_ep = int(row_min["epoch"])
            acc_at_min_loss = float(row_min["test_acc"]) * 100.0
            min_loss = float(row_min["test_loss"])
        else:
            best_loss_ep = 0
            acc_at_min_loss = float("nan")

        rows.append(
            {
                "Model": res["model_name"],
                "Params": res["num_params"],
                "Train Loss": res["final_train_loss"],
                "Train Acc (%)": res["final_train_acc"] * 100.0,
                "Test Loss": res["test_loss"],
                "Test Acc (%)": res["test_acc"] * 100.0,
                "Best Test Acc (%)": res["best_test_acc"] * 100.0,
                "Min Test Loss": min_loss,
                "Best Loss Epoch": best_loss_ep,
                "Acc at Min Loss (%)": acc_at_min_loss,
                "Precision (%)": res["precision"] * 100.0,
                "Recall (%)": res["recall"] * 100.0,
                "F1 (%)": res["f1"] * 100.0,
                "ROC-AUC": res["roc_auc"],
                "Time (s)": res["elapsed_sec"],
            }
        )
    return pd.DataFrame(rows)


def plot_ex003_curves(results: list[dict[str, Any]], save_path: str | Path) -> None:
    """従来手法と提案手法のエポック別 Loss / Accuracy 推移を描画する．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for res in results:
        df = res["history"]
        axes[0].plot(df["epoch"], df["test_loss"], marker="o", linewidth=2, label=f"{res['model_name']} (Test)")
        axes[0].plot(df["epoch"], df["train_loss"], linestyle="--", alpha=0.65, label=f"{res['model_name']} (Train)")
        axes[1].plot(df["epoch"], df["test_acc"] * 100.0, marker="o", linewidth=2, label=f"{res['model_name']} (Test)")
        axes[1].plot(df["epoch"], df["train_acc"] * 100.0, linestyle="--", alpha=0.65, label=f"{res['model_name']} (Train)")

    axes[0].set_title("ex003: 損失 (BCE Loss) の推移")
    axes[0].set_xlabel("エポック (Epoch)")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8)

    axes[1].set_title("ex003: 正解率 (Accuracy) の推移")
    axes[1].set_xlabel("エポック (Epoch)")
    axes[1].set_ylabel("正解率 (%)")
    axes[1].set_ylim(50, 102)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ex003_dataset_ablation(ablation_df: pd.DataFrame, save_path: str | Path) -> None:
    """データセット規模・分割方式ごとの Test Accuracy / Test Loss を原論文報告値と並べて可視化する．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    conds = list(dict.fromkeys(ablation_df["Condition"].tolist()))
    models = ["従来手法 (3DCNN)", "提案手法 (2DCNN+LSTM)"]
    x = np.arange(len(conds))
    width = 0.36
    colors = {"従来手法 (3DCNN)": "#4C72B0", "提案手法 (2DCNN+LSTM)": "#DD8452"}

    # 左図: Test Accuracy (棒: Final Epoch, マーカー: Min Test Loss 時点)
    for m_idx, m_name in enumerate(models):
        sub = ablation_df[ablation_df["Model"] == m_name].set_index("Condition").reindex(conds)
        offset = (m_idx - 0.5) * width
        bars = axes[0].bar(
            x + offset,
            sub["Final Test Acc (%)"],
            width=width,
            color=colors[m_name],
            alpha=0.88,
            label=f"{m_name} (Final Ep10)",
        )
        axes[0].scatter(
            x + offset,
            sub["Acc at Min Loss (%)"],
            color="black",
            marker="D",
            s=36,
            zorder=5,
            label="最小 Loss エポック時点" if m_idx == 0 else None,
        )
        axes[0].bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)

    axes[0].axhline(93.19, color="#4C72B0", linestyle="--", linewidth=1.4, label="原論文 3DCNN (93.19%)")
    axes[0].axhline(94.39, color="#DD8452", linestyle="--", linewidth=1.4, label="原論文 2DCNN+LSTM (94.39%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conds, fontsize=8.5)
    axes[0].set_ylim(84, 98)
    axes[0].set_title("データセット規模・分割方式別のテスト正解率比較")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # 右図: Test Loss (棒: Min Test Loss, マーカー: Final Epoch)
    for m_idx, m_name in enumerate(models):
        sub = ablation_df[ablation_df["Model"] == m_name].set_index("Condition").reindex(conds)
        offset = (m_idx - 0.5) * width
        bars = axes[1].bar(
            x + offset,
            sub["Min Test Loss"],
            width=width,
            color=colors[m_name],
            alpha=0.88,
            label=f"{m_name} (Min Loss)",
        )
        axes[1].scatter(
            x + offset,
            sub["Final Test Loss"],
            color="crimson",
            marker="X",
            s=46,
            zorder=5,
            label="Final Ep10 損失" if m_idx == 0 else None,
        )
        axes[1].bar_label(bars, fmt="%.4f", padding=3, fontsize=8)

    axes[1].axhline(0.1802, color="#4C72B0", linestyle="--", linewidth=1.4, label="原論文 3DCNN (0.1802)")
    axes[1].axhline(0.1532, color="#DD8452", linestyle="--", linewidth=1.4, label="原論文 2DCNN+LSTM (0.1532)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conds, fontsize=8.5)
    axes[1].set_ylim(0.0, max(0.42, float(ablation_df["Final Test Loss"].max()) * 1.15))
    axes[1].set_title("データセット規模・分割方式別のテスト損失比較")
    axes[1].set_ylabel("Test BCE Loss (低いほど良好)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ex003_comparison_and_roc(results: list[dict[str, Any]], save_path: str | Path) -> None:
    """論文値との比較棒グラフおよび ROC 曲線を描画する．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 論文報告値との比較
    comp_rows = [
        {"手法": "従来手法 (3DCNN)", "出典": "原論文 (表1)", "Test Accuracy (%)": 93.19, "Test Loss": 0.1802},
        {"手法": "提案手法 (2DCNN+LSTM)", "出典": "原論文 (表1)", "Test Accuracy (%)": 94.39, "Test Loss": 0.1532},
    ]
    for res in results:
        comp_rows.append(
            {
                "手法": res["model_name"],
                "出典": "本再現実験 (ex003)",
                "Test Accuracy (%)": res["test_acc"] * 100.0,
                "Test Loss": res["test_loss"],
            }
        )
    cdf = pd.DataFrame(comp_rows)

    sns.barplot(data=cdf, x="手法", y="Test Accuracy (%)", hue="出典", ax=axes[0], palette="Set2")
    axes[0].set_title("原論文報告値と再現実験のテスト正解率比較")
    axes[0].set_ylim(80, 100)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.2f%%", padding=3, fontsize=9)

    for res in results:
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        axes[1].plot(fpr, tpr, linewidth=2, label=f"{res['model_name']} (AUC={res['roc_auc']:.4f})")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].set_title("ex003: テストデータ ROC 曲線")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ex003_dataset_ablation(ablation_df: pd.DataFrame, save_path: str | Path) -> None:
    """データセット規模・分割方式ごとの Test Accuracy / Test Loss を原論文報告値と並べて可視化する．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    conds = list(dict.fromkeys(ablation_df["Condition"].tolist()))
    models = ["従来手法 (3DCNN)", "提案手法 (2DCNN+LSTM)"]
    x = np.arange(len(conds))
    width = 0.36
    colors = {"従来手法 (3DCNN)": "#4C72B0", "提案手法 (2DCNN+LSTM)": "#DD8452"}

    # 左図: Test Accuracy (棒: Final Epoch, マーカー: Min Test Loss 時点)
    for m_idx, m_name in enumerate(models):
        sub = ablation_df[ablation_df["Model"] == m_name].set_index("Condition").reindex(conds)
        offset = (m_idx - 0.5) * width
        bars = axes[0].bar(
            x + offset,
            sub["Final Test Acc (%)"],
            width=width,
            color=colors[m_name],
            alpha=0.88,
            label=f"{m_name} (Final Ep10)",
        )
        axes[0].scatter(
            x + offset,
            sub["Acc at Min Loss (%)"],
            color="black",
            marker="D",
            s=36,
            zorder=5,
            label="最小 Loss エポック時点" if m_idx == 0 else None,
        )
        axes[0].bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)

    axes[0].axhline(93.19, color="#4C72B0", linestyle="--", linewidth=1.4, label="原論文 3DCNN (93.19%)")
    axes[0].axhline(94.39, color="#DD8452", linestyle="--", linewidth=1.4, label="原論文 2DCNN+LSTM (94.39%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conds, fontsize=8.5)
    axes[0].set_ylim(84, 98)
    axes[0].set_title("データセット規模・分割方式別のテスト正解率比較")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # 右図: Test Loss (棒: Min Test Loss, マーカー: Final Epoch)
    for m_idx, m_name in enumerate(models):
        sub = ablation_df[ablation_df["Model"] == m_name].set_index("Condition").reindex(conds)
        offset = (m_idx - 0.5) * width
        bars = axes[1].bar(
            x + offset,
            sub["Min Test Loss"],
            width=width,
            color=colors[m_name],
            alpha=0.88,
            label=f"{m_name} (Min Loss)",
        )
        axes[1].scatter(
            x + offset,
            sub["Final Test Loss"],
            color="crimson",
            marker="X",
            s=46,
            zorder=5,
            label="Final Ep10 損失" if m_idx == 0 else None,
        )
        axes[1].bar_label(bars, fmt="%.4f", padding=3, fontsize=8)

    axes[1].axhline(0.1802, color="#4C72B0", linestyle="--", linewidth=1.4, label="原論文 3DCNN (0.1802)")
    axes[1].axhline(0.1532, color="#DD8452", linestyle="--", linewidth=1.4, label="原論文 2DCNN+LSTM (0.1532)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conds, fontsize=8.5)
    axes[1].set_ylim(0.0, max(0.42, float(ablation_df["Final Test Loss"].max()) * 1.15))
    axes[1].set_title("データセット規模・分割方式別のテスト損失比較")
    axes[1].set_ylabel("Test BCE Loss (低いほど良好)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_shogi_confusion_matrices(results: list[dict[str, Any]], save_path: str | Path) -> None:
    """テストデータに対する混同行列を並べて可視化する．"""
    configure_japanese_font()
    n = len(results)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for idx, res in enumerate(results):
        ax = axes_flat[idx]
        sns.heatmap(
            res["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=SHOGI_CLASS_NAMES,
            yticklabels=SHOGI_CLASS_NAMES,
            ax=ax,
            cbar=False,
        )
        ax.set_title(f"{res['model_name']}\n(Acc: {res['test_acc']*100:.2f}%, Loss: {res['test_loss']:.4f})")
        ax.set_xlabel("予測 (Predicted)")
        ax.set_ylabel("正解 (True)")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ex003_dataset_ablation(ablation_df: pd.DataFrame, save_path: str | Path) -> None:
    """データセット規模・分割方式ごとの Test Accuracy / Test Loss を原論文報告値と並べて可視化する．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    conds = list(dict.fromkeys(ablation_df["Condition"].tolist()))
    models = ["従来手法 (3DCNN)", "提案手法 (2DCNN+LSTM)"]
    x = np.arange(len(conds))
    width = 0.36
    colors = {"従来手法 (3DCNN)": "#4C72B0", "提案手法 (2DCNN+LSTM)": "#DD8452"}

    # 左図: Test Accuracy (棒: Final Epoch, マーカー: Min Test Loss 時点)
    for m_idx, m_name in enumerate(models):
        sub = ablation_df[ablation_df["Model"] == m_name].set_index("Condition").reindex(conds)
        offset = (m_idx - 0.5) * width
        bars = axes[0].bar(
            x + offset,
            sub["Final Test Acc (%)"],
            width=width,
            color=colors[m_name],
            alpha=0.88,
            label=f"{m_name} (Final Ep10)",
        )
        axes[0].scatter(
            x + offset,
            sub["Acc at Min Loss (%)"],
            color="black",
            marker="D",
            s=36,
            zorder=5,
            label="最小 Loss エポック時点" if m_idx == 0 else None,
        )
        axes[0].bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)

    axes[0].axhline(93.19, color="#4C72B0", linestyle="--", linewidth=1.4, label="原論文 3DCNN (93.19%)")
    axes[0].axhline(94.39, color="#DD8452", linestyle="--", linewidth=1.4, label="原論文 2DCNN+LSTM (94.39%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conds, fontsize=8.5)
    axes[0].set_ylim(84, 98)
    axes[0].set_title("データセット規模・分割方式別のテスト正解率比較")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # 右図: Test Loss (棒: Min Test Loss, マーカー: Final Epoch)
    for m_idx, m_name in enumerate(models):
        sub = ablation_df[ablation_df["Model"] == m_name].set_index("Condition").reindex(conds)
        offset = (m_idx - 0.5) * width
        bars = axes[1].bar(
            x + offset,
            sub["Min Test Loss"],
            width=width,
            color=colors[m_name],
            alpha=0.88,
            label=f"{m_name} (Min Loss)",
        )
        axes[1].scatter(
            x + offset,
            sub["Final Test Loss"],
            color="crimson",
            marker="X",
            s=46,
            zorder=5,
            label="Final Ep10 損失" if m_idx == 0 else None,
        )
        axes[1].bar_label(bars, fmt="%.4f", padding=3, fontsize=8)

    axes[1].axhline(0.1802, color="#4C72B0", linestyle="--", linewidth=1.4, label="原論文 3DCNN (0.1802)")
    axes[1].axhline(0.1532, color="#DD8452", linestyle="--", linewidth=1.4, label="原論文 2DCNN+LSTM (0.1532)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conds, fontsize=8.5)
    axes[1].set_ylim(0.0, max(0.42, float(ablation_df["Final Test Loss"].max()) * 1.15))
    axes[1].set_title("データセット規模・分割方式別のテスト損失比較")
    axes[1].set_ylabel("Test BCE Loss (低いほど良好)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
