"""局面フェーズ分割実験（ex004）用の盤面進行度推定・動的境界抽出・評価・可視化ユーティリティ．"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from ex001.utils import configure_japanese_font
from ex003.utils import (
    UNPROMOTE_TO_HAND,
    build_initial_tensor_and_board,
    evaluate_shogi_model,
    load_shogi_splits,
    plot_shogi_confusion_matrices,
    summarize_shogi_results,
    train_and_evaluate_shogi,
)


PROGRESS_FEATURE_NAMES = [
    "先手持ち駒数",
    "後手持ち駒数",
    "持ち駒の大駒数 (飛・角)",
    "持ち駒の金銀数",
    "盤上の成駒数",
    "敵陣3段目内侵入駒数",
    "先手玉周囲5x5内の後手駒数",
    "後手玉周囲5x5内の先手駒数",
    "両玉の初期位置からの移動距離",
    "初期マスから移動した駒割合",
]

_INIT_STATE, _INIT_BOARD = build_initial_tensor_and_board()


def extract_progress_features_for_game(
    moves: np.ndarray,
    num_moves: int,
    sample_stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """1局の指し手配列から各手 t の 10次元盤面構造特徴量と相対手数 (t / L) を抽出する．"""
    n_plies = min(int(num_moves), len(moves))
    if n_plies <= 0:
        return np.zeros((0, 10), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    board = _INIT_BOARD.copy()
    hands = [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]]
    king_sq = [8 * 9 + 4, 0 * 9 + 4]  # 先手玉 5九 (8,4), 後手玉 5一 (0,4)

    feats: list[list[float]] = []
    targets: list[float] = []

    for step_idx in range(n_plies):
        f_sq = int(moves[step_idx, 0])
        t_sq = int(moves[step_idx, 1])
        pid = int(moves[step_idx, 2])
        turn = int(moves[step_idx, 3])

        if f_sq == -1:
            hands[turn][pid] -= 1
        else:
            board[f_sq] = -1
            dst_val = int(board[t_sq])
            if dst_val >= 0:
                cap_pid = dst_val % 14
                hands[turn][UNPROMOTE_TO_HAND[cap_pid]] += 1
        board[t_sq] = turn * 14 + pid
        if pid == 7:
            king_sq[turn] = t_sq

        ply = step_idx + 1
        if (ply % sample_stride == 0) or (ply == n_plies):
            s_hand = sum(hands[0])
            g_hand = sum(hands[1])
            major_hand = hands[0][5] + hands[0][6] + hands[1][5] + hands[1][6]
            gold_silver_hand = hands[0][3] + hands[0][4] + hands[1][3] + hands[1][4]

            promoted_cnt = 0
            invade_cnt = 0
            same_init_cnt = 0

            # 盤上走査
            occupied_idx = np.flatnonzero(board >= 0)
            for sq in occupied_idx:
                val = int(board[sq])
                p = val % 14
                side = val // 14
                row = sq // 9
                if p >= 8:
                    promoted_cnt += 1
                if (side == 0 and row <= 2) or (side == 1 and row >= 6):
                    invade_cnt += 1
                if val == _INIT_BOARD[sq]:
                    same_init_cnt += 1

            # 玉周囲 5x5 内の敵駒数
            s_kr, s_kc = divmod(king_sq[0], 9)
            g_kr, g_kc = divmod(king_sq[1], 9)
            s_threat = 0
            g_threat = 0
            for sq in occupied_idx:
                val = int(board[sq])
                side = val // 14
                r, c = divmod(int(sq), 9)
                if side == 1 and abs(r - s_kr) <= 2 and abs(c - s_kc) <= 2:
                    s_threat += 1
                elif side == 0 and abs(r - g_kr) <= 2 and abs(c - g_kc) <= 2:
                    g_threat += 1

            king_dist = (abs(s_kr - 8) + abs(s_kc - 4)) + (abs(g_kr - 0) + abs(g_kc - 4))
            moved_ratio = (40.0 - float(same_init_cnt)) / 40.0

            feats.append(
                [
                    s_hand / 20.0,
                    g_hand / 20.0,
                    major_hand / 4.0,
                    gold_silver_hand / 8.0,
                    promoted_cnt / 16.0,
                    invade_cnt / 20.0,
                    s_threat / 10.0,
                    g_threat / 10.0,
                    king_dist / 10.0,
                    moved_ratio,
                ]
            )
            targets.append(float(ply) / float(n_plies))

    return np.array(feats, dtype=np.float32), np.array(targets, dtype=np.float32)


def fit_progress_estimator(
    moves_train: np.ndarray,
    num_moves_train: np.ndarray,
    max_train_games: int = 4000,
    seed: int = 42,
) -> tuple[StandardScaler, Ridge, dict[str, float]]:
    """訓練データの盤面特徴量のみを用いて進行度推定モデル（Ridge回帰）を学習する．"""
    rng = np.random.default_rng(seed)
    n_tr = len(num_moves_train)
    idx_sub = rng.choice(n_tr, size=min(max_train_games, n_tr), replace=False)

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    for idx in tqdm(idx_sub, desc="進行度モデル用特徴量抽出 (Train)", unit="game"):
        fx, fy = extract_progress_features_for_game(moves_train[idx], int(num_moves_train[idx]), sample_stride=2)
        if len(fx) > 0:
            all_x.append(fx)
            all_y.append(fy)

    x_mat = np.vstack(all_x)
    y_vec = np.concatenate(all_y)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_mat)
    model = Ridge(alpha=10.0, random_state=seed)
    model.fit(x_scaled, y_vec)

    preds = np.clip(model.predict(x_scaled), 0.0, 1.0)
    metrics = {
        "r2": float(r2_score(y_vec, preds)),
        "mae": float(mean_absolute_error(y_vec, preds)),
        "num_positions": int(len(y_vec)),
    }
    return scaler, model, metrics


def compute_dynamic_phase_ranges(
    moves: np.ndarray,
    num_moves: np.ndarray,
    scaler: StandardScaler,
    model: Ridge,
    max_window_len: int = 60,
    desc: str = "動的フェーズ境界算出",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """学習済み進行度推定モデルにより各対局の序盤・中盤・終盤の [start_ply, end_ply] を決定する．"""
    n = len(num_moves)
    ranges = {
        "opening": (np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.int32)),
        "middlegame": (np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.int32)),
        "endgame": (np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.int32)),
        "t_mid": np.zeros(n, dtype=np.int32),
        "t_end": np.zeros(n, dtype=np.int32),
    }

    for i in tqdm(range(n), desc=desc, unit="game"):
        total_l = min(int(num_moves[i]), len(moves[i]))
        if total_l < 3:
            ranges["opening"][0][i], ranges["opening"][1][i] = 1, max(1, total_l)
            ranges["middlegame"][0][i], ranges["middlegame"][1][i] = total_l + 1, total_l
            ranges["endgame"][0][i], ranges["endgame"][1][i] = total_l + 1, total_l
            ranges["t_mid"][i] = total_l
            ranges["t_end"][i] = total_l
            continue

        fx, _ = extract_progress_features_for_game(moves[i], total_l, sample_stride=1)
        p_hat = np.clip(model.predict(scaler.transform(fx)), 0.0, 1.0)
        p_mono = np.maximum.accumulate(p_hat)

        # 最初に 1/3, 2/3 を超える手数（1-indexed）を境界とする
        mid_cands = np.flatnonzero(p_mono >= (1.0 / 3.0))
        t_mid = int(mid_cands[0]) + 1 if len(mid_cands) > 0 else max(2, total_l // 3 + 1)
        t_mid = max(2, min(t_mid, total_l - 1))

        end_cands = np.flatnonzero(p_mono >= (2.0 / 3.0))
        t_end = int(end_cands[0]) + 1 if len(end_cands) > 0 else max(t_mid + 1, (2 * total_l) // 3 + 1)
        t_end = max(t_mid + 1, min(t_end, total_l))

        ranges["t_mid"][i] = t_mid
        ranges["t_end"][i] = t_end

        # 各フェーズを最大 max_window_len (60手) で切り出す
        ranges["opening"][0][i] = 1
        ranges["opening"][1][i] = min(t_mid - 1, max_window_len)

        ranges["middlegame"][0][i] = t_mid
        ranges["middlegame"][1][i] = min(t_end - 1, t_mid + max_window_len - 1)

        ranges["endgame"][0][i] = t_end
        ranges["endgame"][1][i] = min(total_l, t_end + max_window_len - 1)

    return ranges


def compute_non_empty_eval(
    res: dict[str, Any],
    num_moves_test: np.ndarray,
    start_plies_test: np.ndarray | int,
) -> dict[str, float]:
    """当該フェーズの開始手数に達している有効テスト対局（非空データ）のみに絞った精度を算出する．"""
    if isinstance(start_plies_test, int):
        sp = np.full(len(num_moves_test), start_plies_test, dtype=np.int32)
    else:
        sp = start_plies_test

    non_empty_mask = num_moves_test >= sp
    non_empty_ratio = float(non_empty_mask.mean()) * 100.0
    if non_empty_mask.sum() == 0:
        return {"non_empty_ratio": 0.0, "non_empty_acc": 0.0, "non_empty_auc": 0.5}

    yt = res["y_true"][non_empty_mask]
    yp = res["y_pred"][non_empty_mask]
    yprob = res["y_prob"][non_empty_mask]
    acc = float(accuracy_score(yt, yp)) * 100.0
    auc = float(roc_auc_score(yt, yprob)) if len(np.unique(yt)) == 2 else 0.5
    return {
        "non_empty_ratio": non_empty_ratio,
        "non_empty_acc": acc,
        "non_empty_auc": auc,
    }


def plot_progress_model_diagnostics(
    model: Ridge,
    dyn_test: dict[str, Any],
    y_test: np.ndarray,
    save_path: str | Path,
) -> None:
    """進行度モデルの特徴量重みと人間 vs AI の動的境界手数分布を可視化する．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1. Ridge 重み係数
    w_df = pd.DataFrame(
        {"Feature": PROGRESS_FEATURE_NAMES, "Weight": model.coef_}
    ).sort_values("Weight", ascending=False)
    sns.barplot(data=w_df, x="Weight", y="Feature", ax=axes[0], palette="viridis", hue="Feature", legend=False)
    axes[0].axvline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[0].set_title("進行度推定モデル (Ridge回帰) の特徴量重み")
    axes[0].set_xlabel("標準化重み係数")
    axes[0].set_ylabel("")
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.5)

    # 2. 動的境界手数分布 (Human vs AI)
    b_rows = []
    for i in range(len(y_test)):
        grp = "AI (Floodgate)" if y_test[i] == 1 else "Human (プロ棋士)"
        b_rows.append({"対局者": grp, "境界": "序盤→中盤 (t_mid)", "手数": int(dyn_test["t_mid"][i])})
        b_rows.append({"対局者": grp, "境界": "中盤→終盤 (t_end)", "手数": int(dyn_test["t_end"][i])})
    bdf = pd.DataFrame(b_rows)

    sns.boxplot(data=bdf, x="境界", y="手数", hue="対局者", ax=axes[1], palette="Set2", showfliers=False)
    axes[1].set_title("動的進行度モデルによるフェーズ境界手数の分布 (Test)")
    axes[1].set_xlabel("フェーズ遷移境界")
    axes[1].set_ylabel("手数 (プライ)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ex004_phase_comparison(
    comp_df: pd.DataFrame,
    save_path: str | Path,
) -> None:
    """棋譜全体 vs 重複/非重複固定分割 vs 動的進行度分割の Test Accuracy / Loss を比較可視化する．"""
    configure_japanese_font()
    n_rows = len(comp_df)
    fig_h = max(5.8, 0.58 * n_rows + 1.5)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, fig_h), sharey=True)

    sns.barplot(
        data=comp_df,
        x="Test Acc (%)",
        y="Condition",
        hue="Method",
        ax=axes[0],
        palette="Set2",
        dodge=False,
    )
    axes[0].set_title("ex004: 局面フェーズ別 テスト正解率比較")
    axes[0].set_xlabel("テスト正解率 (%)")
    axes[0].set_ylabel("")
    axes[0].set_xlim(50, 100)
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.5)
    if axes[0].get_legend() is not None:
        axes[0].get_legend().remove()
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.2f%%", padding=4, fontsize=8.5)

    sns.barplot(
        data=comp_df,
        x="Test Loss",
        y="Condition",
        hue="Method",
        ax=axes[1],
        palette="Set2",
        dodge=False,
    )
    axes[1].set_title("ex004: 局面フェーズ別 テスト損失比較 (BCE Loss)")
    axes[1].set_xlabel("テスト損失 (低いほど良好)")
    axes[1].set_ylabel("")
    axes[1].set_xlim(0, max(0.76, float(comp_df["Test Loss"].max()) * 1.18))
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.5)
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.4f", padding=4, fontsize=8.5)
    axes[1].legend(title="分割手法", loc="upper right", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ex004_learning_curves(
    results: list[dict[str, Any]],
    save_path: str | Path,
) -> None:
    """ex004 全6フェーズモデルのエポック別 Test Accuracy / Test Loss 推移を描画する．"""
    configure_japanese_font()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for res in results:
        df = res["history"]
        axes[0].plot(df["epoch"], df["test_loss"], marker="o", linewidth=2, label=res["model_name"])
        axes[1].plot(df["epoch"], df["test_acc"] * 100.0, marker="o", linewidth=2, label=res["model_name"])

    axes[0].set_title("ex004: フェーズ別 テスト損失の推移")
    axes[0].set_xlabel("エポック (Epoch)")
    axes[0].set_ylabel("Test BCE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8)

    axes[1].set_title("ex004: フェーズ別 テスト正解率の推移")
    axes[1].set_xlabel("エポック (Epoch)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_ylim(50, 100)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ex004_model_comparison(
    comp_df: pd.DataFrame,
    save_path: str | Path,
) -> None:
    """全10条件（全体＋固定＋非重複固定＋動的）で 2DCNN+LSTM と 3DCNN の精度・非空精度・損失を並列比較する．"""
    configure_japanese_font()
    cond_order = list(dict.fromkeys(comp_df["Condition"].tolist()))
    n_conds = len(cond_order)
    fig_h = max(6.4, 0.62 * n_conds + 1.6)
    fig, axes = plt.subplots(1, 3, figsize=(18.5, fig_h), sharey=True)

    palette = {"提案手法 (2DCNN+LSTM)": "#4C72B0", "従来手法 (3DCNN)": "#DD8452"}
    panels = [
        ("Test Acc (%)", "全体テスト正解率 (%)", (50, 100), "%.2f%%", "lower right"),
        ("Non-Empty Acc (%)", "非空対局のみ正解率 (%)", (50, 100), "%.2f%%", None),
        ("Test Loss", "テスト損失 (BCE Loss, 低いほど良好)", (0, max(0.85, float(comp_df["Test Loss"].max()) * 1.18)), "%.4f", "upper right"),
    ]

    for idx, (col, title, xlim, fmt, legend_loc) in enumerate(panels):
        ax = axes[idx]
        sns.barplot(
            data=comp_df,
            x=col,
            y="Condition",
            order=cond_order,
            hue="Arch",
            hue_order=["提案手法 (2DCNN+LSTM)", "従来手法 (3DCNN)"],
            ax=ax,
            palette=palette,
        )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(col)
        ax.set_ylabel("")
        ax.set_xlim(*xlim)
        ax.grid(True, axis="x", linestyle="--", alpha=0.5)
        for c in ax.containers:
            ax.bar_label(c, fmt=fmt, padding=3, fontsize=7.8)
        if legend_loc is None:
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        else:
            ax.legend(title="モデル", loc=legend_loc, fontsize=8, framealpha=0.92)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
