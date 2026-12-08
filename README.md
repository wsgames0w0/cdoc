# チェス・将棋におけるニューラルネットワークを用いた不正検出および人間・AI 分類プロジェクト

本プロジェクトは，オンラインチェスのチート検出論文（`ex001`〜`ex002`）および将棋対局者の人間・AI 分類論文と局面フェーズ分析（`ex003`〜`ex004`）を PyTorch（GPU 環境）で再現実装・検証したものである．

- **対象論文 1 (`ex001`–`ex002`)**: Reyhan Patria, Sean Favian, Anggoro Caturdewa, and Derwin Suhartono, *"Cheat Detection on Online Chess Games using Convolutional and Dense Neural Network"*, 2021 4th International Seminar on Research of Information Technology and Intelligent Systems (ISRITI), pp. 389–395, 2021.
- **対象論文 2 (`ex003`–`ex004`)**: 渡部 朔冶, 安藤 慎吾, *「2DCNNとLSTMを用いた将棋対局者の人間とAIの分類手法」*, 2026年 電子情報通信学会ソサイエティ大会, N-1-35, p. 262, 2026.

---

## ディレクトリ構成

```text
.
├─ ex001/                  # 実験1: チェス論文再現実験（4モデル比較）
│  ├─ model.py             # Unanalyzed/Analyzed Dense & 3D CNN のモデル定義
│  ├─ utils.py             # データ分割・学習・評価・可視化関数
│  ├─ ex001.ipynb          # 実験1の実行済みノートブック
│  └─ results_summary.csv  # 実験1の定量評価結果サマリ
├─ ex002/                  # 実験2: チェス過学習抑制・拡張解析特徴量による改善実験
│  ├─ model.py             # BatchNorm・Pool圧縮・1D Temporal CNN 等のモデル定義
│  ├─ utils.py             # Z-score標準化・学習・アブレーション重要度分析関数
│  ├─ ex002.ipynb          # 実験2の実行済みノートブック
│  └─ results_summary.csv  # 実験2の定量評価結果サマリ
├─ ex003/                  # 実験3: 将棋 人間 vs AI 分類論文再現・データ構築要因検証
│  ├─ model.py             # ResNetBlock, SADMEncoder, SADM (2DCNN+LSTM), Shogi3DCNN
│  ├─ utils.py             # 105×9×9 オンザフライ盤面展開・学習・評価・可視化関数
│  ├─ ex003.ipynb          # 実験3の実行済みノートブック
│  ├─ results_summary.csv  # 実験3の基本定量評価結果サマリ
│  └─ dataset_ablation_summary.csv # 原論文再現条件（データ規模×分割方式）検証結果
├─ ex004/                  # 実験4: 将棋 序盤・中盤・終盤分割による分類精度比較実験
│  ├─ model.py             # ex003 SADM の系列長対応ラッパ
│  ├─ utils.py             # 10次元盤面構造特徴量による進行度モデル・動的分割・非空評価関数
│  ├─ ex004.ipynb          # 実験4の実行済みノートブック
│  ├─ results_summary.csv  # 実験4の全フェーズ定量評価結果サマリ
│  └─ non_overlap_results_summary.csv # 非重複固定分割 (1-40/41-80/81-120) 結果
├─ report/                 # レポートおよび実験結果図表
│  ├─ img/                 # 各実験の学習曲線・混同行列・比較図
│  ├─ ex001.md             # 実験1レポート
│  ├─ ex002.md             # 実験2レポート
│  ├─ ex003.md             # 実験3レポート
│  ├─ ex004.md             # 実験4レポート
│  └─ report.md            # プロジェクト総合レポート
├─ requirements.txt        # Python 依存パッケージ一覧
├─ LICENSE                 # MIT License
└─ .gitignore              # Git 除外設定
```

※ `datasets/`, `ref/`, `venv/` 等の大容量データ・参考文献・仮想環境ディレクトリは `.gitignore` により除外されている．

---

## 環境構築と実行手順

1. **仮想環境の作成と依存ライブラリのインストール**（Python 3.10.11 / CUDA 11.8 環境で検証）

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

2. **データセット構築**
   - **チェス (`ex001`–`ex002`)**: Lichess Open Database（2021年8月）・Lichess User バッチ照会 API（`POST /api/users`）・ローカル Stockfish 19 による評価値補完を組み合わせ，5,000 対局の実データセットを構築した（`datasets/prepare_dataset.py`）．
   - **将棋 (`ex003`–`ex004`)**: `datasets/shogidb2.zip`（人間プロ棋士）および `datasets/wdoor2025.7z`（Floodgate AI）から 1:1 で抽出し，段位名寄せ・全 40 駒合法手検証・厳密な **対局者非重複かつ年代層化 8:2 分割** により 21,930 局（Train `17,544` / Test `4,386`）を構築した（`datasets/prepare_shogi_dataset.py`）．

3. **実験ノートブックの実行**
   - `ex001/ex001.ipynb`（チェス論文再現実験）
   - `ex002/ex002.ipynb`（チェス改善実験）
   - `ex003/ex003.ipynb`（将棋論文再現実験）
   - `ex004/ex004.ipynb`（将棋 序盤・中盤・終盤分割実験）

---

## 実験結果サマリ

NVIDIA GeForce RTX 4080 上で各実験を評価した主要結果は以下の通りである．

### チェス不正検出（ex001〜ex002: 5,000 対局）

| 実験 | モデル名 | パラメータ数 | 最終訓練正解率 (%) | 最高検証正解率 (%) | テスト正解率 (%) | Macro F1 (%) | 過学習ギャップ (%pt) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ex001 | Unanalyzed Dense | 36,848,643 | 99.92 | 50.75 | 41.70 | 36.00 | 53.42 |
| ex001 | Unanalyzed CNN | 1,501,347 | 50.11 | 51.00 | 49.80 | 24.31 | 0.61 |
| ex001 | Analyzed Dense | 37,226,755 | 99.67 | 50.50 | 43.50 | 35.94 | 52.67 |
| ex001 | Analyzed CNN | 1,879,459 | 50.06 | 50.00 | 50.00 | 22.22 | 0.06 |
| ex002 | Analyzed-Only MLP | 223,491 | 83.00 | 51.25 | 49.10 | 27.23 | 37.00 |
| ex002 | Temporal ConvNet | **130,051** | 57.19 | **53.75** | 48.50 | **33.16** | **5.19** |
| ex002 | Improved Analyzed Dense | 18,603,459 | 98.67 | 51.75 | 49.60 | 32.58 | 53.67 |
| ex002 | Improved Analyzed CNN | 464,803 | 61.75 | 51.50 | **50.20** | 29.99 | 14.75 |

### 将棋 人間 vs AI 分類・局面フェーズ比較（ex003〜ex004）

| 実験 | 条件 / モデル | パラメータ数 | Test Loss | Test Acc (%) | Best Test Acc (%) | ROC-AUC | 非空のみ Acc (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ex003 | 従来手法 (3DCNN, 21,930局・厳密非重複) | 4,864,897 | 0.3275 | 91.52 | 92.43 | 0.9697 | 91.52 |
| ex003 | 提案手法 (2DCNN+LSTM, 21,930局・厳密非重複) | 11,638,531 | 0.2830 | 90.10 | 91.04 | 0.9640 | 90.10 |
| ex003 | 従来手法 (3DCNN, 39,788局・層化ランダム) | 4,864,897 | 0.2654 | 93.23 | 93.23 | 0.9803 | 93.23 |
| ex003 | **提案手法 (2DCNN+LSTM, 39,788局・層化ランダム)** | 11,638,531 | **0.2113** | **93.84** | **93.84** | **0.9846** | **93.84** |
| ex004 | **固定: 序盤 (1–60手)** | 7,182,083 | 0.2756 | **91.70** | **92.45** | **0.9732** | **91.70** |
| ex004 | 固定: 中盤 (31–90手) | 7,182,083 | 0.4254 | 82.51 | 82.97 | 0.9044 | 81.41 |
| ex004 | 固定: 終盤 (61–120手) | 7,182,083 | 0.4914 | 76.86 | 76.86 | 0.8450 | 73.21 |
| ex004 | **非重複固定: 序盤 (1–40手)** | 5,871,363 | **0.2457** | 91.36 | 91.86 | 0.9701 | 91.36 |
| ex004 | 非重複固定: 中盤 (41–80手) | 5,871,363 | 0.4683 | 80.51 | 80.55 | 0.8887 | 78.39 |
| ex004 | 非重複固定: 終盤 (81–120手) | 5,871,363 | 0.6407 | 63.25 | 63.50 | 0.6963 | 57.69 |
| ex004 | 動的: 序盤 (進行度 < 1/3) | 7,182,083 | 0.2853 | 90.77 | 91.59 | 0.9668 | 90.77 |
| ex004 | **動的: 中盤 (1/3 <= 進行度 < 2/3)** | 7,182,083 | 0.4474 | **82.81** | **83.22** | **0.9095** | **82.81** |
| ex004 | **動的: 終盤 (進行度 >= 2/3)** | 7,182,083 | **0.4585** | **77.86** | **77.86** | **0.8630** | **77.86** |

詳細な分析と考察は各レポートを参照されたい：
- [総合レポート (report/report.md)](report/report.md)
- [実験1レポート (report/ex001.md)](report/ex001.md)
- [実験2レポート (report/ex002.md)](report/ex002.md)
- [実験3レポート (report/ex003.md)](report/ex003.md)
- [実験4レポート (report/ex004.md)](report/ex004.md)

---

## ライセンス

本プロジェクトは [MIT License](LICENSE) の下で公開されている．
