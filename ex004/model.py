"""フェーズ別比較実験（ex004）用のモデル定義モジュール．

ex003 の提案手法（2DCNN + LSTM: SADM）を可変シーケンス長（序盤・中盤・終盤用の T=60 など）で
再利用できるようにラップ・提供する．
"""

from __future__ import annotations

from ex003.model import ResNetBlock, SADM, SADMEncoder, build_shogi_model

__all__ = ["ResNetBlock", "SADMEncoder", "SADM", "build_shogi_model"]
