"""確率評価指標（LogLoss・Brier Score・ECE・信頼性曲線・ROC-AUC）計算モジュール。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


@dataclass
class ProbabilityMetrics:
    n_samples: int
    n_races: int
    positive_rate: float
    log_loss: float
    brier_score: float
    ece: float
    roc_auc: float
    reliability_bins: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_races": self.n_races,
            "positive_rate": round(self.positive_rate, 5),
            "log_loss": round(self.log_loss, 5),
            "brier_score": round(self.brier_score, 5),
            "ece": round(self.ece, 5),
            "roc_auc": round(self.roc_auc, 5),
            "reliability_bins": self.reliability_bins,
        }


def compute_ece_and_reliability(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Expected Calibration Error (ECE) とキャリブレーション曲線（信頼性図）用ビン統計を算出する。"""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    n = len(y_t)
    if n == 0:
        return 0.0, []

    # 競馬の勝率・複勝率分布に合わせ、上位に偏りすぎないよう分位点（等頻度）ビンを使用
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_p, quantiles))
    if len(edges) < 2:
        edges = np.array([0.0, 1.0])
    edges[0] = -1e-9
    edges[-1] = 1.0 + 1e-9

    ece = 0.0
    bins: list[dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_p > lo) & (y_p <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        pred_mean = float(y_p[mask].mean())
        obs_rate = float(y_t[mask].mean())
        gap = abs(pred_mean - obs_rate)
        ece += (cnt / n) * gap
        bins.append(
            {
                "bin_index": len(bins),
                "count": cnt,
                "pred_mean": round(pred_mean, 5),
                "actual_rate": round(obs_rate, 5),
                "abs_gap": round(gap, 5),
            }
        )
    return float(ece), bins


def evaluate_probabilities(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    race_ids: np.ndarray | list[str],
    n_bins: int = 10,
) -> ProbabilityMetrics:
    """LogLoss / Brier Score / ECE / ROC-AUC / キャリブレーション曲線を一括算出する。"""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    n_races = int(len(set(race_ids)))

    ll = float(log_loss(y_t, y_p, labels=[0, 1]))
    bs = float(brier_score_loss(y_t, y_p))
    ece, bins = compute_ece_and_reliability(y_t, y_p, n_bins=n_bins)
    auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) == 2 else 0.5

    return ProbabilityMetrics(
        n_samples=int(len(y_t)),
        n_races=n_races,
        positive_rate=float(y_t.mean()) if len(y_t) else 0.0,
        log_loss=ll,
        brier_score=bs,
        ece=ece,
        roc_auc=auc,
        reliability_bins=bins,
    )


def normalize_race_probabilities(
    raw_probs: np.ndarray,
    race_ids: np.ndarray,
    target_sum: float = 1.0,
    cap_prob: float = 0.98,
    jra_place_rule: bool = False,
) -> np.ndarray:
    """レース内確率の合計を物理整合（1着=1.0、3着内=JRA複勝圏規則）へ正規化する。"""
    probs = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    out = np.empty_like(probs)

    # レースIDごとにグルーピングして正規化
    unique_rids, inverse = np.unique(race_ids, return_inverse=True)
    for idx in range(len(unique_rids)):
        mask = inverse == idx
        sub = probs[mask]
        n = len(sub)
        if jra_place_rule and target_sum >= 2.99:
            eff_target = 3.0 if n >= 8 else (2.0 if n >= 5 else 1.0)
        else:
            eff_target = target_sum
        desired = min(eff_target, float(n) * cap_prob)
        s = float(sub.sum())
        if s <= 0:
            scaled = np.full(n, desired / n)
        else:
            scaled = sub * (desired / s)
        # 上限クリップ後に必要なら残余を反復再配分（最大5回）
        for _ in range(5):
            over = scaled > cap_prob
            if not np.any(over):
                break
            excess = float((scaled[over] - cap_prob).sum())
            scaled[over] = cap_prob
            under = ~over
            if not np.any(under):
                break
            under_sum = float(scaled[under].sum())
            if under_sum > 0:
                scaled[under] += excess * (scaled[under] / under_sum)
        out[mask] = np.clip(scaled, 1e-6, cap_prob)
    return out
