"""SHAP値による特徴量寄与度分析モジュール（TreeExplainer：Win / Place 両モデル対応）。"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap


def compute_global_shap_summary(
    model: lgb.Booster,
    df: pd.DataFrame,
    feature_cols: list[str],
    max_samples: int = 2500,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """LightGBMモデルに対するグローバルSHAP重要度・寄与比率・正負相関方向を算出する。"""
    if df.empty:
        return []

    sub = df[feature_cols]
    if len(sub) > max_samples:
        sub = sub.sample(n=max_samples, random_state=random_seed)
    x_mat = sub.to_numpy(dtype=float)

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(x_mat)
    # 2値分類で [neg, pos] のリスト返却になる環境と単一2D配列の両方に対応
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[-1], dtype=float)
    else:
        shap_vals = np.asarray(raw_shap, dtype=float)
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, -1]

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    total_abs = float(np.sum(mean_abs)) or 1.0

    rows: list[dict[str, Any]] = []
    for idx, col in enumerate(feature_cols):
        f_vals = x_mat[:, idx]
        s_vals = shap_vals[:, idx]
        valid_mask = ~np.isnan(f_vals)
        direction = 0.0
        if valid_mask.sum() > 5 and np.std(f_vals[valid_mask]) > 1e-12 and np.std(s_vals[valid_mask]) > 1e-12:
            direction = float(np.corrcoef(f_vals[valid_mask], s_vals[valid_mask])[0, 1])

        rows.append(
            {
                "feature": col,
                "mean_abs_shap": round(float(mean_abs[idx]), 6),
                "share_pct": round(float(mean_abs[idx] / total_abs * 100.0), 2),
                "direction_corr": round(direction, 4),
            }
        )

    rows.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
    return rows
