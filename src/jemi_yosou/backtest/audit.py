"""特徴量重複・多重共線性監査エンジン（相関係数行列・VIF・L1↔L4クロス相関チェック）。

ジェミ予想3の絶対条件「評価の重複を構造的に完全禁止する」を、
静的なレジストリチェックに加えて実データ上の統計量（VIF・相関係数）でも継続監査する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from jemi_yosou.config import AuditConfig


@dataclass
class MulticollinearityReport:
    n_rows: int
    n_features_total: int
    n_features_evaluated: int
    constant_features: list[str]
    missing_rates: dict[str, float]
    vif_scores: dict[str, float]
    vif_warnings: list[dict[str, Any]]
    vif_errors: list[dict[str, Any]]
    high_correlation_pairs: list[dict[str, Any]]
    cross_layer_correlations: list[dict[str, Any]] = field(default_factory=list)
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_rows": self.n_rows,
            "n_features_total": self.n_features_total,
            "n_features_evaluated": self.n_features_evaluated,
            "constant_features": self.constant_features,
            "missing_rates": self.missing_rates,
            "vif_scores": self.vif_scores,
            "vif_warnings": self.vif_warnings,
            "vif_errors": self.vif_errors,
            "high_correlation_pairs": self.high_correlation_pairs,
            "cross_layer_correlations": self.cross_layer_correlations,
        }


def compute_multicollinearity_audit(
    df: pd.DataFrame,
    feature_cols: list[str],
    audit_config: Optional[AuditConfig] = None,
    l4_reference_df: Optional[pd.DataFrame] = None,
) -> MulticollinearityReport:
    """特徴量DataFrameに対して欠損率・相関係数・VIF・（任意でL1↔L4クロス相関）を監査する。"""
    cfg = audit_config or AuditConfig()
    sub = df[feature_cols].copy()
    n_rows = len(sub)

    missing_rates = {col: round(float(sub[col].isna().mean()), 4) for col in feature_cols}

    # 中央値補完（VIF・相関計算用の数値行列化）
    filled = sub.copy()
    constant_features: list[str] = []
    active_cols: list[str] = []

    for col in feature_cols:
        med = filled[col].median()
        if pd.isna(med):
            med = 0.0
        filled[col] = filled[col].fillna(med).astype(float)
        if float(filled[col].std(ddof=0)) < 1e-12:
            constant_features.append(col)
        else:
            active_cols.append(col)

    # 1. ピアソン相関係数チェック
    high_corr_pairs: list[dict[str, Any]] = []
    if len(active_cols) >= 2:
        corr_matrix = filled[active_cols].corr(method="pearson")
        for i in range(len(active_cols)):
            for j in range(i + 1, len(active_cols)):
                r_val = float(corr_matrix.iloc[i, j])
                if not np.isnan(r_val) and abs(r_val) >= cfg.correlation_warning_threshold:
                    high_corr_pairs.append(
                        {
                            "feature_a": active_cols[i],
                            "feature_b": active_cols[j],
                            "pearson_r": round(r_val, 4),
                        }
                    )
        high_corr_pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    # 2. VIF（分散拡大係数）算出（定数項を追加した標準定義）
    vif_scores: dict[str, float] = {}
    vif_warnings: list[dict[str, Any]] = []
    vif_errors: list[dict[str, Any]] = []

    if len(active_cols) >= 2 and n_rows > len(active_cols) + 2:
        x_mat = filled[active_cols].to_numpy(dtype=float)
        # 標準化＋切片列（数値安定化のため）
        means = x_mat.mean(axis=0)
        stds = x_mat.std(axis=0)
        stds = np.where(stds < 1e-12, 1.0, stds)
        x_std = (x_mat - means) / stds
        x_with_const = np.column_stack([np.ones(n_rows, dtype=float), x_std])

        for idx, col in enumerate(active_cols):
            try:
                vif_val = float(variance_inflation_factor(x_with_const, idx + 1))
                if np.isinf(vif_val) or np.isnan(vif_val):
                    vif_val = 999.0
            except Exception:
                vif_val = 999.0
            vif_rounded = round(vif_val, 3)
            vif_scores[col] = vif_rounded
            if vif_val >= cfg.vif_error_threshold:
                vif_errors.append({"feature": col, "vif": vif_rounded})
            elif vif_val >= cfg.vif_warning_threshold:
                vif_warnings.append({"feature": col, "vif": vif_rounded})

        vif_warnings.sort(key=lambda x: x["vif"], reverse=True)
        vif_errors.sort(key=lambda x: x["vif"], reverse=True)

    # 3. L1/L2 ↔ L4（枠番・先行力など）の暗黙的クロス相関監査
    cross_corrs: list[dict[str, Any]] = []
    if l4_reference_df is not None and len(l4_reference_df) == n_rows:
        for l4_col in l4_reference_df.columns:
            s_l4 = pd.to_numeric(l4_reference_df[l4_col], errors="coerce")
            if s_l4.isna().all() or float(s_l4.std(ddof=0)) < 1e-12:
                continue
            s_l4_filled = s_l4.fillna(s_l4.median())
            for f_col in active_cols:
                r_val = float(filled[f_col].corr(s_l4_filled))
                if not np.isnan(r_val) and abs(r_val) >= 0.25:
                    cross_corrs.append(
                        {
                            "l1_l2_feature": f_col,
                            "l4_variable": l4_col,
                            "pearson_r": round(r_val, 4),
                        }
                    )
        cross_corrs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    passed = len(vif_errors) == 0
    return MulticollinearityReport(
        n_rows=n_rows,
        n_features_total=len(feature_cols),
        n_features_evaluated=len(active_cols),
        constant_features=constant_features,
        missing_rates=missing_rates,
        vif_scores=vif_scores,
        vif_warnings=vif_warnings,
        vif_errors=vif_errors,
        high_correlation_pairs=high_corr_pairs,
        cross_layer_correlations=cross_corrs,
        passed=passed,
    )
