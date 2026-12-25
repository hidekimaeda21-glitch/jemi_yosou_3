"""確率キャリブレーション層（Platt Scaling vs Isotonic Regression 自動比較＆最適選択）。

Out-of-Fold（時系列検証期間）の予測値に対して、未補正・Platt Scaling・Isotonic Regression
を公平比較し、LogLoss / Brier Score に基づいて最も現実に整合するキャリブレータを採用する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from jemi_yosou.backtest.metrics import evaluate_probabilities, normalize_race_probabilities

CalibrationMethod = Literal["none", "platt", "isotonic"]


def _safe_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


@dataclass
class CalibrationComparison:
    selected_method: CalibrationMethod
    target_sum: float
    candidates: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_method": self.selected_method,
            "target_sum": self.target_sum,
            "candidates": self.candidates,
        }


class ProbabilityCalibrator:
    """単一ターゲット（1着 or 3着内）向けの確率キャリブレータ。"""

    def __init__(self, target_sum: float = 1.0, jra_place_rule: bool = False) -> None:
        self.target_sum = target_sum
        self.jra_place_rule = jra_place_rule
        self.method: CalibrationMethod = "none"
        self._platt: Optional[LogisticRegression] = None
        self._iso: Optional[IsotonicRegression] = None

    def fit_method(
        self, raw_probs: np.ndarray, y_true: np.ndarray, method: CalibrationMethod
    ) -> "ProbabilityCalibrator":
        self.method = method
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=int)

        if method == "platt":
            logits = _safe_logit(p).reshape(-1, 1)
            lr = LogisticRegression(solver="lbfgs", max_iter=500)
            lr.fit(logits, y)
            self._platt = lr
            self._iso = None
        elif method == "isotonic":
            iso = IsotonicRegression(y_min=1e-4, y_max=0.98, out_of_bounds="clip")
            iso.fit(p, y)
            self._iso = iso
            self._platt = None
        else:
            self._platt = None
            self._iso = None
        return self

    def transform(self, raw_probs: np.ndarray, race_ids: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "platt" and self._platt is not None:
            cal = self._platt.predict_proba(_safe_logit(p).reshape(-1, 1))[:, 1]
        elif self.method == "isotonic" and self._iso is not None:
            cal = self._iso.transform(p)
        else:
            cal = p
        use_jra = bool(getattr(self, "jra_place_rule", False))
        return normalize_race_probabilities(
            cal,
            race_ids=race_ids,
            target_sum=self.target_sum,
            jra_place_rule=use_jra,
        )


def select_best_calibrator(
    cal_fit_probs: np.ndarray,
    cal_fit_y: np.ndarray,
    cal_eval_probs: np.ndarray,
    cal_eval_y: np.ndarray,
    cal_eval_race_ids: np.ndarray,
    target_sum: float = 1.0,
    jra_place_rule: bool = False,
) -> tuple[ProbabilityCalibrator, CalibrationComparison]:
    """キャリブレーション学習データと評価データを厳密分離して Platt / Isotonic / None を比較選択する。

    最終返却するキャリブレータは選択された手法を cal_fit + cal_eval 全体（ただしテスト期間前のみ）で再fitする。
    """
    candidates_report: dict[str, dict[str, Any]] = {}
    best_method: CalibrationMethod = "none"
    best_loss = float("inf")

    for method in ("none", "platt", "isotonic"):
        cal = ProbabilityCalibrator(target_sum=target_sum, jra_place_rule=jra_place_rule).fit_method(
            cal_fit_probs, cal_fit_y, method
        )
        pred_eval = cal.transform(cal_eval_probs, cal_eval_race_ids)
        m = evaluate_probabilities(cal_eval_y, pred_eval, cal_eval_race_ids)
        candidates_report[method] = {
            "log_loss": round(m.log_loss, 5),
            "brier_score": round(m.brier_score, 5),
            "ece": round(m.ece, 5),
        }
        if m.log_loss < best_loss:
            best_loss = m.log_loss
            best_method = method

    # 選択された最良手法を cal_fit + cal_eval 全体（テスト期間外）で最終fit
    all_p = np.concatenate([cal_fit_probs, cal_eval_probs])
    all_y = np.concatenate([cal_fit_y, cal_eval_y])
    final_cal = ProbabilityCalibrator(target_sum=target_sum, jra_place_rule=jra_place_rule).fit_method(
        all_p, all_y, best_method
    )
    comparison = CalibrationComparison(
        selected_method=best_method,
        target_sum=target_sum,
        candidates=candidates_report,
    )
    return final_cal, comparison
