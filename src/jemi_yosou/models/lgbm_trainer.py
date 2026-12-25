"""Layer 3：LightGBMによる基礎勝率・複勝率モデル（時系列分割＋直交性強制＋キャリブレーション）。

絶対ルール：
1. 入力特徴量は Layer 1（客観特徴量）＋ Layer 2（ディケイ済み映像特徴量）のみ。
   学習・推論の両入口で `FeatureRegistryGuard.validate_layer3_inputs()` を必ず実行する。
2. 学習・EarlyStopping検証・キャリブレーションはすべて開催日（race_date）で時系列分離し、
   未来データのリークを完全に遮断する。
3. 出力は展開・枠順フラット前提の「基礎1着確率」「基礎3着内確率」「基礎潜在能力スコア」のみ。
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from jemi_yosou.config import Settings
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.models.calibrator import (
    CalibrationComparison,
    ProbabilityCalibrator,
    select_best_calibrator,
)


@dataclass
class Layer3ModelBundle:
    feature_cols: list[str]
    win_model: lgb.Booster
    place_model: lgb.Booster
    win_calibrator: ProbabilityCalibrator
    place_calibrator: ProbabilityCalibrator
    win_calibration_report: CalibrationComparison
    place_calibration_report: CalibrationComparison
    train_date_range: tuple[str, str]
    cal_date_range: tuple[str, str]
    mc_val_date_range: Optional[tuple[str, str]] = None

    def predict_base_probabilities(
        self,
        df: pd.DataFrame,
        guard: FeatureRegistryGuard,
    ) -> pd.DataFrame:
        """展開・枠順フラット前提の Layer 3 基礎確率および潜在能力スコアを推論する。"""
        guard.validate_layer3_inputs(self.feature_cols)
        x_mat = df[self.feature_cols].to_numpy(dtype=float)
        race_ids = df["race_id"].to_numpy()

        raw_win = self.win_model.predict(x_mat)
        raw_place = self.place_model.predict(x_mat)

        base_win_prob = self.win_calibrator.transform(raw_win, race_ids=race_ids)
        base_place_prob = self.place_calibrator.transform(raw_place, race_ids=race_ids)

        # Plackett-Luce 整合の統合潜在能力 mu_i：
        # 1着イベント(約7%)だけでなく3着内イベント(約22%・情報量3倍)の基礎確率情報も
        # 展開中立の基礎潜在能力へ統合し、レース内中心化（平均0）＋分散整合を行う。
        # ※ L1+L2 のみからの単一能力表現であり、L4での再加算や重複評価は一切行わない。
        log_win = np.log(np.clip(base_win_prob, 1e-6, 0.99))
        logit_place = np.log(np.clip(base_place_prob, 1e-6, 0.99) / (1.0 - np.clip(base_place_prob, 1e-6, 0.99)))
        # Winロジット(重み0.65) + Placeロジット(重み0.35)をレース内シフト整合して潜在能力化
        latent_ability = 0.65 * log_win + 0.35 * logit_place
        # 各レース内で max(latent)=0 基準に正規化（Softmax / Gumbel-Max 不変）
        df_tmp = pd.DataFrame({"race_id": race_ids, "mu": latent_ability})
        latent_ability = (df_tmp["mu"] - df_tmp.groupby("race_id")["mu"].transform("mean")).to_numpy(dtype=float)

        out = df[["race_id", "horse_id", "race_date"]].copy()
        out["l3_raw_win_prob"] = raw_win
        out["l3_raw_place_prob"] = raw_place
        out["l3_base_win_prob"] = base_win_prob
        out["l3_base_place_prob"] = base_place_prob
        out["l3_latent_ability"] = latent_ability
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "Layer3ModelBundle":
        with path.open("rb") as f:
            return pickle.load(f)


class Layer3Trainer:
    """時系列分割＋強正則化LightGBM＋Platt/Isotonicキャリブレーション学習器。"""

    def __init__(self, settings: Settings, random_seed: int = 42) -> None:
        self.settings = settings
        self.guard = FeatureRegistryGuard(settings.feature_registry_file)
        self.random_seed = random_seed

    def _fit_single_lgbm(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> lgb.Booster:
        params: dict[str, Any] = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "verbose": -1,
            "seed": self.random_seed,
            "n_jobs": 4,
        }
        dtrain = lgb.Dataset(x_train, label=y_train, free_raw_data=False)
        dval = lgb.Dataset(x_val, label=y_val, reference=dtrain, free_raw_data=False)
        model = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=600,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        return model

    def fit_temporal(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        val_ratio: float = 0.15,
        cal_ratio: float = 0.15,
        mc_val_ratio: float = 0.15,
    ) -> Layer3ModelBundle:
        """与えられた学習期間データを開催日昇順で 4分割（本体 / ES検証 / L3校正 / L4 MC校正）する。

        12開催日未満の極小データでは自動的に 3分割（本体 / ES検証 / 校正共用）へフォールバックする。
        テスト期間のデータは一切このメソッドに渡さない。
        """
        self.guard.validate_layer3_inputs(feature_cols)

        ordered_dates = sorted(train_df["race_date"].unique().tolist())
        if len(ordered_dates) < 6:
            raise ValueError(f"時系列学習には最低6開催日以上が必要です（現在: {len(ordered_dates)}日）")

        n_dates = len(ordered_dates)
        if n_dates >= 12 and mc_val_ratio > 0.0:
            n_mc = max(2, int(round(n_dates * mc_val_ratio)))
            n_cal = max(2, int(round(n_dates * cal_ratio)))
            n_val = max(2, int(round(n_dates * val_ratio)))
            n_core = max(2, n_dates - n_val - n_cal - n_mc)

            core_dates = set(ordered_dates[:n_core])
            val_dates = set(ordered_dates[n_core : n_core + n_val])
            cal_dates = set(ordered_dates[n_core + n_val : n_core + n_val + n_cal])
            mc_val_dates = set(ordered_dates[n_core + n_val + n_cal :])
            mc_val_range = (min(mc_val_dates), max(mc_val_dates))
        else:
            n_cal = max(2, int(round(n_dates * max(cal_ratio, 0.20))))
            n_val = max(1, int(round(n_dates * max(val_ratio, 0.20))))
            n_core = max(2, n_dates - n_val - n_cal)

            core_dates = set(ordered_dates[:n_core])
            val_dates = set(ordered_dates[n_core : n_core + n_val])
            cal_dates = set(ordered_dates[n_core + n_val :])
            mc_val_range = (min(cal_dates), max(cal_dates))

        df_core = train_df[train_df["race_date"].isin(core_dates)]
        df_val = train_df[train_df["race_date"].isin(val_dates)]
        df_cal = train_df[train_df["race_date"].isin(cal_dates)]

        # もし端数で df_cal が空になった場合は末尾2日を充当
        if df_cal.empty:
            cal_dates = set(ordered_dates[-2:])
            df_cal = train_df[train_df["race_date"].isin(cal_dates)]
            df_core = train_df[~train_df["race_date"].isin(cal_dates)]
            df_val = df_cal
            mc_val_range = (min(cal_dates), max(cal_dates))

        x_core = df_core[feature_cols].to_numpy(dtype=float)
        x_val = df_val[feature_cols].to_numpy(dtype=float)
        x_cal = df_cal[feature_cols].to_numpy(dtype=float)

        # 1) Win（1着）モデル学習
        win_model = self._fit_single_lgbm(
            x_core,
            df_core["target_win"].to_numpy(dtype=int),
            x_val,
            df_val["target_win"].to_numpy(dtype=int),
        )
        # 2) Place（JRA複勝圏）モデル学習
        place_model = self._fit_single_lgbm(
            x_core,
            df_core["target_place"].to_numpy(dtype=int),
            x_val,
            df_val["target_place"].to_numpy(dtype=int),
        )

        # 3) キャリブレーション比較・選択（val でfitし、より未来の cal で評価選択 → 最後に val+cal でfit）
        val_win_p = win_model.predict(x_val)
        cal_win_p = win_model.predict(x_cal)
        win_cal, win_cal_rep = select_best_calibrator(
            cal_fit_probs=val_win_p,
            cal_fit_y=df_val["target_win"].to_numpy(dtype=int),
            cal_eval_probs=cal_win_p,
            cal_eval_y=df_cal["target_win"].to_numpy(dtype=int),
            cal_eval_race_ids=df_cal["race_id"].to_numpy(),
            target_sum=1.0,
        )

        val_place_p = place_model.predict(x_val)
        cal_place_p = place_model.predict(x_cal)
        place_cal, place_cal_rep = select_best_calibrator(
            cal_fit_probs=val_place_p,
            cal_fit_y=df_val["target_place"].to_numpy(dtype=int),
            cal_eval_probs=cal_place_p,
            cal_eval_y=df_cal["target_place"].to_numpy(dtype=int),
            cal_eval_race_ids=df_cal["race_id"].to_numpy(),
            target_sum=3.0,
            jra_place_rule=True,
        )

        return Layer3ModelBundle(
            feature_cols=list(feature_cols),
            win_model=win_model,
            place_model=place_model,
            win_calibrator=win_cal,
            place_calibrator=place_cal,
            win_calibration_report=win_cal_rep,
            place_calibration_report=place_cal_rep,
            train_date_range=(min(core_dates), max(core_dates)),
            cal_date_range=(min(cal_dates), max(cal_dates)),
            mc_val_date_range=mc_val_range,
        )
