"""Phase 3 アブレーション検証＆確率キャリブレーション評価パイプライン。

同一の完全未知テスト期間（厳密な時系列後半ホールドアウト）上で、
1. Layer 3 Raw（未補正LightGBM）
2. Layer 3 Calibrated（Platt / Isotonic 最適キャリブレーション後）
3. Layer 3 + Layer 4（1,000回モンテカルロ試走後：展開・枠順・馬群詰まり一元計算）
4. Market Odds Baseline（netkeiba単勝オッズ逆数正規化：比較参照のみ・モデル非投入）
の LogLoss・Brier Score・ECE・ROC-AUC・キャリブレーション曲線を公正比較する。
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from jemi_yosou.backtest.metrics import evaluate_probabilities, normalize_race_probabilities
from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.features.layer1_intrinsic import OrthogonalFeatureBuilder
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.models.lgbm_trainer import Layer3ModelBundle, Layer3Trainer
from jemi_yosou.simulation.monte_carlo import (
    Layer4MonteCarloSimulator,
    MonteCarloParams,
    calibrate_mc_params_on_validation,
)
from jemi_yosou.simulation.pace_model import Layer4PositionExtractor
from jemi_yosou.simulation.track_profiles import EmpiricalTrackBiasTable


def prepare_layer4_input_frame(
    base_pred_df: pd.DataFrame,
    repo: DatabaseRepository,
    pos_extractor: Layer4PositionExtractor,
) -> tuple[pd.DataFrame, dict[str, tuple[str, str]], pd.DataFrame]:
    """Layer 3 出力に Layer 4 専用変数（枠番・馬番・過去通過順位由来の先行力/脚質・頭数）のみを結合する。

    L1/L2生特徴量やオッズは Layer 4 入力DataFrameから物理的に除外する。
    """
    race_ids = base_pred_df["race_id"].unique().tolist()
    placeholders = ",".join("?" for _ in race_ids)
    with repo.connect() as conn:
        meta_df = pd.read_sql_query(
            f"""
            SELECT
                r.race_id,
                r.race_date,
                r.venue_code,
                r.surface,
                r.field_size AS l4_field_size,
                e.horse_id,
                e.horse_name,
                e.frame_num AS l4_frame_num,
                e.horse_num AS l4_horse_num,
                e.win_odds,
                e.finish_pos
            FROM race_entries e
            JOIN races r ON e.race_id = r.race_id
            WHERE r.race_id IN ({placeholders});
            """,
            conn,
            params=race_ids,
        )

    race_meta_map: dict[str, tuple[str, str]] = {}
    for row in meta_df[["race_id", "venue_code", "surface"]].drop_duplicates().itertuples(index=False):
        race_meta_map[str(row.race_id)] = (str(row.venue_code), str(row.surface))

    merged = base_pred_df[
        ["race_id", "horse_id", "race_date", "l3_latent_ability", "l3_base_win_prob", "l3_base_place_prob"]
    ].merge(
        meta_df[["race_id", "horse_id", "horse_name", "l4_frame_num", "l4_horse_num", "l4_field_size"]],
        on=["race_id", "horse_id"],
        how="inner",
    )

    early_indices: list[float] = []
    running_styles: list[str] = []
    for row in merged[["horse_id", "race_date"]].itertuples(index=False):
        prof = pos_extractor.get_profile(str(row.horse_id), str(row.race_date))
        early_indices.append(prof.early_speed_index)
        running_styles.append(prof.running_style)

    merged["l4_early_speed_index"] = early_indices
    merged["l4_running_style"] = running_styles

    # L4シミュレータへ渡す純粋カラムのみ（race_dateやwin_oddsは一切入れない）
    l4_input_df = merged[
        [
            "race_id",
            "horse_id",
            "horse_name",
            "l3_latent_ability",
            "l3_base_win_prob",
            "l3_base_place_prob",
            "l4_frame_num",
            "l4_horse_num",
            "l4_early_speed_index",
            "l4_running_style",
            "l4_field_size",
        ]
    ].copy()

    # ベンチマーク比較参照用のオッズ表（L3/L4には渡さない）
    market_ref_df = meta_df[["race_id", "horse_id", "win_odds", "finish_pos"]].copy()
    return l4_input_df, race_meta_map, market_ref_df


def _compute_top_k_hit_rates(df: pd.DataFrame, prob_col: str) -> dict[str, float]:
    """レース内予測1位馬の単勝的中率・複勝的中率を算出する。"""
    top1_win_hits = 0
    top1_place_hits = 0
    n_races = 0
    for _, grp in df.groupby("race_id"):
        if grp.empty:
            continue
        best = grp.sort_values(prob_col, ascending=False).iloc[0]
        top1_win_hits += int(best["target_win"])
        top1_place_hits += int(best["target_place"])
        n_races += 1
    if n_races == 0:
        return {"top1_win_rate": 0.0, "top1_place_rate": 0.0}
    return {
        "top1_win_rate": round(top1_win_hits / n_races, 4),
        "top1_place_rate": round(top1_place_hits / n_races, 4),
    }


def run_phase3_ablation(
    settings: Settings,
    repo: Optional[DatabaseRepository] = None,
    test_ratio: float = 0.30,
    save_model_path: Optional[str] = None,
) -> tuple[dict[str, Any], Layer3ModelBundle, MonteCarloParams]:
    """全蓄積データに対して厳密時系列分割で Layer 3 学習＋キャリブレーション＋Layer 4 アブレーションを実行する。"""
    db = repo or DatabaseRepository(settings.db_file)
    guard = FeatureRegistryGuard(settings.feature_registry_file)

    # 1. Layer 1 + Layer 2 データセット生成（完全リーク防止・直交性検証済み）
    builder = OrthogonalFeatureBuilder(settings, repo=db)
    full_df, feature_cols = builder.build_dataset(only_finished=True, exclude_obstacle=True)
    if full_df.empty:
        raise RuntimeError("評価用の確定レースデータがありません。")

    ordered_dates = sorted(full_df["race_date"].unique().tolist())
    if len(ordered_dates) < 10:
        raise RuntimeError(f"時系列ホールドアウト検証には最低10開催日以上が必要です（現在: {len(ordered_dates)}日）")

    split_idx = max(6, int(round(len(ordered_dates) * (1.0 - test_ratio))))
    train_dates = set(ordered_dates[:split_idx])
    test_dates = set(ordered_dates[split_idx:])

    train_df = full_df[full_df["race_date"].isin(train_dates)].copy()
    test_df = full_df[full_df["race_date"].isin(test_dates)].copy()

    # 2. Layer 3 学習（学習期間内部のみで core / val / cal 3分割）
    trainer = Layer3Trainer(settings, random_seed=settings.simulation.random_seed)
    bundle = trainer.fit_temporal(train_df, feature_cols=feature_cols)

    # 3. Layer 4 経験的枠順バイアス推定（厳密に学習期間のみ）
    mc_start, mc_end = bundle.mc_val_date_range or bundle.cal_date_range
    with db.connect() as conn:
        train_bias_df = pd.read_sql_query(
            """
            SELECT r.venue_code, r.surface, e.frame_num, e.finish_pos
            FROM race_entries e
            JOIN races r ON e.race_id = r.race_id
            WHERE r.is_finished = 1 AND r.race_date <= ?;
            """,
            conn,
            params=[max(train_dates)],
        )
        cal_bias_df = pd.read_sql_query(
            """
            SELECT r.venue_code, r.surface, e.frame_num, e.finish_pos
            FROM race_entries e
            JOIN races r ON e.race_id = r.race_id
            WHERE r.is_finished = 1 AND r.race_date < ?;
            """,
            conn,
            params=[mc_start],
        )
    bias_table = EmpiricalTrackBiasTable(prior_strength=80.0).fit(train_bias_df)
    cal_bias_table = (
        EmpiricalTrackBiasTable(prior_strength=80.0).fit(cal_bias_df) if not cal_bias_df.empty else bias_table
    )

    # 4. Layer 4 MCパラメータを「独立した MC校正期間（mc_val_date_range）のみ」でリークゼロ校正
    pos_extractor = Layer4PositionExtractor(db)
    pos_extractor.load_all()

    val_for_mc_df = train_df[(train_df["race_date"] >= mc_start) & (train_df["race_date"] <= mc_end)].copy()
    val_l3_preds = bundle.predict_base_probabilities(val_for_mc_df, guard=guard)
    val_l4_input, val_race_meta, _ = prepare_layer4_input_frame(val_l3_preds, db, pos_extractor)

    base_sim = Layer4MonteCarloSimulator(
        guard=guard,
        track_bias_table=cal_bias_table,
        n_trials=settings.simulation.n_trials,
        random_seed=settings.simulation.random_seed,
    )
    best_mc_params, mc_cal_log = calibrate_mc_params_on_validation(
        simulator=base_sim,
        val_l4_df=val_l4_input,
        val_targets_df=val_for_mc_df,
        race_meta_map=val_race_meta,
    )

    # 5. 完全未知のテスト期間（test_dates）で推論＆1,000回MC試走
    test_l3_preds = bundle.predict_base_probabilities(test_df, guard=guard)
    test_l4_input, test_race_meta, market_ref = prepare_layer4_input_frame(test_l3_preds, db, pos_extractor)

    final_sim = Layer4MonteCarloSimulator(
        guard=guard,
        track_bias_table=bias_table,
        params=best_mc_params,
        n_trials=settings.simulation.n_trials,
        random_seed=settings.simulation.random_seed,
    )
    test_l4_df, _ = final_sim.simulate_batch(test_l4_input, test_race_meta)

    # 評価用結合テーブル（テスト期間のみ）
    eval_df = (
        test_df[["race_id", "horse_id", "race_date", "target_win", "target_place"]]
        .merge(
            test_l3_preds[
                [
                    "race_id",
                    "horse_id",
                    "l3_raw_win_prob",
                    "l3_raw_place_prob",
                    "l3_base_win_prob",
                    "l3_base_place_prob",
                ]
            ],
            on=["race_id", "horse_id"],
            how="inner",
        )
        .merge(
            test_l4_df[["race_id", "horse_id", "l4_final_win_prob", "l4_final_place_prob"]],
            on=["race_id", "horse_id"],
            how="inner",
        )
        .merge(market_ref[["race_id", "horse_id", "win_odds"]], on=["race_id", "horse_id"], how="left")
    )

    # 市場ベースライン確率（単勝オッズの逆数をレース内合計1.0に正規化：比較参照のみ）
    raw_mkt = np.where(
        eval_df["win_odds"].fillna(0).to_numpy(dtype=float) > 0,
        1.0 / np.maximum(eval_df["win_odds"].fillna(100.0).to_numpy(dtype=float), 1.0),
        0.01,
    )
    mkt_win_prob = normalize_race_probabilities(raw_mkt, eval_df["race_id"].to_numpy(), target_sum=1.0)
    eval_df["market_win_prob"] = mkt_win_prob

    # Uniform 下限ベースライン
    race_sizes = eval_df.groupby("race_id")["horse_id"].transform("count").to_numpy(dtype=float)
    unif_win = 1.0 / np.maximum(race_sizes, 1.0)
    unif_place = np.minimum(3.0 / np.maximum(race_sizes, 1.0), 0.98)

    y_win = eval_df["target_win"].to_numpy(dtype=int)
    y_place = eval_df["target_place"].to_numpy(dtype=int)
    rids = eval_df["race_id"].to_numpy()

    def _pack(name: str, win_p: np.ndarray, place_p: Optional[np.ndarray], prob_col_for_top1: str) -> dict[str, Any]:
        mw = evaluate_probabilities(y_win, win_p, rids).to_dict()
        mp = evaluate_probabilities(y_place, place_p, rids).to_dict() if place_p is not None else None
        eval_df[prob_col_for_top1] = win_p
        topk = _compute_top_k_hit_rates(eval_df, prob_col_for_top1)
        return {"model": name, "win": mw, "place": mp, **topk}

    ablation_table = {
        "uniform_baseline": _pack("Uniform Baseline", unif_win, unif_place, "_tmp_unif"),
        "layer3_raw": _pack(
            "Layer 3 Raw (LightGBM未補正)",
            eval_df["l3_raw_win_prob"].to_numpy(),
            eval_df["l3_raw_place_prob"].to_numpy(),
            "_tmp_l3_raw",
        ),
        "layer3_calibrated": _pack(
            "Layer 3 Calibrated (L1+L2基礎確率)",
            eval_df["l3_base_win_prob"].to_numpy(),
            eval_df["l3_base_place_prob"].to_numpy(),
            "_tmp_l3_cal",
        ),
        "layer3_plus_layer4_mc": _pack(
            f"Layer 3 + Layer 4 ({settings.simulation.n_trials}回MC試走)",
            eval_df["l4_final_win_prob"].to_numpy(),
            eval_df["l4_final_place_prob"].to_numpy(),
            "_tmp_l4_mc",
        ),
        "market_odds_reference": _pack(
            "Market Odds Reference (比較参照のみ)",
            eval_df["market_win_prob"].to_numpy(),
            None,
            "_tmp_mkt",
        ),
    }

    if save_model_path:
        from pathlib import Path

        bundle.save(Path(save_model_path))

    report = {
        "split_summary": {
            "total_races": int(full_df["race_id"].nunique()),
            "total_rows": int(len(full_df)),
            "train_dates_count": len(train_dates),
            "train_date_range": [min(train_dates), max(train_dates)],
            "train_races": int(train_df["race_id"].nunique()),
            "test_dates_count": len(test_dates),
            "test_date_range": [min(test_dates), max(test_dates)],
            "test_races": int(test_df["race_id"].nunique()),
            "test_rows": int(len(eval_df)),
        },
        "calibration_selection": {
            "win": bundle.win_calibration_report.to_dict(),
            "place": bundle.place_calibration_report.to_dict(),
        },
        "layer4_mc_calibration": mc_cal_log,
        "ablation": ablation_table,
    }
    return report, bundle, best_mc_params
