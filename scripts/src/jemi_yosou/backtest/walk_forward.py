"""厳格な時系列ウォークフォワード検証エンジン（Expanding Window・全5券種EV比較・SHAP＆VIF監査統合）。

絶対保証：
1. 各テスト月（Fold）では「そのテスト月の開始日より厳密に前（`< test_month_start`）」のデータのみで
   Layer 3（LightGBM＋キャリブレータ）と Layer 4（経験枠順バイアス＋MCパラメータ）を再学習・再校正する。
2. 損益精算は SQLite の JRA 確定払戻金（`payouts`）に対して 1円単位で厳密計算する。
3. 3連複5頭BOX（1,000円固定）をベースラインとし、単勝・馬連・ワイド・3連複フォーメーションおよび
   Layer 3単体3着内予測 vs Layer 3+4 MC 3着内予測の影響比較を完全自動レポート出力する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

from jemi_yosou.backtest.audit import compute_multicollinearity_audit
from jemi_yosou.backtest.metrics import evaluate_probabilities, normalize_race_probabilities
from jemi_yosou.backtest.phase3_ablation import prepare_layer4_input_frame
from jemi_yosou.backtest.shap_analyzer import compute_global_shap_summary
from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.features.layer1_intrinsic import OrthogonalFeatureBuilder
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.models.lgbm_trainer import Layer3Trainer
from jemi_yosou.simulation.monte_carlo import (
    Layer4MonteCarloSimulator,
    RaceSimulationResult,
    calibrate_mc_params_on_validation,
)
from jemi_yosou.simulation.pace_model import Layer4PositionExtractor
from jemi_yosou.simulation.track_profiles import EmpiricalTrackBiasTable
from jemi_yosou.strategy.bet_optimizer import (
    StrategyConfigParams,
    build_pair_ev_decision,
    build_sanrenpuku_box5_decision,
    build_sanrenpuku_formation_ev_decision,
    build_tansho_ev_decision,
    build_wide_nagashi3_decision,
)
from jemi_yosou.strategy.ev_calculator import RaceBetDecision, settle_tickets_against_payouts


@dataclass
class StrategyBacktestSummary:
    strategy: str
    ev_threshold: float
    total_races: int
    buy_races: int
    skip_races: int
    buy_rate: float
    hit_races: int
    hit_rate: float
    total_stake_yen: int
    total_return_yen: int
    net_profit_yen: int
    roi_pct: float
    max_drawdown_yen: int
    max_drawdown_pct: float
    max_losing_streak: int
    avg_expected_ev: float
    equity_curve: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "ev_threshold": self.ev_threshold,
            "total_races": self.total_races,
            "buy_races": self.buy_races,
            "skip_races": self.skip_races,
            "buy_rate": round(self.buy_rate, 4),
            "hit_races": self.hit_races,
            "hit_rate": round(self.hit_rate, 4),
            "total_stake_yen": self.total_stake_yen,
            "total_return_yen": self.total_return_yen,
            "net_profit_yen": self.net_profit_yen,
            "roi_pct": round(self.roi_pct, 2),
            "max_drawdown_yen": self.max_drawdown_yen,
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "max_losing_streak": self.max_losing_streak,
            "avg_expected_ev": round(self.avg_expected_ev, 4),
            "equity_curve": self.equity_curve,
        }


def compute_strategy_ledger_metrics(
    strategy_name: str,
    ev_threshold: float,
    ordered_race_ids: list[str],
    race_date_map: dict[str, str],
    decisions: dict[str, RaceBetDecision],
    payouts_map: dict[str, dict[str, dict[str, int]]],
    initial_bankroll_yen: int = 100_000,
) -> StrategyBacktestSummary:
    """時系列順の買い目決定と確定払戻金から ROI・的中率・最大DD・最大連敗数・資金推移曲線を厳密計算する。"""
    total_races = len(ordered_race_ids)
    buy_races = 0
    hit_races = 0
    total_stake = 0
    total_return = 0
    ev_values: list[float] = []

    cum_profit = 0
    peak_equity = initial_bankroll_yen
    max_dd_yen = 0
    max_dd_pct = 0.0
    cur_lose_streak = 0
    max_lose_streak = 0

    daily_records: dict[str, dict[str, Any]] = {}

    for rid in ordered_race_ids:
        dec = decisions.get(rid)
        if dec is None or dec.action != "BUY" or dec.total_stake_yen <= 0:
            continue

        stake, ret, hit = settle_tickets_against_payouts(dec.tickets, payouts_map.get(rid, {}))
        buy_races += 1
        total_stake += stake
        total_return += ret
        ev_values.append(dec.expected_ev)
        if hit:
            hit_races += 1
            cur_lose_streak = 0
        else:
            cur_lose_streak += 1
            if cur_lose_streak > max_lose_streak:
                max_lose_streak = cur_lose_streak

        cum_profit += ret - stake
        cur_equity = initial_bankroll_yen + cum_profit
        if cur_equity > peak_equity:
            peak_equity = cur_equity
        dd_yen = peak_equity - cur_equity
        if dd_yen > max_dd_yen:
            max_dd_yen = dd_yen
            max_dd_pct = (dd_yen / peak_equity * 100.0) if peak_equity > 0 else 0.0

        rdate = race_date_map.get(rid, "")
        rec = daily_records.setdefault(
            rdate,
            {"date": rdate, "stake_yen": 0, "return_yen": 0, "buy_races": 0, "hit_races": 0},
        )
        rec["stake_yen"] += stake
        rec["return_yen"] += ret
        rec["buy_races"] += 1
        rec["hit_races"] += 1 if hit else 0
        rec["cum_profit_yen"] = cum_profit
        rec["drawdown_yen"] = dd_yen

    equity_curve = [daily_records[d] for d in sorted(daily_records.keys())]
    roi_pct = (total_return / total_stake * 100.0) if total_stake > 0 else 0.0

    return StrategyBacktestSummary(
        strategy=strategy_name,
        ev_threshold=ev_threshold,
        total_races=total_races,
        buy_races=buy_races,
        skip_races=total_races - buy_races,
        buy_rate=(buy_races / total_races) if total_races > 0 else 0.0,
        hit_races=hit_races,
        hit_rate=(hit_races / buy_races) if buy_races > 0 else 0.0,
        total_stake_yen=total_stake,
        total_return_yen=total_return,
        net_profit_yen=total_return - total_stake,
        roi_pct=roi_pct,
        max_drawdown_yen=max_dd_yen,
        max_drawdown_pct=max_dd_pct,
        max_losing_streak=max_lose_streak,
        avg_expected_ev=float(np.mean(ev_values)) if ev_values else 0.0,
        equity_curve=equity_curve,
    )


def _load_payouts_and_odds(
    repo: DatabaseRepository,
    race_ids: list[str],
) -> tuple[dict[str, dict[str, dict[str, int]]], dict[str, dict[str, dict[str, float]]]]:
    """指定レース群の確定払戻金と全券種オッズ（単勝はrace_entries、馬連/ワイド/3連複はodds_snapshots）を読み込む。"""
    if not race_ids:
        return {}, {}
    placeholders = ",".join("?" for _ in race_ids)
    payouts_map: dict[str, dict[str, dict[str, int]]] = {}
    odds_map: dict[str, dict[str, dict[str, float]]] = {}

    with repo.connect() as conn:
        for r in conn.execute(
            f"SELECT race_id, bet_type, combination, payout_yen FROM payouts WHERE race_id IN ({placeholders});",
            race_ids,
        ).fetchall():
            payouts_map.setdefault(r["race_id"], {}).setdefault(r["bet_type"], {})[str(r["combination"])] = int(
                r["payout_yen"]
            )

        # 単勝オッズは race_entries.win_odds から取得（全レース完備）
        for r in conn.execute(
            f"""
            SELECT race_id, horse_num, win_odds
            FROM race_entries
            WHERE race_id IN ({placeholders}) AND win_odds IS NOT NULL;
            """,
            race_ids,
        ).fetchall():
            odds_map.setdefault(r["race_id"], {}).setdefault("tansho", {})[str(int(r["horse_num"]))] = float(
                r["win_odds"]
            )

        # 複勝・馬連・ワイド・3連複オッズは odds_snapshots の最新/確定スナップショットから取得
        for r in conn.execute(
            f"""
            SELECT race_id, bet_type, combination, odds
            FROM odds_snapshots
            WHERE race_id IN ({placeholders})
            ORDER BY is_final DESC, fetched_at DESC;
            """,
            race_ids,
        ).fetchall():
            bt_dict = odds_map.setdefault(r["race_id"], {}).setdefault(r["bet_type"], {})
            combo = str(r["combination"])
            if combo not in bt_dict:
                bt_dict[combo] = float(r["odds"])

    return payouts_map, odds_map


def run_walk_forward_backtest(
    settings: Settings,
    test_start_month: str = "2026-09",
    granularity: Literal["monthly", "daily"] = "monthly",
    test_start_date: Optional[str] = None,
    ev_thresholds: tuple[float, ...] = (1.00, 1.20, 1.25, 1.40, 1.60, 1.80, 2.00),
    repo: Optional[DatabaseRepository] = None,
) -> dict[str, Any]:
    """Expanding Window ウォークフォワード検証（月単位 / 開催日単位切替対応）を実行し総合レポートを返す。"""
    if granularity not in ("monthly", "daily"):
        raise ValueError(f"granularity は 'monthly' または 'daily' を指定してください: {granularity}")

    db = repo or DatabaseRepository(settings.db_file)
    guard = FeatureRegistryGuard(settings.feature_registry_file)

    # 1. Layer 1 + Layer 2 データセット生成（全期間を時系列再生・未来リーク0）
    builder = OrthogonalFeatureBuilder(settings, repo=db)
    full_df, feature_cols = builder.build_dataset(only_finished=True, exclude_obstacle=True)
    if full_df.empty:
        raise RuntimeError("バックテスト対象データが存在しません。")

    full_df["ym"] = full_df["race_date"].str.slice(0, 7)
    if granularity == "monthly":
        all_keys = sorted(full_df["ym"].unique().tolist())
        fold_keys = [m for m in all_keys if m >= test_start_month]
        fold_col = "ym"
    else:
        start_cutoff = test_start_date or f"{test_start_month}-01"
        all_keys = sorted(full_df["race_date"].unique().tolist())
        fold_keys = [d for d in all_keys if d >= start_cutoff]
        fold_col = "race_date"

    if not fold_keys:
        start_label = test_start_date or test_start_month
        raise RuntimeError(
            f"テスト開始条件 ({start_label}) 以降のデータがありません（利用可能: {all_keys[:5]}..{all_keys[-3:]}）"
        )

    # 多重共線性監査（全データ＋L4枠番/馬番クロス相関）
    with db.connect() as conn:
        l4_ref_rows = pd.read_sql_query(
            "SELECT race_id, horse_id, frame_num AS l4_frame_num, horse_num AS l4_horse_num FROM race_entries;",
            conn,
        )
    merged_l4_ref = full_df[["race_id", "horse_id"]].merge(l4_ref_rows, on=["race_id", "horse_id"], how="left")
    audit_report = compute_multicollinearity_audit(
        df=full_df,
        feature_cols=feature_cols,
        audit_config=settings.audit,
        l4_reference_df=merged_l4_ref[["l4_frame_num", "l4_horse_num"]],
    )

    pos_extractor = Layer4PositionExtractor(db)
    pos_extractor.load_all()

    # ウォークフォワード各フォールド実行
    fold_eval_frames: list[pd.DataFrame] = []
    all_sim_results: dict[str, RaceSimulationResult] = {}
    fold_summaries: list[dict[str, Any]] = []
    latest_bundle = None
    latest_train_df = None

    for fold_idx, fk in enumerate(fold_keys, start=1):
        train_df = full_df[full_df[fold_col] < fk].copy()
        test_df = full_df[full_df[fold_col] == fk].copy()
        if train_df["race_date"].nunique() < 8 or test_df.empty:
            continue

        # Layer 3 再学習（テスト月より前のデータのみ）
        trainer = Layer3Trainer(settings, random_seed=settings.simulation.random_seed + fold_idx)
        bundle = trainer.fit_temporal(train_df, feature_cols=feature_cols)
        latest_bundle = bundle
        latest_train_df = train_df

        # Layer 4 経験的枠順バイアス再推定（テスト月より前のデータのみ）
        max_train_date = str(train_df["race_date"].max())
        with db.connect() as conn:
            bias_df = pd.read_sql_query(
                """
                SELECT r.venue_code, r.surface, e.frame_num, e.finish_pos
                FROM race_entries e
                JOIN races r ON e.race_id = r.race_id
                WHERE r.is_finished = 1 AND r.race_date <= ?;
                """,
                conn,
                params=[max_train_date],
            )
        bias_table = EmpiricalTrackBiasTable(prior_strength=80.0).fit(bias_df)

        # Layer 4 MCパラメータを「学習期間内のキャリブレーション日のみ」で校正
        cal_s, cal_e = bundle.cal_date_range
        val_mc_df = train_df[(train_df["race_date"] >= cal_s) & (train_df["race_date"] <= cal_e)].copy()
        val_l3 = bundle.predict_base_probabilities(val_mc_df, guard=guard)
        val_l4_in, val_meta, _ = prepare_layer4_input_frame(val_l3, db, pos_extractor)
        base_sim = Layer4MonteCarloSimulator(
            guard=guard,
            track_bias_table=bias_table,
            n_trials=settings.simulation.n_trials,
            random_seed=settings.simulation.random_seed,
        )
        best_mc_params, _ = calibrate_mc_params_on_validation(base_sim, val_l4_in, val_mc_df, val_meta)

        # 完全未知のテスト月を推論＋1,000回MC試走
        test_l3 = bundle.predict_base_probabilities(test_df, guard=guard)
        test_l4_in, test_meta, mkt_ref = prepare_layer4_input_frame(test_l3, db, pos_extractor)
        sim = Layer4MonteCarloSimulator(
            guard=guard,
            track_bias_table=bias_table,
            params=best_mc_params,
            n_trials=settings.simulation.n_trials,
            random_seed=settings.simulation.random_seed,
        )
        test_l4_df, sim_res_map = sim.simulate_batch(test_l4_in, test_meta)
        all_sim_results.update(sim_res_map)

        merged = (
            test_df[["race_id", "horse_id", "race_date", "ym", "target_win", "target_place"]]
            .merge(
                test_l3[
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
                test_l4_df[["race_id", "horse_id", "horse_num", "l4_final_win_prob", "l4_final_place_prob"]],
                on=["race_id", "horse_id"],
                how="inner",
            )
            .merge(mkt_ref[["race_id", "horse_id", "win_odds"]], on=["race_id", "horse_id"], how="left")
        )
        fold_eval_frames.append(merged)

        # フォールド単位の確率評価サマリー
        mw = evaluate_probabilities(
            merged["target_win"].to_numpy(),
            merged["l4_final_win_prob"].to_numpy(),
            merged["race_id"].to_numpy(),
        )
        mp = evaluate_probabilities(
            merged["target_place"].to_numpy(),
            merged["l4_final_place_prob"].to_numpy(),
            merged["race_id"].to_numpy(),
        )
        fold_summaries.append(
            {
                "fold": fold_idx,
                "test_month": fk[:7],
                "test_period": fk,
                **({"test_date": fk} if granularity == "daily" else {}),
                "train_races": int(train_df["race_id"].nunique()),
                "test_races": int(merged["race_id"].nunique()),
                "mc_params": best_mc_params.to_dict(),
                "win_log_loss": round(mw.log_loss, 5),
                "win_brier": round(mw.brier_score, 5),
                "win_ece": round(mw.ece, 5),
                "win_auc": round(mw.roc_auc, 4),
                "place_log_loss": round(mp.log_loss, 5),
                "place_ece": round(mp.ece, 5),
            }
        )

    if not fold_eval_frames:
        raise RuntimeError("有効なウォークフォワードフォールドを生成できませんでした。")

    oos_df = pd.concat(fold_eval_frames, ignore_index=True)
    oos_df = oos_df.sort_values(["race_date", "race_id", "horse_num"]).reset_index(drop=True)

    # 2. 全フォールド統合の確率評価＆キャリブレーション曲線
    raw_mkt = np.where(
        oos_df["win_odds"].fillna(0).to_numpy(dtype=float) > 0,
        1.0 / np.maximum(oos_df["win_odds"].fillna(100.0).to_numpy(dtype=float), 1.0),
        0.01,
    )
    oos_df["market_win_prob"] = normalize_race_probabilities(raw_mkt, oos_df["race_id"].to_numpy(), target_sum=1.0)

    y_w = oos_df["target_win"].to_numpy(dtype=int)
    y_p = oos_df["target_place"].to_numpy(dtype=int)
    rids_arr = oos_df["race_id"].to_numpy()

    prob_eval = {
        "layer3_raw": {
            "win": evaluate_probabilities(y_w, oos_df["l3_raw_win_prob"].to_numpy(), rids_arr).to_dict(),
            "place": evaluate_probabilities(y_p, oos_df["l3_raw_place_prob"].to_numpy(), rids_arr).to_dict(),
        },
        "layer3_calibrated": {
            "win": evaluate_probabilities(y_w, oos_df["l3_base_win_prob"].to_numpy(), rids_arr).to_dict(),
            "place": evaluate_probabilities(y_p, oos_df["l3_base_place_prob"].to_numpy(), rids_arr).to_dict(),
        },
        "layer3_plus_layer4_mc": {
            "win": evaluate_probabilities(y_w, oos_df["l4_final_win_prob"].to_numpy(), rids_arr).to_dict(),
            "place": evaluate_probabilities(y_p, oos_df["l4_final_place_prob"].to_numpy(), rids_arr).to_dict(),
        },
        "market_odds_reference": {
            "win": evaluate_probabilities(y_w, oos_df["market_win_prob"].to_numpy(), rids_arr).to_dict(),
        },
    }

    # 3. 確定払戻金・オッズ読込＆全5券種×複数EV閾値バックテスト
    ordered_races_df = oos_df[["race_id", "race_date"]].drop_duplicates().sort_values(["race_date", "race_id"])
    ordered_race_ids = ordered_races_df["race_id"].astype(str).tolist()
    race_date_map = dict(zip(ordered_races_df["race_id"].astype(str), ordered_races_df["race_date"].astype(str)))

    payouts_map, odds_map = _load_payouts_and_odds(db, ordered_race_ids)

    # Layer 3 単体 3着内確率マップ（3着内予測の影響比較用：L3 Calibrated vs L3+L4 MC）
    l3_place_by_race: dict[str, dict[int, float]] = {}
    for row in oos_df[["race_id", "horse_num", "l3_base_place_prob"]].itertuples(index=False):
        l3_place_by_race.setdefault(str(row.race_id), {})[int(row.horse_num)] = float(row.l3_base_place_prob)

    odds_coverage = {
        bt: sum(1 for rid in ordered_race_ids if bool(odds_map.get(rid, {}).get(bt)))
        for bt in ("tansho", "umaren", "wide", "sanrenpuku")
    }

    # (A) ベースライン比較：フィルタなし全レース（メイン① ワイド◎軸流し3点 900円 ＆ メイン② 3連複5頭BOX 1,000円）
    dec_wn3_all_l4 = {
        rid: build_wide_nagashi3_decision(
            sim=all_sim_results[rid],
            wide_odds=odds_map.get(rid, {}).get("wide", {}),
            ev_threshold=0.0,
            unit_yen=300,
            strategy_name="wide_nagashi3_all_l4_mc",
        )
        for rid in ordered_race_ids
        if rid in all_sim_results
    }
    dec_wn3_all_l3 = {
        rid: build_wide_nagashi3_decision(
            sim=all_sim_results[rid],
            wide_odds=odds_map.get(rid, {}).get("wide", {}),
            ev_threshold=0.0,
            unit_yen=300,
            place_probs_override=l3_place_by_race.get(rid),
            strategy_name="wide_nagashi3_all_l3_place",
        )
        for rid in ordered_race_ids
        if rid in all_sim_results
    }
    dec_box5_all_l4 = {
        rid: build_sanrenpuku_box5_decision(
            sim=all_sim_results[rid],
            sanrenpuku_odds=odds_map.get(rid, {}).get("sanrenpuku", {}),
            ev_threshold=0.0,
            strategy_name="sanrenpuku_box5_all_l4",
        )
        for rid in ordered_race_ids
        if rid in all_sim_results
    }
    dec_box5_all_l3 = {
        rid: build_sanrenpuku_box5_decision(
            sim=all_sim_results[rid],
            sanrenpuku_odds=odds_map.get(rid, {}).get("sanrenpuku", {}),
            ev_threshold=0.0,
            place_probs_override=l3_place_by_race.get(rid),
            strategy_name="sanrenpuku_box5_all_l3_place",
        )
        for rid in ordered_race_ids
        if rid in all_sim_results
    }

    baseline_comparison = {
        "wide_nagashi3_all_l4_mc": compute_strategy_ledger_metrics(
            "wide_nagashi3_all_l4_mc", 0.0, ordered_race_ids, race_date_map, dec_wn3_all_l4, payouts_map
        ).to_dict(),
        "wide_nagashi3_all_l3_place": compute_strategy_ledger_metrics(
            "wide_nagashi3_all_l3_place", 0.0, ordered_race_ids, race_date_map, dec_wn3_all_l3, payouts_map
        ).to_dict(),
        "sanrenpuku_box5_all_l4_mc": compute_strategy_ledger_metrics(
            "sanrenpuku_box5_all_l4_mc", 0.0, ordered_race_ids, race_date_map, dec_box5_all_l4, payouts_map
        ).to_dict(),
        "sanrenpuku_box5_all_l3_place": compute_strategy_ledger_metrics(
            "sanrenpuku_box5_all_l3_place", 0.0, ordered_race_ids, race_date_map, dec_box5_all_l3, payouts_map
        ).to_dict(),
    }

    # (B) EV閾値感度分析 × 全券種比較（メイン① ワイド◎軸流し3点・メイン② 3連複5頭BOX・他券種）
    strategy_matrix: list[dict[str, Any]] = []
    cached_wn3_120: dict[str, RaceBetDecision] = {}
    cached_box5_l3_140: dict[str, RaceBetDecision] = {}
    cached_box5_l3_180: dict[str, RaceBetDecision] = {}
    cached_box5_l4_140: dict[str, RaceBetDecision] = {}
    cached_box5_l4_180: dict[str, RaceBetDecision] = {}

    for ev_th in ev_thresholds:
        sparams = StrategyConfigParams(ev_threshold=ev_th)

        # 0. 【メイン①（本番仕様）】ワイド ◎軸流し3点（L3基礎複勝上位4頭 ◎→○▲△ × L4 MC 同時EV判定 / 900円）
        dec_wn3_ev = {
            rid: build_wide_nagashi3_decision(
                all_sim_results[rid],
                odds_map.get(rid, {}).get("wide", {}),
                ev_threshold=ev_th,
                unit_yen=300,
                place_probs_override=l3_place_by_race.get(rid),
                strategy_name="wide_nagashi3_ev",
            )
            for rid in ordered_race_ids
            if rid in all_sim_results
        }
        # 1. 【メイン②】3連複5頭BOX（EV厳選・L4 MC）
        dec_box5_ev = {
            rid: build_sanrenpuku_box5_decision(
                all_sim_results[rid],
                odds_map.get(rid, {}).get("sanrenpuku", {}),
                ev_threshold=ev_th,
                strategy_name="sanrenpuku_box5_ev",
            )
            for rid in ordered_race_ids
            if rid in all_sim_results
        }
        # 2. 【メイン②（本番仕様）】3連複5頭BOX（L3上位5頭×L4 MC EV厳選）
        dec_box5_ev_l3 = {
            rid: build_sanrenpuku_box5_decision(
                all_sim_results[rid],
                odds_map.get(rid, {}).get("sanrenpuku", {}),
                ev_threshold=ev_th,
                place_probs_override=l3_place_by_race.get(rid),
                strategy_name="sanrenpuku_box5_ev_l3_place",
            )
            for rid in ordered_race_ids
            if rid in all_sim_results
        }
        if abs(ev_th - 1.20) < 1e-6:
            cached_wn3_120 = dec_wn3_ev
        if abs(ev_th - 1.40) < 1e-6:
            cached_box5_l3_140 = dec_box5_ev_l3
            cached_box5_l4_140 = dec_box5_ev
        if abs(ev_th - 1.80) < 1e-6:
            cached_box5_l3_180 = dec_box5_ev_l3
            cached_box5_l4_180 = dec_box5_ev

        # 3. 単勝 EV厳選
        dec_tansho = {
            rid: build_tansho_ev_decision(
                all_sim_results[rid],
                odds_map.get(rid, {}).get("tansho", {}),
                params=sparams,
            )
            for rid in ordered_race_ids
            if rid in all_sim_results
        }
        # 4. 馬連 EV厳選
        dec_umaren = {
            rid: build_pair_ev_decision(
                all_sim_results[rid],
                "umaren",
                odds_map.get(rid, {}).get("umaren", {}),
                params=sparams,
            )
            for rid in ordered_race_ids
            if rid in all_sim_results
        }
        # 5. ワイド EV厳選
        dec_wide = {
            rid: build_pair_ev_decision(
                all_sim_results[rid],
                "wide",
                odds_map.get(rid, {}).get("wide", {}),
                params=sparams,
            )
            for rid in ordered_race_ids
            if rid in all_sim_results
        }
        # 6. 3連複フォーメーション EV厳選
        dec_form = {
            rid: build_sanrenpuku_formation_ev_decision(
                all_sim_results[rid],
                odds_map.get(rid, {}).get("sanrenpuku", {}),
                params=sparams,
            )
            for rid in ordered_race_ids
            if rid in all_sim_results
        }

        for sname, dec_map in (
            ("wide_nagashi3_ev", dec_wn3_ev),
            ("sanrenpuku_box5_ev", dec_box5_ev),
            ("sanrenpuku_box5_ev_l3_place", dec_box5_ev_l3),
            ("tansho_ev", dec_tansho),
            ("umaren_ev", dec_umaren),
            ("wide_ev", dec_wide),
            ("sanrenpuku_formation_ev", dec_form),
        ):
            strategy_matrix.append(
                compute_strategy_ledger_metrics(
                    sname, ev_th, ordered_race_ids, race_date_map, dec_map, payouts_map
                ).to_dict()
            )

    # (C) メイン2本立て合算シミュレーション（ワイド◎軸流し3点 EV>=1.20 [900円] + 3連複5頭BOX [1,000円]）
    def _combine_dual(
        name: str,
        dec_a: dict[str, RaceBetDecision],
        dec_b: dict[str, RaceBetDecision],
    ) -> dict[str, RaceBetDecision]:
        combined: dict[str, RaceBetDecision] = {}
        for rid in ordered_race_ids:
            da = dec_a.get(rid)
            db_dec = dec_b.get(rid)
            tix = []
            if da and da.action == "BUY":
                tix.extend(da.tickets)
            if db_dec and db_dec.action == "BUY":
                tix.extend(db_dec.tickets)
            if not tix:
                combined[rid] = RaceBetDecision(rid, name, "SKIP", "both_skip", [], [], 0, 0.0, 0.0)
            else:
                stk = sum(t.stake_yen for t in tix)
                ev_w = sum(t.stake_yen * t.ev for t in tix) / max(stk, 1)
                combined[rid] = RaceBetDecision(rid, name, "BUY", None, [], tix, stk, ev_w, 0.0)
        return combined

    if cached_wn3_120 and cached_box5_l3_180:
        for d_name, d_thr, d_box in (
            ("dual_main_wide120_box180", 1.80, cached_box5_l3_180),
            ("dual_main_wide120_box140", 1.40, cached_box5_l3_140),
            ("dual_main_wide120_box180_l4", 1.80, cached_box5_l4_180),
            ("dual_main_wide120_box140_l4", 1.40, cached_box5_l4_140),
        ):
            if d_box:
                strategy_matrix.append(
                    compute_strategy_ledger_metrics(
                        d_name,
                        d_thr,
                        ordered_race_ids,
                        race_date_map,
                        _combine_dual(d_name, cached_wn3_120, d_box),
                        payouts_map,
                    ).to_dict()
                )

    # 4. SHAP特徴量寄与度分析（最終フォールド学習済みWin/Placeモデル）
    shap_report: dict[str, Any] = {"win": [], "place": []}
    if latest_bundle is not None and latest_train_df is not None:
        shap_report["win"] = compute_global_shap_summary(latest_bundle.win_model, latest_train_df, feature_cols)
        shap_report["place"] = compute_global_shap_summary(latest_bundle.place_model, latest_train_df, feature_cols)

    return {
        "schema_version": "3.1",
        "walk_forward_summary": {
            "granularity": granularity,
            "test_start_month": test_start_month,
            "test_start_date": test_start_date,
            "n_folds": len(fold_summaries),
            "full_date_range": [str(full_df["race_date"].min()), str(full_df["race_date"].max())],
            "total_db_races": int(full_df["race_id"].nunique()),
            "oos_date_range": [str(oos_df["race_date"].min()), str(oos_df["race_date"].max())],
            "oos_races": len(ordered_race_ids),
            "oos_rows": int(len(oos_df)),
            "odds_coverage": odds_coverage,
            "dual_main_strategies": [
                {
                    "strategy": "wide_nagashi3_ev",
                    "ev_threshold": 1.20,
                    "label": "ワイド ◎軸流し3点（300円×3点＝900円・EV≧1.20）",
                    "unit_yen": 300,
                    "points": 3,
                    "stake_per_race_yen": 900,
                },
                {
                    "strategy": "sanrenpuku_box5_ev_l3_place",
                    "ev_threshold": 1.80,
                    "label": "3連複 5頭BOX（100円×10点＝1,000円・EV≧1.80）",
                    "unit_yen": 100,
                    "points": 10,
                    "stake_per_race_yen": 1000,
                },
            ],
        },
        "folds": fold_summaries,
        "probability_evaluation": prob_eval,
        "baseline_comparison": baseline_comparison,
        "strategy_matrix": strategy_matrix,
        "feature_audit": audit_report.to_dict(),
        "shap_importance": shap_report,
    }
