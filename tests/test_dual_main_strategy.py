"""標準メイン2本立て（ワイド◎軸流し3点 900円 EV>=1.20 + 3連複5頭BOX 1,000円 EV>=1.80）のユニットテスト。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.performance_exporter import _settle_predictions_all_categories
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.simulation.monte_carlo import Layer4MonteCarloSimulator, RaceSimulationResult
from jemi_yosou.simulation.track_profiles import EmpiricalTrackBiasTable
from jemi_yosou.strategy.bet_optimizer import (
    build_wide_nagashi3_decision,
    select_wide_nagashi3_axis_and_partners,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_sim(race_id: str = "202606050611") -> RaceSimulationResult:
    horse_nums = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    horse_ids = [f"H{i}" for i in range(1, 7)]
    # 1番が最上位、続いて2,3,4番が上位になるような確定的な順位行列
    n_trials = 200
    ranks = np.tile(np.array([1, 2, 3, 4, 5, 6], dtype=np.int32), (n_trials, 1))
    # 後半40%の試行では4番が3着以内に入り、3番が4着に落ちるパターンを混ぜる
    ranks[120:, 2] = 4
    ranks[120:, 3] = 3
    final_win = np.array([0.40, 0.22, 0.16, 0.12, 0.06, 0.04], dtype=np.float64)
    final_top2 = np.array([0.65, 0.45, 0.35, 0.25, 0.18, 0.12], dtype=np.float64)
    final_place = np.array([0.82, 0.68, 0.54, 0.44, 0.28, 0.24], dtype=np.float64)
    return RaceSimulationResult(
        race_id=race_id,
        horse_ids=horse_ids,
        horse_nums=horse_nums,
        final_win_probs=final_win,
        final_top2_probs=final_top2,
        final_place_probs=final_place,
        traffic_risks=np.zeros(6, dtype=np.float64),
        draw_biases=np.zeros(6, dtype=np.float64),
        running_styles=["SENKO", "SASHI", "SASHI", "OIKOMI", "NIGE", "SASHI"],
        early_speed_indices=np.array([0.6, 0.4, 0.3, 0.2, 0.8, 0.3], dtype=np.float64),
        pace_summary={
            "n_trials": n_trials,
            "expected_pace": "MIDDLE",
            "pace_distribution": {"SLOW": 0.25, "MIDDLE": 0.50, "HIGH": 0.25},
        },
        ranks_matrix=ranks,
    )


def test_wide_nagashi3_decision_buy_and_skip() -> None:
    sim = _make_dummy_sim()
    axis_hn, partners = select_wide_nagashi3_axis_and_partners(sim)
    assert axis_hn == 1
    assert partners == [2, 3, 4]

    # 高オッズ -> EV >= 1.20 で BUY（300円×3点＝900円）
    high_odds = {"1-2": 2.5, "1-3": 3.5, "1-4": 5.0}
    dec_buy = build_wide_nagashi3_decision(sim=sim, wide_odds=high_odds, ev_threshold=1.20, unit_yen=300, min_runners=6)
    assert dec_buy.action == "BUY"
    assert dec_buy.total_stake_yen == 900
    assert len(dec_buy.tickets) == 3
    assert all(t.bet_type == "wide" and t.stake_yen == 300 for t in dec_buy.tickets)
    assert dec_buy.expected_ev >= 1.20

    # 低オッズ -> EV < 1.20 で SKIP
    low_odds = {"1-2": 1.1, "1-3": 1.2, "1-4": 1.3}
    dec_skip = build_wide_nagashi3_decision(sim=sim, wide_odds=low_odds, ev_threshold=1.20, unit_yen=300, min_runners=6)
    assert dec_skip.action == "SKIP"
    assert dec_skip.total_stake_yen == 0
    assert dec_skip.skip_reason is not None

    # オッズ欠損 -> SKIP
    dec_no_odds = build_wide_nagashi3_decision(sim=sim, wide_odds={}, ev_threshold=1.20, unit_yen=300, min_runners=6)
    assert dec_no_odds.action == "SKIP"


def test_monte_carlo_deterministic_crc32_seed() -> None:
    settings = Settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    sim_engine = Layer4MonteCarloSimulator(
        guard=guard,
        track_bias_table=EmpiricalTrackBiasTable(),
        n_trials=300,
        random_seed=42,
    )
    race_df = pd.DataFrame(
        {
            "race_id": ["202606050611"] * 8,
            "horse_id": [f"H{i}" for i in range(1, 9)],
            "l3_latent_ability": [1.2, 0.8, 0.5, 0.2, -0.1, -0.4, -0.7, -1.0],
            "l3_base_win_prob": [0.24, 0.18, 0.15, 0.13, 0.10, 0.08, 0.07, 0.05],
            "l3_base_place_prob": [0.58, 0.48, 0.42, 0.36, 0.32, 0.28, 0.24, 0.20],
            "l4_frame_num": [1, 2, 3, 4, 5, 6, 7, 8],
            "l4_horse_num": list(range(1, 9)),
            "l4_early_speed_index": [0.2, 0.3, 0.5, 0.6, 0.1, 0.7, 0.8, 0.4],
            "l4_running_style": ["SENKO", "SENKO", "SASHI", "SASHI", "NIGE", "OIKOMI", "OIKOMI", "SASHI"],
            "l4_field_size": [8] * 8,
        }
    )
    res1 = sim_engine.simulate_race(
        race_id="202606050611",
        race_l4_df=race_df,
        venue_code="06",
        surface="turf",
    )
    res2 = sim_engine.simulate_race(
        race_id="202606050611",
        race_l4_df=race_df,
        venue_code="06",
        surface="turf",
    )
    assert np.allclose(res1.final_win_probs, res2.final_win_probs)
    assert np.allclose(res1.final_place_probs, res2.final_place_probs)
    assert np.array_equal(res1.ranks_matrix, res2.ranks_matrix)


def test_dual_main_settlement_in_performance_exporter(tmp_path: Path) -> None:
    db_path = tmp_path / "settle_dual.db"
    repo = DatabaseRepository(db_path)
    repo.initialize()

    rid = "202606050611"
    with repo.connect() as conn:
        conn.execute(
            """
            INSERT INTO races (race_id, race_date, venue_code, venue_name, race_num, race_name, surface, distance,
                               is_finished, updated_at)
            VALUES (?, '2026-12-13', '06', '中山', 11, 'テストS', 'turf', 1600, 1, '2026-12-13T16:00:00Z');
            """,
            (rid,),
        )
        # ワイド 1-2 (350円) と 1-4 (820円) がW的中、3連複 1-2-4 (2,450円) も的中
        conn.executemany(
            "INSERT INTO payouts (race_id, bet_type, combination, payout_yen, updated_at) VALUES (?, ?, ?, ?, ?);",
            [
                (rid, "wide", "1-2", 350, "2026-12-13T16:00:00Z"),
                (rid, "wide", "1-4", 820, "2026-12-13T16:00:00Z"),
                (rid, "sanrenpuku", "1-2-4", 2450, "2026-12-13T16:00:00Z"),
            ],
        )

    predictions = {
        "races": [
            {
                "race_id": rid,
                "race_date": "2026-12-13",
                "action": "BUY",
                "box_numbers": [1, 2, 3, 4, 5],
                "wide_nagashi3_bet": {
                    "type": "wide_nagashi_3",
                    "action": "BUY",
                    "unit_yen": 300,
                    "tickets": [
                        {"bet_type": "wide", "combination": "1-2", "stake_yen": 300},
                        {"bet_type": "wide", "combination": "1-3", "stake_yen": 300},
                        {"bet_type": "wide", "combination": "1-4", "stake_yen": 300},
                    ],
                },
                "optimal_bets": [],
                "upset_bets": [],
            }
        ]
    }
    settled = _settle_predictions_all_categories(repo, predictions)
    w_rec = settled[("2026-12-13", "wide_nagashi3")]
    assert w_rec["buy_races"] == 1
    assert w_rec["hit_races"] == 1
    assert w_rec["stake_yen"] == 900
    assert w_rec["return_yen"] == (350 + 820) * 3  # 300円×2点的中 = 3,510円

    b_rec = settled[("2026-12-13", "sanrenpuku_box5")]
    assert b_rec["buy_races"] == 1
    assert b_rec["hit_races"] == 1
    assert b_rec["stake_yen"] == 1000
    assert b_rec["return_yen"] == 2450


def test_buy_sokupat_jemi3_dual_main_race_budget_guard(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("buy_sokupat_jemi3_dual", str(ROOT / "buy_sokupat_jemi3.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["buy_sokupat_jemi3_dual"] = mod
    spec.loader.exec_module(mod)

    payload = {
        "prediction_mode": "PRODUCTION",
        "is_production_prediction": True,
        "race_date": "2026-12-20",
        "races": [
            {
                "race_id": "202606050711",
                "race_date": "2026-12-20",
                "race_no": 11,
                "venue": "中山",
                "race_name": "朝日杯FSテスト",
                "start_time": "15:40",
                "rank": "S",
                "confidence": 85.0,
                "action": "BUY",
                "main_action": "BUY",
                "box_numbers": [1, 2, 3, 4, 5],
                "baseline_bet": {"expected_value": 1.95, "cost_yen": 1000},
                "wide_nagashi3_bet": {
                    "type": "wide_nagashi_3",
                    "action": "BUY",
                    "axis_horse_num": 1,
                    "partner_horse_nums": [2, 3, 4],
                    "unit_yen": 300,
                    "expected_value": 1.38,
                },
            }
        ],
    }

    # 1レース上限1,900円では両方BUY（900+1,000=1,900円）が正常に通過する
    _, orders, _ = mod.build_race_orders(
        payload, target_date="2026-12-20", check_post_time=False, max_per_race_yen=1_900, history_dir=tmp_path
    )
    assert len(orders) == 2
    assert sum(o.total_yen for o in orders) == 1_900
    assert {o.bet_type for o in orders} == {"wide_nagashi_3", "sanrenpuku_box_5"}

    # 1レース上限1,800円にすると安全ガードが発動する
    with pytest.raises(mod.SafetyAbortError):
        mod.build_race_orders(
            payload, target_date="2026-12-20", check_post_time=False, max_per_race_yen=1_800, history_dir=tmp_path
        )
