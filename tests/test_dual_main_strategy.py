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

    # 全票3.0倍以上の高オッズ -> 従来モード（均等配分）なら 300円×3点＝900円 BUY
    high_odds = {"1-2": 3.2, "1-3": 3.5, "1-4": 5.0}
    dec_buy = build_wide_nagashi3_decision(
        sim=sim,
        wide_odds=high_odds,
        ev_threshold=1.20,
        unit_yen=300,
        min_runners=6,
        min_ticket_ev=0.0,
        use_kelly_tilt=False,
    )
    assert dec_buy.action == "BUY"
    assert dec_buy.total_stake_yen == 900
    assert len(dec_buy.tickets) == 3
    assert all(t.bet_type == "wide" and t.stake_yen == 300 for t in dec_buy.tickets)
    assert dec_buy.expected_ev >= 1.20

    # 1票が3.0倍未満（2.5倍）-> トリガミ回避の傾斜配分（400/300/200 = 900円、全票 stake*odds >= 900）
    tilted_odds = {"1-2": 2.5, "1-3": 3.5, "1-4": 5.0}
    dec_tilt = build_wide_nagashi3_decision(
        sim=sim,
        wide_odds=tilted_odds,
        ev_threshold=1.20,
        unit_yen=300,
        min_runners=6,
        min_ticket_ev=0.0,
        use_kelly_tilt=False,
    )
    assert dec_tilt.action == "BUY"
    assert dec_tilt.total_stake_yen == 900
    assert len(dec_tilt.tickets) == 3
    stake_map = {t.combination: t.stake_yen for t in dec_tilt.tickets}
    assert stake_map["1-2"] == 400
    assert stake_map["1-3"] == 300
    assert all(t.stake_yen * t.odds >= 900.0 - 1e-9 for t in dec_tilt.tickets)

    # 3票では予算900円内でトリガミ回避不能（1.8倍・1.9倍・5.0倍）-> 低オッズ票を除外＆残票へ再配分
    drop_odds = {"1-2": 1.8, "1-3": 1.9, "1-4": 5.0}
    dec_drop = build_wide_nagashi3_decision(
        sim=sim,
        wide_odds=drop_odds,
        ev_threshold=1.10,
        unit_yen=300,
        min_runners=6,
        min_ticket_ev=0.0,
        use_kelly_tilt=False,
    )
    assert dec_drop.total_stake_yen in (0, 900)
    if dec_drop.action == "BUY":
        assert len(dec_drop.tickets) < 3
        assert "1-2" not in {t.combination for t in dec_drop.tickets}
        assert all(t.stake_yen * t.odds >= 900.0 - 1e-9 for t in dec_drop.tickets)

    # 低オッズ -> EV < 1.20 またはトリガミ回避不能で SKIP
    low_odds = {"1-2": 1.1, "1-3": 1.2, "1-4": 1.3}
    dec_skip = build_wide_nagashi3_decision(sim=sim, wide_odds=low_odds, ev_threshold=1.20, unit_yen=300, min_runners=6)
    assert dec_skip.action == "SKIP"
    assert dec_skip.total_stake_yen == 0
    assert dec_skip.skip_reason is not None

    # オッズ全欠損 -> SKIP
    dec_no_odds = build_wide_nagashi3_decision(sim=sim, wide_odds={}, ev_threshold=1.20, unit_yen=300, min_runners=6)
    assert dec_no_odds.action == "SKIP"

    # オッズ一部欠損（3点中2点のみ）-> any(t.odds <= 0.0) 厳格化で必ず SKIP
    partial_odds = {"1-2": 12.0, "1-3": 15.0}
    dec_partial = build_wide_nagashi3_decision(
        sim=sim, wide_odds=partial_odds, ev_threshold=1.20, unit_yen=300, min_runners=6
    )
    assert dec_partial.action == "SKIP"
    assert dec_partial.skip_reason and "一部未取得" in dec_partial.skip_reason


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
        payload,
        target_date="2026-12-20",
        buy_mode="main_only",
        sanrenpuku_type="box5",
        check_post_time=False,
        max_per_race_yen=1_900,
        history_dir=tmp_path,
    )
    assert len(orders) == 2
    assert sum(o.total_yen for o in orders) == 1_900
    assert {o.bet_type for o in orders} == {"wide_nagashi_3", "sanrenpuku_box_5"}

    # 1レース上限1,800円にすると安全ガードが発動する
    with pytest.raises(mod.SafetyAbortError):
        mod.build_race_orders(
            payload,
            target_date="2026-12-20",
            buy_mode="main_only",
            sanrenpuku_type="box5",
            check_post_time=False,
            max_per_race_yen=1_800,
            history_dir=tmp_path,
        )


def test_h1_ev_shrinkage_odds_cap_wilson_lcb_and_prob_floor() -> None:
    """H-1: オッズ上限クリップ・確率フロア・raw_oddsベースの対数プール収縮・Wilson LCB精度向上を検証。"""
    from jemi_yosou.strategy.ev_calculator import (
        EvShrinkageConfig,
        compute_shrunk_ticket_ev,
        evaluate_sanrenpuku_box5_ev,
        wilson_lower_bound,
    )

    cfg = EvShrinkageConfig()
    # 1) 極低確率のノイズ票は EV=0.0 に遮断される
    _, ev_noise = compute_shrunk_ticket_ev(0.001, 5000, 300.0, "sanrenpuku", cfg)
    assert ev_noise == 0.0
    _, ev_w_noise = compute_shrunk_ticket_ev(0.01, 5000, 25.0, "wide", cfg)
    assert ev_w_noise == 0.0

    # 2) AI確率 > 市場確率のとき、対数プール収縮により raw EV より厳格に下方収縮される
    p_ai = 0.25
    odds = 8.0
    p_pool, ev_shrunk = compute_shrunk_ticket_ev(p_ai, 5000, odds, "wide", cfg)
    assert 0.0 < ev_shrunk < p_ai * odds
    assert 0.0 < p_pool < p_ai

    # 3) 市場確率はクリップ前の raw_odds から算出されるため、cap超過大穴で EV が水増しされない
    p_at_cap, ev_at_cap = compute_shrunk_ticket_ev(0.02, 5000, 150.0, "sanrenpuku", cfg)
    p_above_cap, ev_above_cap = compute_shrunk_ticket_ev(0.02, 5000, 500.0, "sanrenpuku", cfg)
    assert p_above_cap < p_at_cap
    assert ev_above_cap < ev_at_cap

    # 4) n_trials=5000 の方が n_trials=1000 より Wilson LCB ペナルティが小さく精度が高い
    lcb_1k = wilson_lower_bound(0.10, 1000, z=1.0)
    lcb_5k = wilson_lower_bound(0.10, 5000, z=1.0)
    assert 0.0 < lcb_1k < lcb_5k < 0.10

    # 5) BOX5 で大穴1票(500倍)が暴騰しないこと
    sim = _make_dummy_sim()
    box_odds = {c: 10.0 for c in ["1-2-3", "1-2-4", "1-2-5", "1-3-4", "1-3-5", "1-4-5", "2-3-4", "2-3-5", "2-4-5"]}
    box_odds["3-4-5"] = 500.0
    tickets, pev, _ = evaluate_sanrenpuku_box5_ev(sim, [1, 2, 3, 4, 5], box_odds, unit_yen=100, shrinkage=cfg)
    t_long = next(t for t in tickets if t.combination == "3-4-5")
    assert t_long.odds == 500.0  # 表示用は実オッズ保持
    assert t_long.ev == 0.0  # 確率0の極端な大穴は暴騰せず遮断
    assert pev < 10.0


def test_h1_mc_defaults_and_compact_uint8_ranks() -> None:
    """H-1: デフォルトMC試走回数=5000・min_valid_runners=8・ranks_matrixの省メモリuint8化を検証。"""
    from jemi_yosou.config import load_settings

    settings = load_settings()
    assert settings.simulation.n_trials == 5000
    assert settings.strategy.min_valid_runners == 8

    guard = FeatureRegistryGuard(settings.feature_registry_file)
    sim_engine = Layer4MonteCarloSimulator(guard=guard, track_bias_table=EmpiricalTrackBiasTable())
    assert sim_engine.n_trials == 5000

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
    res = sim_engine.simulate_race("202606050611", "06", "turf", race_df)
    assert res.ranks_matrix.shape == (5000, 8)
    assert res.ranks_matrix.dtype == np.uint8
    assert res.final_win_probs.sum() == pytest.approx(1.0, abs=1e-6)
    assert res.final_place_probs.sum() == pytest.approx(3.0, abs=1e-6)


def test_m1_min_runners_8_and_partial_box5_odds_skip() -> None:
    """M-1: 7頭レースのSKIP統一および3連複10点中1点欠損のSKIP厳格化を検証。"""
    from datetime import datetime, timedelta, timezone

    from jemi_yosou.export.weekend_pipeline import SimulationSnapshot, _compose_outputs_from_snapshot
    from jemi_yosou.strategy.bet_optimizer import build_sanrenpuku_box5_decision

    # 1) 7頭シミュレーション結果は本番 _compose_outputs_from_snapshot でもワイド・BOX5ともに頭数不足で SKIP
    n = 7
    ranks7 = np.tile(np.arange(1, n + 1, dtype=np.uint8), (500, 1))
    sim7 = RaceSimulationResult(
        race_id="202606050507",
        horse_nums=np.arange(1, n + 1, dtype=np.int32),
        horse_ids=[f"H{i}" for i in range(1, n + 1)],
        final_win_probs=np.array([0.30, 0.22, 0.16, 0.12, 0.08, 0.07, 0.05]),
        final_top2_probs=np.array([0.52, 0.42, 0.34, 0.26, 0.19, 0.15, 0.12]),
        final_place_probs=np.array([0.74, 0.62, 0.50, 0.40, 0.30, 0.24, 0.20]),
        traffic_risks=np.zeros(n),
        draw_biases=np.zeros(n),
        running_styles=["SENKO"] * n,
        early_speed_indices=np.linspace(0.2, 0.8, n),
        ranks_matrix=ranks7,
        pace_summary={
            "n_trials": 500,
            "expected_pace": "MIDDLE",
            "pace_distribution": {"SLOW": 0.2, "MIDDLE": 0.6, "HIGH": 0.2},
        },
    )
    snap7 = SimulationSnapshot(
        dates=["2026-12-20"],
        created_at="2026-12-20T01:00:00+00:00",
        race_meta={
            "202606050507": {
                "race_id": "202606050507",
                "race_date": "2026-12-20",
                "venue_code": "06",
                "venue_name": "中山",
                "race_num": 9,
                "race_name": "少頭数テスト",
                "start_time": "14:25",
                "surface": "turf",
                "distance": 1800,
                "is_finished": 0,
            }
        },
        l3_probs_by_race={
            "202606050507": {
                i: (float(sim7.final_win_probs[i - 1]), float(sim7.final_place_probs[i - 1]))
                for i in range(1, n + 1)
            }
        },
        horse_info_by_race={
            "202606050507": {i: {"horse_id": f"H{i}", "horse_name": f"馬{i}"} for i in range(1, n + 1)}
        },
        sim_results={"202606050507": sim7},
        visual_notes_by_race={"202606050507": {}},
    )
    box5_all = ["1-2-3", "1-2-4", "1-2-5", "1-3-4", "1-3-5", "1-4-5", "2-3-4", "2-3-5", "2-4-5", "3-4-5"]
    preds, _ = _compose_outputs_from_snapshot(
        snapshot=snap7,
        odds_map={
            "202606050507": {
                "wide": {"1-2": 8.0, "1-3": 10.0, "1-4": 12.0},
                "sanrenpuku": {c: 120.0 for c in box5_all},
            }
        },
        now_jst=datetime(2026, 12, 20, 10, 0, tzinfo=timezone(timedelta(hours=9))),
    )
    r7 = preds["races"][0]
    assert r7["main_action"] == "SKIP"
    assert r7["wide_nagashi3_bet"]["action"] == "SKIP"
    assert "頭数不足" in (r7["wide_nagashi3_bet"]["skip_reason"] or "")
    assert r7["baseline_bet"]["action"] == "SKIP"
    assert "頭数不足" in (r7["baseline_bet"]["skip_reason"] or "")

    # 2) BOX5 10点中1点だけオッズ欠損 -> any(t.odds <= 0.0) で確実に SKIP
    n8 = 8
    sim8 = RaceSimulationResult(
        race_id="202606050508",
        horse_nums=np.arange(1, n8 + 1, dtype=np.int32),
        horse_ids=[f"H{i}" for i in range(1, n8 + 1)],
        final_win_probs=np.array([0.30, 0.20, 0.14, 0.11, 0.08, 0.07, 0.05, 0.05]),
        final_top2_probs=np.array([0.52, 0.40, 0.30, 0.24, 0.18, 0.14, 0.11, 0.11]),
        final_place_probs=np.array([0.74, 0.60, 0.48, 0.38, 0.28, 0.22, 0.15, 0.15]),
        traffic_risks=np.zeros(n8),
        draw_biases=np.zeros(n8),
        running_styles=["SENKO"] * n8,
        early_speed_indices=np.linspace(0.2, 0.8, n8),
        ranks_matrix=np.tile(np.arange(1, n8 + 1, dtype=np.uint8), (500, 1)),
        pace_summary={
            "n_trials": 500,
            "expected_pace": "MIDDLE",
            "pace_distribution": {"SLOW": 0.2, "MIDDLE": 0.6, "HIGH": 0.2},
        },
    )
    partial_box = {c: 120.0 for c in box5_all[:-1]}  # 3-4-5 だけ欠損
    dec_part = build_sanrenpuku_box5_decision(sim8, partial_box, ev_threshold=1.10, min_runners=8)
    assert dec_part.action == "SKIP"
    assert dec_part.skip_reason and "一部未取得" in dec_part.skip_reason


def test_m1_buy_sokupat_jemi3_accepts_tilted_and_guarded_wide_tickets(tmp_path: Path) -> None:
    """M-1: buy_sokupat_jemi3.py が傾斜配分(400/300/200)および除外後2点(500/400)を正確に読み込むことを検証。"""
    spec = importlib.util.spec_from_file_location("buy_sokupat_jemi3_tilt", str(ROOT / "buy_sokupat_jemi3.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["buy_sokupat_jemi3_tilt"] = mod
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
                "race_name": "傾斜配分テスト",
                "start_time": "15:40",
                "rank": "A",
                "confidence": 75.0,
                "action": "SKIP",
                "main_action": "BUY",
                "box_numbers": [1, 2, 3, 4, 5],
                "wide_nagashi3_bet": {
                    "type": "wide_nagashi_3",
                    "action": "BUY",
                    "axis_horse_num": 1,
                    "partner_horse_nums": [2, 3, 4],
                    "unit_yen": 300,
                    "cost_yen": 900,
                    "expected_value": 1.28,
                    "tickets": [
                        {"bet_type": "wide", "combination": "1-2", "odds": 2.5, "ev": 1.25, "stake_yen": 400},
                        {"bet_type": "wide", "combination": "1-3", "odds": 3.5, "ev": 1.30, "stake_yen": 300},
                        {"bet_type": "wide", "combination": "1-4", "odds": 5.0, "ev": 1.30, "stake_yen": 200},
                    ],
                },
            },
            {
                "race_id": "202606050712",
                "race_date": "2026-12-20",
                "race_no": 12,
                "venue": "中山",
                "race_name": "2点除外テスト",
                "start_time": "16:25",
                "rank": "A",
                "confidence": 72.0,
                "action": "SKIP",
                "main_action": "BUY",
                "box_numbers": [1, 2, 3, 4, 5],
                "wide_nagashi3_bet": {
                    "type": "wide_nagashi_3",
                    "action": "BUY",
                    "axis_horse_num": 1,
                    "partner_horse_nums": [3, 4],
                    "unit_yen": 300,
                    "cost_yen": 900,
                    "expected_value": 1.32,
                    "tickets": [
                        {"bet_type": "wide", "combination": "1-3", "odds": 1.9, "ev": 1.22, "stake_yen": 500},
                        {"bet_type": "wide", "combination": "1-4", "odds": 5.0, "ev": 1.44, "stake_yen": 400},
                    ],
                },
            },
        ],
    }

    _, orders, _ = mod.build_race_orders(
        payload,
        target_date="2026-12-20",
        buy_mode="main_only",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert len(orders) == 2
    o1, o2 = orders
    assert o1.total_yen == 900
    assert o1.points == 3
    assert o1.ticket_stakes == {"1-2": 400, "1-3": 300, "1-4": 200}
    assert o2.total_yen == 900
    assert o2.points == 2
    assert o2.ticket_stakes == {"1-3": 500, "1-4": 400}

