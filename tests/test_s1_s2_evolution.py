"""S-2（買い目ポートフォリオ再編）および S-1（L1特徴量化・レース内相対化）の単体テスト。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from jemi_yosou.features.layer1_intrinsic import parse_margin_to_sec, resolve_canonical_direction
from jemi_yosou.scraper.constants import parse_surface_distance_direction
from jemi_yosou.simulation.monte_carlo import RaceSimulationResult
from jemi_yosou.strategy.bet_optimizer import build_wide_nagashi3_decision

ROOT = Path(__file__).resolve().parents[1]


def _load_buy_mod():
    spec = importlib.util.spec_from_file_location("buy_sokupat_jemi3_s1s2", str(ROOT / "buy_sokupat_jemi3.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["buy_sokupat_jemi3_s1s2"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_8_runner_sim(n_trials: int = 5000) -> RaceSimulationResult:
    horse_nums = np.arange(1, 9, dtype=np.int32)
    horse_ids = [f"H{i}" for i in range(1, 9)]
    # 1番が軸、2・3・4番が相手3頭。1-2と1-3は高的中、1-4も一定的中。
    ranks = np.tile(np.arange(1, 9, dtype=np.uint8), (n_trials, 1))
    # 後半50%では4番が3着内に入り、3番が4着へ
    ranks[n_trials // 2 :, 2] = 4
    ranks[n_trials // 2 :, 3] = 3
    # 20%の試行では4番のみ軸と一緒に好走（2番を5着へ）
    split = int(n_trials * 0.80)
    ranks[split:, 1] = 5
    ranks[split:, 2] = 2

    final_win = np.array([0.36, 0.20, 0.14, 0.12, 0.06, 0.05, 0.04, 0.03], dtype=np.float64)
    final_top2 = np.array([0.62, 0.42, 0.34, 0.28, 0.14, 0.09, 0.06, 0.05], dtype=np.float64)
    final_place = np.array([0.85, 0.68, 0.54, 0.46, 0.20, 0.13, 0.08, 0.06], dtype=np.float64)
    return RaceSimulationResult(
        race_id="202606050911",
        horse_ids=horse_ids,
        horse_nums=horse_nums,
        final_win_probs=final_win,
        final_top2_probs=final_top2,
        final_place_probs=final_place,
        traffic_risks=np.zeros(8, dtype=np.float64),
        draw_biases=np.zeros(8, dtype=np.float64),
        running_styles=["SENKO"] * 8,
        early_speed_indices=np.linspace(0.7, 0.1, 8),
        pace_summary={"n_trials": n_trials, "expected_pace": "MIDDLE"},
        ranks_matrix=ranks,
    )


def test_wide_nagashi3_two_stage_gate_blocks_single_high_ev_when_raw_avg_low() -> None:
    """Stage A: 元3点平均EVが基準未満なら、単発高EV票があっても死に票カット前に即SKIPされる。"""
    sim = _make_8_runner_sim(5000)
    # 1-2 / 1-3 は超低オッズ、1-4 だけ高オッズで単票EV > 1.10 でも3点平均EV < 1.20 のケース
    odds = {"1-2": 1.2, "1-3": 1.3, "1-4": 6.0}
    dec = build_wide_nagashi3_decision(
        sim=sim,
        wide_odds=odds,
        ev_threshold=1.20,
        unit_yen=300,
        min_runners=8,
        min_ticket_ev=1.10,
        use_kelly_tilt=True,
    )
    assert dec.action == "SKIP"
    assert dec.skip_reason is not None
    assert "3点平均EV" in dec.skip_reason
    assert dec.tickets == []


def test_wide_nagashi3_two_stage_gate_cuts_dead_ticket_and_applies_kelly_tilt() -> None:
    """Stage B: 元3点平均EV >= 1.20 を通過後のみ、個別EV < 1.10 の死に票を除外しハーフケリー配分する。"""
    sim = _make_8_runner_sim(5000)
    # 1-2 はEV < 1.10（死に票）、1-3 と 1-4 は高EVで全体平均EV >= 1.20
    odds = {"1-2": 1.5, "1-3": 5.5, "1-4": 9.0}
    dec = build_wide_nagashi3_decision(
        sim=sim,
        wide_odds=odds,
        ev_threshold=1.20,
        unit_yen=300,
        min_runners=8,
        min_ticket_ev=1.10,
        use_kelly_tilt=True,
    )
    assert dec.action == "BUY"
    combos = {t.combination for t in dec.tickets}
    assert "1-2" not in combos
    assert len(dec.tickets) in (1, 2)
    assert all(t.ev >= 1.10 for t in dec.tickets)
    assert all(t.stake_yen >= 100 and t.stake_yen % 100 == 0 for t in dec.tickets)
    assert dec.total_stake_yen == sum(t.stake_yen for t in dec.tickets)


def test_buy_sokupat_jemi3_s2_defaults_and_upset_excluded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-2: buy_sokupat_jemi3.py の新デフォルト(primary/form12)とupset_overlayデフォルト除外を検証。"""
    mod = _load_buy_mod()
    assert mod.DEFAULT_BUY_MODE == "primary"
    assert mod.DEFAULT_SANRENPUKU_TYPE == "form12"

    preds = {
        "prediction_mode": "PRODUCTION",
        "is_production_prediction": True,
        "race_date": "2026-12-27",
        "races": [
            {
                "race_id": "202606050811",
                "race_date": "2026-12-27",
                "race_no": 11,
                "venue": "中山",
                "race_name": "主力テスト",
                "start_time": "15:40",
                "rank": "A",
                "confidence": 80.0,
                "action": "BUY",
                "main_action": "BUY",
                "box_numbers": [1, 2, 3, 4, 5],
                "wide_nagashi3_bet": {
                    "action": "BUY",
                    "axis_horse_num": 1,
                    "partner_horse_nums": [2, 3, 4],
                    "unit_yen": 300,
                    "expected_value": 1.35,
                    "tickets": [
                        {"combination": "1-2", "odds": 4.0, "stake_yen": 300},
                        {"combination": "1-3", "odds": 5.0, "stake_yen": 300},
                        {"combination": "1-4", "odds": 6.0, "stake_yen": 300},
                    ],
                },
                "baseline_bet": {"action": "BUY", "cost_yen": 1000, "expected_value": 1.30},
                "sanrenpuku_form12_bet": {
                    "type": "sanrenpuku_form_12",
                    "action": "BUY",
                    "col1": [1],
                    "col2": [2, 3, 4],
                    "col3": [2, 3, 4, 5, 6, 7],
                    "points": 12,
                    "unit_yen": 100,
                    "cost_yen": 1200,
                    "expected_value": 1.22,
                },
                "optimal_bets": [
                    {
                        "bet_type": "wide",
                        "combination": "8-12",
                        "stake_yen": 500,
                        "ev": 1.50,
                        "source_strategies": ["quant_wide"],
                        "is_quant_bet": True,
                    },
                    {
                        "bet_type": "wide",
                        "combination": "1-15",
                        "stake_yen": 200,
                        "ev": 1.80,
                        "source_strategies": ["upset_overlay"],
                        "is_quant_bet": False,
                        "is_upset_bet": True,
                    },
                ],
                "upset_bets": [
                    {
                        "bet_type": "wide",
                        "combination": "1-15",
                        "stake_yen": 200,
                        "ev": 1.80,
                        "upset_horse_num": 15,
                        "upset_horse_name": "穴馬テスト",
                        "badges": ["展開逆転"],
                    }
                ],
            }
        ],
    }

    # デフォルト primary モード: ★EV厳選ワイド + 3連複7頭12点F のみ（補助①ワイド・BOX5は含まない）
    _, orders, _ = mod.build_race_orders(
        preds,
        target_date="2026-12-27",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert [o.bet_type for o in orders] == ["sanrenpuku_form_12", "quant_wide"]
    assert sum(o.total_yen for o in orders) == 1700

    # CLI デフォルトは upset_bets を除外、--include-upset-bets 指定時のみ含む
    captured: list = []
    monkeypatch.setattr(mod, "load_json_source", lambda _src: preds)
    monkeypatch.setattr(mod, "print_plan_summary", lambda plan: captured.append(plan))

    rc_default = mod.main(["--mode", "races", "--date", "2026-12-27", "--ignore-post-time", "--simulate-only"])
    assert rc_default == 0
    assert len(captured[-1].upset_orders) == 0

    rc_inc = mod.main(
        ["--mode", "races", "--date", "2026-12-27", "--include-upset-bets", "--ignore-post-time", "--simulate-only"]
    )
    assert rc_inc == 0
    assert len(captured[-1].upset_orders) == 1
    assert captured[-1].upset_orders[0].combination == "1-15"


def test_parse_margin_to_sec() -> None:
    assert parse_margin_to_sec("同着") == 0.0
    assert parse_margin_to_sec("ハナ") == 0.02
    assert parse_margin_to_sec("アタマ") == 0.05
    assert parse_margin_to_sec("クビ") == 0.08
    assert parse_margin_to_sec("1/2") == 0.10
    assert parse_margin_to_sec("3/4") == 0.14
    assert parse_margin_to_sec("1.1/4") == pytest.approx(1.25 * 0.175, abs=1e-4)
    assert parse_margin_to_sec("大") == 2.50
    assert parse_margin_to_sec("2") == pytest.approx(2.0 * 0.175, abs=1e-4)
    assert parse_margin_to_sec("3.5") == pytest.approx(3.5 * 0.175, abs=1e-4)
    assert parse_margin_to_sec("") is None
    assert parse_margin_to_sec(None) is None


def test_resolve_canonical_direction_and_constants_no_false_positive() -> None:
    assert resolve_canonical_direction("新潟", "turf", 1000, "right") == "straight"
    assert resolve_canonical_direction("新潟", "turf", 1600, "straight") == "left"
    assert resolve_canonical_direction("東京", "turf", 2400, "straight") == "left"
    assert resolve_canonical_direction("中京", "dirt", 1800, None) == "left"
    assert resolve_canonical_direction("中山", "turf", 2500, "straight") == "right"
    assert resolve_canonical_direction("阪神", "turf", 1600, None) == "right"
    assert resolve_canonical_direction("京都", "dirt", 1900, None) == "right"
    assert resolve_canonical_direction("不明", "turf", 1600, "left") == "left"
    assert resolve_canonical_direction("不明", "turf", 1600, None) == "unknown"

    # 「直」単体マッチ誤爆が修正され、「直線」のみ straight になること
    assert parse_surface_distance_direction("芝右2000m (直)") == ("turf", 2000, "right")
    assert parse_surface_distance_direction("芝1000m 直線") == ("turf", 1000, "straight")
    assert parse_surface_distance_direction("芝左1600m") == ("turf", 1600, "left")
    assert parse_surface_distance_direction("ダ右1800m") == ("dirt", 1800, "right")


def test_primary_ev_threshold_defaults_and_resolvers() -> None:
    from jemi_yosou.config import load_settings
    from jemi_yosou.export.performance_exporter import (
        _resolve_backtest_form12_threshold,
        _resolve_backtest_wide_ev_threshold,
    )

    settings = load_settings()
    assert settings.strategy.wide_ev_threshold == pytest.approx(1.20)
    assert settings.strategy.sanrenpuku_form12_ev_threshold == pytest.approx(1.15)
    assert settings.strategy.sanrenpuku_box5_ev_threshold == pytest.approx(1.10)
    assert settings.strategy.wide_nagashi3_ev_threshold == pytest.approx(1.20)

    # 新スキーマ（primary_strategies あり）
    bt_new = {
        "walk_forward_summary": {
            "primary_strategies": [
                {"strategy": "wide_ev", "ev_threshold": 1.20},
                {"strategy": "sanrenpuku_form12_ev_l3_place", "ev_threshold": 1.15},
            ]
        },
        "strategy_matrix": [],
    }
    assert _resolve_backtest_wide_ev_threshold(bt_new) == pytest.approx(1.20)
    assert _resolve_backtest_form12_threshold(bt_new) == pytest.approx(1.15)

    # 旧スキーマ（primary_strategies なし、1.25 / 1.10 のみ）のフォールバック互換
    bt_legacy = {
        "walk_forward_summary": {},
        "strategy_matrix": [
            {
                "strategy": "wide_ev",
                "ev_threshold": 1.25,
                "equity_curve": [
                    {"date": "2026-12-05", "buy_races": 1, "hit_races": 0, "stake_yen": 1000, "return_yen": 0}
                ],
            },
            {
                "strategy": "sanrenpuku_form12_ev_l3_place",
                "ev_threshold": 1.10,
                "equity_curve": [
                    {"date": "2026-12-05", "buy_races": 1, "hit_races": 0, "stake_yen": 1200, "return_yen": 0}
                ],
            },
        ],
    }
    assert _resolve_backtest_wide_ev_threshold(bt_legacy) == pytest.approx(1.25)
    assert _resolve_backtest_form12_threshold(bt_legacy) == pytest.approx(1.10)

