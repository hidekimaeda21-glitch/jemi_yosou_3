"""3連複7頭12点フォーメーション・EV厳選ワイド自動購入・重複ガードの単体テスト。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.performance_exporter import export_performance_history
from jemi_yosou.simulation.monte_carlo import RaceSimulationResult
from jemi_yosou.strategy.bet_optimizer import (
    build_sanrenpuku_form12_decision,
    select_sanrenpuku_form12_groups,
)
from jemi_yosou.strategy.ev_calculator import (
    build_sanrenpuku_form12_combos,
    evaluate_sanrenpuku_form12_ev,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_buy_mod():
    spec = importlib.util.spec_from_file_location("buy_sokupat_jemi3_test", str(ROOT / "buy_sokupat_jemi3.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["buy_sokupat_jemi3_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_dummy_sim(n_trials: int = 1000) -> RaceSimulationResult:
    horse_nums = list(range(1, 11))
    horse_ids = [f"H{i:02d}" for i in horse_nums]
    base_rank = np.arange(1, 11, dtype=np.int16)
    ranks = np.tile(base_rank, (n_trials, 1))
    # 半分の試走で 1,2,7 が3着内（フォーメーション的中・BOX5不的中）
    ranks[n_trials // 2 :, 0] = 1
    ranks[n_trials // 2 :, 1] = 2
    ranks[n_trials // 2 :, 6] = 3
    ranks[n_trials // 2 :, 2] = 4
    ranks[n_trials // 2 :, 3] = 5
    ranks[n_trials // 2 :, 4] = 6
    ranks[n_trials // 2 :, 5] = 7
    place_probs = np.array([0.80, 0.70, 0.55, 0.50, 0.40, 0.35, 0.30, 0.15, 0.10, 0.05])
    win_probs = place_probs / place_probs.sum()
    return RaceSimulationResult(
        race_id="202612270609",
        horse_nums=horse_nums,
        horse_ids=horse_ids,
        ranks_matrix=ranks,
        final_win_probs=win_probs,
        final_top2_probs=np.minimum(place_probs * 0.7, 1.0),
        final_place_probs=place_probs,
        running_styles=["SENKO"] * 10,
        early_speed_indices=np.linspace(0.8, 0.2, 10),
        traffic_risks=np.zeros(10),
        draw_biases=np.zeros(10),
        pace_summary={"n_trials": n_trials, "expected_pace": "MIDDLE"},
    )


def test_form12_combos_hit_prob_ev_and_partial_odds_guard() -> None:
    sim = _make_dummy_sim(1000)
    c1, c2, c3 = select_sanrenpuku_form12_groups(sim)
    assert c1 == [1]
    assert c2 == [2, 3, 4]
    assert c3 == [2, 3, 4, 5, 6, 7]

    combos = build_sanrenpuku_form12_combos(c1, c2, c3)
    assert len(combos) == 12
    # 1-2-7 は的中対象、1-5-6 は不的中対象
    assert (1, 2, 7) in combos
    assert (1, 5, 6) not in combos

    hit_prob = sim.estimate_sanrenpuku_form12_hit_prob(c1, c2, c3)
    assert abs(hit_prob - 1.0) < 1e-6

    full_odds = {f"{a}-{b}-{c}": 120.0 for a, b, c in combos}
    tickets, pev, hprob = evaluate_sanrenpuku_form12_ev(sim, c1, c2, c3, full_odds, unit_yen=100)
    assert len(tickets) == 12
    assert sum(t.stake_yen for t in tickets) == 1200
    assert pev > 0.0
    assert abs(hprob - 1.0) < 1e-6

    # 全オッズ揃い & 十分高オッズ -> BUY (1,200円)
    dec_buy = build_sanrenpuku_form12_decision(sim, full_odds, ev_threshold=1.10, min_runners=8)
    assert dec_buy.action == "BUY"
    assert dec_buy.total_stake_yen == 1200
    assert len(dec_buy.tickets) == 12

    # 1点だけオッズ欠損 -> SKIP（厳格ガード）
    partial_odds = dict(full_odds)
    partial_odds.pop("1-2-7")
    dec_skip = build_sanrenpuku_form12_decision(sim, partial_odds, ev_threshold=1.10, min_runners=8)
    assert dec_skip.action == "SKIP"
    assert "一部未取得" in (dec_skip.skip_reason or "")


def test_performance_exporter_settles_sanrenpuku_form12_and_refund(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    repo = DatabaseRepository(tmp_path / "f12.db")
    with repo.transaction() as conn:
        conn.execute(
            """
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name,
                surface, distance, field_size, is_finished, updated_at
            ) VALUES (
                '202606050809', '2026-12-27', '06', '中山', 9, 'フォームテスト',
                'turf', 2000, 10, 1, '2026-12-27T10:00:00Z'
            );
            """
        )
        for hn in range(1, 11):
            fs = "取消" if hn == 7 else ""
            fp = None if hn == 7 else hn
            conn.execute(
                """
                INSERT INTO race_entries (
                    race_id, horse_id, frame_num, horse_num, horse_name, finish_pos, finish_status, updated_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, '2026-12-27T10:00:00Z');
                """,
                ("202606050809", f"H{hn}", hn, f"馬{hn}", fp, fs),
            )
        conn.execute(
            """
            INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
            VALUES ('202606050809', 'sanrenpuku', '1-2-3', 2800, 5, '2026-12-27T10:00:00Z');
            """
        )

    # 7番が取消 -> 1-2-7, 1-3-7, 1-4-7 の3点が返還（300円）、有効9点=900円、1-2-3的中=2,800円
    (docs_dir / "predictions.json").write_text(
        json.dumps(
            {
                "is_production_prediction": True,
                "races": [
                    {
                        "race_id": "202606050809",
                        "race_date": "2026-12-27",
                        "action": "SKIP",
                        "box_numbers": [1, 2, 3, 4, 5],
                        "sanrenpuku_form12_bet": {
                            "type": "sanrenpuku_form_12",
                            "action": "BUY",
                            "col1": [1],
                            "col2": [2, 3, 4],
                            "col3": [2, 3, 4, 5, 6, 7],
                            "unit_yen": 100,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    export_performance_history(docs_dir=docs_dir, repo=repo)
    perf = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    rec_map = {(r["date"], r["category"]): r for r in perf["daily_records"]}
    f12 = rec_map[("2026-12-27", "sanrenpuku_form12")]
    assert f12["buy_races"] == 1 and f12["hit_races"] == 1
    assert f12["stake_yen"] == 900
    assert f12["refund_yen"] == 300
    assert f12["return_yen"] == 2800


def test_buy_sokupat_ev_only_both_dedup_and_form12(tmp_path: Path) -> None:
    mod = _load_buy_mod()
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
                "race_name": "有馬記念",
                "start_time": "15:40",
                "rank": "A",
                "confidence": 75.0,
                "action": "BUY",
                "main_action": "BUY",
                "box_numbers": [1, 2, 3, 4, 5],
                "wide_nagashi3_bet": {
                    "action": "BUY",
                    "axis_horse_num": 1,
                    "partner_horse_nums": [2, 3, 4],
                    "unit_yen": 300,
                    "expected_value": 1.32,
                    "tickets": [
                        {"combination": "1-2", "odds": 4.0, "stake_yen": 300},
                        {"combination": "1-3", "odds": 5.0, "stake_yen": 300},
                        {"combination": "1-4", "odds": 6.0, "stake_yen": 300},
                    ],
                },
                "baseline_bet": {"action": "BUY", "cost_yen": 1000, "expected_value": 1.25},
                "sanrenpuku_form12_bet": {
                    "type": "sanrenpuku_form_12",
                    "action": "BUY",
                    "col1": [1],
                    "col2": [2, 3, 4],
                    "col3": [2, 3, 4, 5, 6, 7],
                    "points": 12,
                    "unit_yen": 100,
                    "cost_yen": 1200,
                    "expected_value": 1.18,
                },
                "optimal_bets": [
                    # メイン①と重複 -> both モードで自動除外されるべき
                    {
                        "bet_type": "wide",
                        "combination": "1-2",
                        "stake_yen": 500,
                        "ev": 1.40,
                        "source_strategies": ["quant_wide"],
                        "is_quant_bet": True,
                    },
                    # 非重複 -> both / ev_only 両方で採用されるべき
                    {
                        "bet_type": "wide",
                        "combination": "8-12",
                        "stake_yen": 500,
                        "ev": 1.55,
                        "source_strategies": ["quant_wide"],
                        "is_quant_bet": True,
                    },
                    # 展開穴のみ -> quant_wide 対象外
                    {
                        "bet_type": "wide",
                        "combination": "1-15",
                        "stake_yen": 200,
                        "ev": 1.65,
                        "source_strategies": ["upset_overlay"],
                        "is_quant_bet": False,
                        "is_upset_bet": True,
                    },
                ],
            }
        ],
    }

    # 1) main_only + form12
    _, o_main_f12, _ = mod.build_race_orders(
        preds,
        target_date="2026-12-27",
        buy_mode="main_only",
        sanrenpuku_type="form12",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert [o.bet_type for o in o_main_f12] == ["wide_nagashi_3", "sanrenpuku_form_12"]
    assert o_main_f12[1].points == 12 and o_main_f12[1].total_yen == 1200
    assert sum(o.total_yen for o in o_main_f12) == 2100

    # 2) ev_only（メイン①・②なし、展開穴なし、1-2 と 8-12 の両方を抽出）
    _, o_ev, _ = mod.build_race_orders(
        preds,
        target_date="2026-12-27",
        buy_mode="ev_only",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert len(o_ev) == 1
    assert o_ev[0].bet_type == "quant_wide"
    assert o_ev[0].combinations == ["1-2", "8-12"]
    assert o_ev[0].total_yen == 1000

    # 3) both + form12（メイン①と重複する 1-2 を自動除外し 8-12 のみ追加）
    _, o_both, sk_both = mod.build_race_orders(
        preds,
        target_date="2026-12-27",
        buy_mode="both",
        sanrenpuku_type="form12",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert [o.bet_type for o in o_both] == ["wide_nagashi_3", "sanrenpuku_form_12", "quant_wide"]
    ev_in_both = o_both[2]
    assert ev_in_both.combinations == ["8-12"]
    assert ev_in_both.total_yen == 500
    assert any("二重購入防止除外" in s and "1-2" in s for s in sk_both)
    assert sum(o.total_yen for o in o_both) == 2600
