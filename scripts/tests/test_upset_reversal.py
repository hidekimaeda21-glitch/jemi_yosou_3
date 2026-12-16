"""過去同条件展開照合・展開逆転穴馬抽出・L2狙い目条件一致・ヒモ専用EV買い目・buy_sokupat_jemi3統合テスト。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jemi_yosou.config import Layer2VisualConfig, load_settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.features.layer2_visual import VisualFeatureStore
from jemi_yosou.features.registry_guard import FeatureRegistryGuard, OrthogonalityViolationError
from jemi_yosou.simulation.course_history import (
    CoursePaceHistoryAnalyzer,
    CoursePacePattern,
    HorseReversalEvidence,
    HorseReversalEvidenceExtractor,
)
from jemi_yosou.simulation.monte_carlo import Layer4MonteCarloSimulator, MonteCarloParams
from jemi_yosou.strategy.upset_strategy import build_upset_overlay_bets, extract_upset_candidates

ROOT = Path(__file__).resolve().parents[1]


def _seed_course_history_db(db_path: Path) -> DatabaseRepository:
    repo = DatabaseRepository(db_path)
    # 過去10レース：東京芝1600mで差し決着8R（うち単勝15倍以上の穴差し4R）
    # 対象日(2026-12-13)と同日・未来のレースも仕込んでリークゼロを検証
    with repo.transaction() as conn:
        for i in range(1, 13):
            r_date = f"2026-10-{i:02d}" if i <= 10 else ("2026-12-13" if i == 11 else "2026-12-20")
            rid = f"20260504{i:04d}"
            conn.execute(
                """
                INSERT INTO races (
                    race_id, race_date, venue_code, venue_name, race_num, race_name,
                    surface, distance, track_condition, field_size, is_finished, updated_at
                ) VALUES (?, ?, '05', '東京', 11, ?, 'turf', 1600, '良', 12, 1, '2026-12-01T00:00:00Z');
                """,
                (rid, r_date, f"テスト東京マイル{i}"),
            )
            # i <= 10 は差し上位（通過率 > 0.40）、i >= 11（当日・未来）は極端な先行独占にしてリーク検知可能にする
            for h in range(1, 7):
                hid = f"20220000{h:02d}"
                if i <= 10:
                    # 1〜3着は後方差し、4〜6着は先行
                    corner = "10-10-9-8" if h <= 3 else "1-1-2-3"
                    odds = 25.0 if (h == 3 and i <= 5) else (3.5 + h)
                    l3f = 33.2 + 0.3 * (h - 1) if h <= 3 else 35.5 + 0.2 * h
                else:
                    # 未来レースでは先行馬が1〜3着独占
                    corner = "1-1-1-1"
                    odds = 2.0
                    l3f = 33.0
                conn.execute(
                    """
                    INSERT INTO race_entries (
                        race_id, horse_id, frame_num, horse_num, horse_name,
                        finish_pos, last_3f, corner_positions, win_odds, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-12-01T00:00:00Z');
                    """,
                    (rid, hid, (h % 8) + 1, h, f"テスト馬{h}", h, l3f, corner, odds),
                )

        # スロー前残りコース（中山ダ1200m 6レース）
        for i in range(1, 7):
            rid = f"20260604{i:04d}"
            conn.execute(
                """
                INSERT INTO races (
                    race_id, race_date, venue_code, venue_name, race_num, race_name,
                    surface, distance, track_condition, field_size, is_finished, updated_at
                ) VALUES (?, ?, '06', '中山', 10, ?, 'dirt', 1200, '良', 12, 1, '2026-12-01T00:00:00Z');
                """,
                (rid, f"2026-11-{i:02d}", f"テスト中山ダート{i}"),
            )
            for h in range(1, 4):
                conn.execute(
                    """
                    INSERT INTO race_entries (
                        race_id, horse_id, frame_num, horse_num, horse_name,
                        finish_pos, last_3f, corner_positions, win_odds, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-12-01T00:00:00Z');
                    """,
                    (rid, f"20229900{h:02d}", h, h, f"先行馬{h}", h, 36.8, "1-1-2", 4.0),
                )

        # 前走着順5着だが上がり最速（33.0）の救済対象馬を 2026-12-01 に登録
        conn.execute(
            """
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name,
                surface, distance, track_condition, field_size, is_finished, updated_at
            ) VALUES (
                '202605059999', '2026-12-01', '05', '東京', 10, '前走脚余し戦',
                'turf', 1600, '良', 12, 1, '2026-12-01T00:00:00Z'
            );
            """
        )
        conn.execute(
            """
            INSERT INTO race_entries (
                race_id, horse_id, frame_num, horse_num, horse_name,
                finish_pos, last_3f, corner_positions, win_odds, updated_at
            ) VALUES
                ('202605059999', '2022000001', 1, 1, 'テスト馬1', 5, 32.9, '11-11-10-9', 22.0, '2026-12-01T00:00:00Z'),
                ('202605059999', '2022000002', 2, 2, 'テスト馬2', 1, 34.1, '2-2-2-2', 3.0, '2026-12-01T00:00:00Z');
            """
        )
    return repo


def test_course_pace_history_leak_zero_and_classification(tmp_path: Path) -> None:
    repo = _seed_course_history_db(tmp_path / "hist.db")
    analyzer = CoursePaceHistoryAnalyzer(repo)

    # 対象日 2026-12-13 より前（10R+1R=11R）のみ参照し、12-13当日や12-20未来レースは一切含まない
    tokyo_pat = analyzer.analyze_course_pattern(
        target_race_date="2026-12-13",
        venue_code="05",
        venue_name="東京",
        surface="turf",
        distance=1600,
        track_condition="良",
    )
    assert tokyo_pat.sample_races == 11
    assert tokyo_pat.pattern_code == "HIGH_PACE_ATTRITION"
    assert tokyo_pat.closer_top3_rate > 0.70
    assert tokyo_pat.upset_closer_rate > 0.35

    nakayama_pat = analyzer.analyze_course_pattern(
        target_race_date="2026-12-13",
        venue_code="06",
        venue_name="中山",
        surface="dirt",
        distance=1200,
        track_condition="良",
    )
    assert nakayama_pat.sample_races == 6
    assert nakayama_pat.pattern_code == "SLOW_PACE_FRONT"
    assert nakayama_pat.front_top3_rate >= 0.90


def test_horse_reversal_evidence_extractor_leak_zero(tmp_path: Path) -> None:
    repo = _seed_course_history_db(tmp_path / "hist.db")
    extractor = HorseReversalEvidenceExtractor(repo)

    ev = extractor.extract_for_horse(
        horse_id="2022000001",
        target_race_date="2026-12-13",
        venue_name="東京",
        surface="turf",
        distance=1600,
    )
    assert ev.same_cond_top2_count >= 1
    assert ev.same_cond_fast3f_count >= 1
    assert ev.prev_loss_fast3f is True
    assert ev.prev_slow_stuck_closer is True
    assert ev.prev_finish_pos == 5
    assert ev.prev_last3f_rank == 1
    assert ev.has_same_cond_backing is True


def test_layer2_visual_target_condition_match_and_decay(tmp_path: Path) -> None:
    vf_path = tmp_path / "horse_features.json"
    vf_path.write_text(
        json.dumps(
            {
                "schema_version": "3.0",
                "entries": [
                    {
                        "horse_id": "2022100001",
                        "horse_name": "特注差し馬",
                        "note_date": "2026-11-20",
                        "trouble_score": 2.0,
                        "wide_loss_score": 1.5,
                        "spare_energy_score": 1.0,
                        "bias_against_score": 0.0,
                        "negative_flag_score": 0.0,
                        "memo": "直線ドン詰まりで脚余し、東京替わりで狙い",
                        "target_conditions": {
                            "venues": ["東京"],
                            "surfaces": ["turf"],
                            "distance_min": 1600,
                            "distance_max": 2000,
                            "track_conditions": ["良", "稍重"],
                            "expected_pace": "HIGH",
                            "tags": ["直線長い"],
                        },
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = VisualFeatureStore(vf_path, Layer2VisualConfig())

    # 全条件一致（60日以内 -> 100%ディケイ）
    hit = store.evaluate_condition_match(
        horse_id="2022100001",
        target_race_date="2026-12-13",
        venue_name="東京",
        surface="turf",
        distance=1800,
        track_condition="良",
        expected_pace="HIGH",
    )
    assert hit["matched"] is True
    assert hit["match_boost_score"] >= 0.8
    assert hit["decay_weight"] == 1.0
    assert any("東京" in r for r in hit["matched_reasons"])

    # 競馬場不一致 -> matched=False
    miss = store.evaluate_condition_match(
        horse_id="2022100001",
        target_race_date="2026-12-13",
        venue_name="中山",
        surface="turf",
        distance=1800,
        track_condition="良",
        expected_pace="HIGH",
    )
    assert miss["matched"] is False
    assert miss["match_boost_score"] == 0.0

    # 未来リーク遮断（note_date >= target_race_date は完全無視）
    leak_check = store.evaluate_condition_match(
        horse_id="2022100001",
        target_race_date="2026-11-20",
        venue_name="東京",
        surface="turf",
        distance=1800,
        track_condition="良",
        expected_pace="HIGH",
    )
    assert leak_check["matched"] is False
    assert leak_check["decay_weight"] == 0.0

    # 91日以降ディケイ0%
    expired = store.evaluate_condition_match(
        horse_id="2022100001",
        target_race_date="2027-03-01",
        venue_name="東京",
        surface="turf",
        distance=1800,
        track_condition="良",
        expected_pace="HIGH",
    )
    assert expired["matched"] is False
    assert expired["decay_weight"] == 0.0


def test_layer4_mc_reversal_and_l2_match_boost_preserve_orthogonality_and_axioms() -> None:
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)

    # レジストリ直交監査は重複ゼロのままPASSすること
    audit = guard.audit_zero_overlap()
    assert audit["passed"] is True

    # L4新規変数をL3入力へ混ぜようとしたら直交性違反例外を投げること
    with pytest.raises(OrthogonalityViolationError):
        guard.validate_layer3_inputs(["l1_age", "l4_same_cond_fast3f_flag"])
    with pytest.raises(OrthogonalityViolationError):
        guard.validate_layer3_inputs(["l1_age", "l4_l2_cond_match_boost"])

    # 先行馬4頭（ハイペース誘発）＋差し穴馬2頭（うち1頭に同条件上がり最速＆L2特注一致）
    n = 8
    win_p = np.array([0.22, 0.18, 0.16, 0.14, 0.075, 0.075, 0.075, 0.075])
    base_df = pd.DataFrame(
        {
            "race_id": ["R1"] * n,
            "horse_id": [f"H{i}" for i in range(1, n + 1)],
            "l4_horse_num": list(range(1, n + 1)),
            "l4_frame_num": list(range(1, n + 1)),
            "l4_early_speed_index": [0.10, 0.15, 0.20, 0.25, 0.75, 0.78, 0.80, 0.82],
            "l4_running_style": ["NIGE", "NIGE", "SENKO", "SENKO", "SASHI", "SASHI", "OIKOMI", "OIKOMI"],
            "l4_field_size": [n] * n,
            "l3_latent_ability": np.log(win_p),
            "l3_base_win_prob": win_p,
            "l3_base_place_prob": [0.55, 0.48, 0.44, 0.40, 0.28, 0.28, 0.28, 0.28],
            "l4_same_cond_fast3f_flag": [0.0] * n,
            "l4_l2_cond_match_boost": [0.0] * n,
        }
    )
    boosted_df = base_df.copy()
    # 7番（後方差し）に同条件上がり最速フラグ＋L2狙い目一致ブーストを付与
    boosted_df.loc[6, "l4_same_cond_fast3f_flag"] = 1.0
    boosted_df.loc[6, "l4_l2_cond_match_boost"] = 1.0

    params = MonteCarloParams(
        beta_pace=0.15,
        beta_draw=0.0,
        beta_traffic=0.0,
        gumbel_scale=1.0,
        beta_reversal=0.35,
        beta_l2_match=0.30,
    )
    sim = Layer4MonteCarloSimulator(guard=guard, params=params, n_trials=2000, random_seed=42)
    res_base = sim.simulate_race("R1", "05", "turf", base_df, course_attrition_index=0.80)
    res_boost = sim.simulate_race("R1", "05", "turf", boosted_df, course_attrition_index=0.80)

    # 確率公理厳守（1着和=1.0、3着内和=3.0）
    assert np.isclose(res_boost.final_win_probs.sum(), 1.0, atol=1e-6)
    assert np.isclose(res_boost.final_place_probs.sum(), 3.0, atol=1e-6)
    # 7番の勝率・3着内確率がブーストなしより明確に上昇すること
    assert res_boost.final_win_probs[6] > res_base.final_win_probs[6]
    assert res_boost.final_place_probs[6] > res_base.final_place_probs[6]


def test_upset_candidate_extraction_and_himo_only_ev_filter() -> None:
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    n = 10
    win_p = np.array([0.28, 0.18, 0.14, 0.11, 0.09, 0.06, 0.05, 0.04, 0.03, 0.02])
    df = pd.DataFrame(
        {
            "race_id": ["R_UPSET"] * n,
            "horse_id": [f"H{i}" for i in range(1, n + 1)],
            "l4_horse_num": list(range(1, n + 1)),
            "l4_frame_num": [1, 2, 3, 4, 5, 6, 7, 8, 8, 8],
            "l4_early_speed_index": [0.12, 0.18, 0.22, 0.28, 0.35, 0.72, 0.78, 0.82, 0.85, 0.88],
            "l4_running_style": [
                "NIGE",
                "NIGE",
                "SENKO",
                "SENKO",
                "SENKO",
                "SASHI",
                "SASHI",
                "OIKOMI",
                "OIKOMI",
                "OIKOMI",
            ],
            "l4_field_size": [n] * n,
            "l3_latent_ability": np.log(win_p),
            "l3_base_win_prob": win_p,
            "l3_base_place_prob": [0.65, 0.50, 0.42, 0.36, 0.30, 0.22, 0.19, 0.15, 0.12, 0.09],
            "l4_same_cond_fast3f_flag": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            "l4_l2_cond_match_boost": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        }
    )
    sim = Layer4MonteCarloSimulator(guard=guard, n_trials=2000, random_seed=7).simulate_race(
        "R_UPSET", "05", "turf", df, course_attrition_index=0.80
    )
    course_pat = CoursePacePattern(
        venue_code="05",
        venue_name="東京",
        surface="turf",
        distance=1600,
        track_condition="良",
        sample_races=20,
        pattern_code="HIGH_PACE_ATTRITION",
        pattern_label="ハイペース消耗戦・差し台頭傾向",
        front_top3_rate=0.35,
        closer_top3_rate=0.65,
        upset_closer_rate=0.35,
        attrition_index=0.72,
        summary_text="テスト消耗戦",
    )
    horse_info = {
        i: {"horse_name": f"馬{i}", "win_odds": o}
        for i, o in enumerate([2.5, 4.0, 6.5, 9.0, 12.0, 22.0, 35.0, 40.0, 50.0, 95.0], start=1)
    }
    tansho_odds = {str(i): info["win_odds"] for i, info in horse_info.items()}

    # 6番：同条件上がり最速＋前走脚余し / 7番：L2特注一致＋同条件連対 / 8番：能力裏付けなし大穴（除外されるべき）
    evid = {
        6: HorseReversalEvidence("H6", 2, 1, True, True, 6, 1, 1),
        7: HorseReversalEvidence("H7", 1, 1, False, False, 4, 2, 2),
        8: HorseReversalEvidence("H8", 0, 0, True, True, 8, 2, None),  # 同条件裏付け0 -> 除外
    }
    l2_match = {
        7: {
            "matched": True,
            "match_boost_score": 1.0,
            "matched_reasons": ["競馬場一致(東京)", "展開一致(HIGH)"],
            "tags": ["外差し"],
            "memo": "東京替わりで激走期待",
            "has_positive_visual_flag": True,
            "decay_weight": 1.0,
        }
    }

    cands = extract_upset_candidates(
        sim=sim,
        course_pattern=course_pat,
        horse_info_map=horse_info,
        tansho_odds=tansho_odds,
        evidence_by_hnum=evid,
        l2_match_by_hnum=l2_match,
        max_candidates=2,
    )
    picked_nums = [c.horse_num for c in cands]
    assert len(cands) == 2
    assert set(picked_nums) == {6, 7}
    assert 8 not in picked_nums  # 能力裏付けなしの単なる大穴は確実に除外
    assert 1 not in picked_nums  # 本命軸は穴馬に入らない

    c7 = next(c for c in cands if c.horse_num == 7)
    assert "L2映像メモ一致" in c7.badges

    # オッズ設定：ワイド1-6は高EV（採用）、ワイド1-7は低オッズでEV<1.5（除外）、3連複1-2-6は高EV（採用）
    wide_odds = {"1-6": 22.0, "1-7": 2.0}
    sanren_odds = {"1-2-6": 120.0, "1-3-6": 10.0, "1-2-7": 150.0}

    bets = build_upset_overlay_bets(
        sim=sim,
        upset_candidates=cands,
        box5_numbers=[1, 2, 3, 4, 5],
        wide_odds=wide_odds,
        sanrenpuku_odds=sanren_odds,
        ev_threshold=1.50,
    )
    assert len(bets) >= 1
    assert all(b.bet_type in {"wide", "sanrenpuku"} for b in bets)
    assert all(b.ev >= 1.50 for b in bets)
    assert all(b.stake_yen <= 200 for b in bets)
    assert all(b.combination != "1-7" for b in bets)  # 低EVは除外


def test_buy_sokupat_jemi3_upset_orders_and_safety_guards(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("buy_sokupat_jemi3_test", str(ROOT / "buy_sokupat_jemi3.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["buy_sokupat_jemi3_test"] = mod
    spec.loader.exec_module(mod)

    payload = {
        "prediction_mode": "PRODUCTION",
        "is_production_prediction": True,
        "race_date": "2026-12-13",
        "races": [
            {
                "race_date": "2026-12-13",
                "race_no": 11,
                "venue": "中山",
                "race_name": "テスト重賞",
                "start_time": "15:40",
                "rank": "A",
                "confidence": 75.0,
                "action": "BUY",
                "box_numbers": [1, 2, 3, 4, 5],
                "race_id": "202606050411",
                "upset_bets": [
                    {
                        "bet_type": "wide",
                        "combination": "1-12",
                        "role": "wide_osae",
                        "upset_horse_num": 12,
                        "upset_horse_name": "穴差し号",
                        "ev": 2.15,
                        "stake_yen": 200,
                        "badges": ["展開逆転穴", "上がり最速実績"],
                        "reason": "ハイペース想定＋同条件上がり1位実績によりワイド相手(200円抑え)に追加",
                    },
                    {
                        # 許可外券種（単勝）は自動ブロックされるべき
                        "bet_type": "tansho",
                        "combination": "12",
                        "ev": 3.0,
                        "stake_yen": 200,
                    },
                    {
                        # 金額上限超過（500円 > 200円）は自動ブロックされるべき
                        "bet_type": "sanrenpuku",
                        "combination": "1-2-12",
                        "ev": 2.5,
                        "stake_yen": 500,
                    },
                    {
                        # EV不足（1.20 < 1.50）は自動除外されるべき
                        "bet_type": "sanrenpuku",
                        "combination": "1-3-12",
                        "ev": 1.20,
                        "stake_yen": 100,
                    },
                ],
            }
        ],
    }

    rdate, u_orders, sk = mod.build_upset_orders(
        payload,
        target_date="2026-12-13",
        min_ev=1.50,
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert rdate == "2026-12-13"
    assert len(u_orders) == 1
    assert u_orders[0].combination == "1-12"
    assert u_orders[0].stake_yen == 200
    assert len(sk) == 3  # tansho / 500円 / EV1.20 の3件が安全スキップ

    plan = mod.ExecutionPlan(
        mode="races",
        dry_run=True,
        target_date="2026-12-13",
        upset_orders=u_orders,
    )
    assert plan.total_budget_yen == 200
