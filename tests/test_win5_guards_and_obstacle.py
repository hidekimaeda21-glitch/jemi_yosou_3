"""WIN5未充足安全ガード・障害戦市場勝率フォールバック・少頭数WIN5保持・TS最適化整合の単体テスト。"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from jemi_yosou.export.json_exporter import CompatiblePredictionsDocument, CompatibleWin5Document
from jemi_yosou.export.weekend_pipeline import (
    OBSTACLE_FALLBACK_LABEL,
    SimulationSnapshot,
    _compose_outputs_from_snapshot,
)
from jemi_yosou.simulation.monte_carlo import RaceSimulationResult
from jemi_yosou.strategy.win5_engine import (
    _optimize_leg_counts,
    build_win5_payload,
    compute_market_fallback_win_probs,
    optimize_win5_for_max_points,
)

ROOT = Path(__file__).resolve().parents[1]
JST = timezone(timedelta(hours=9))


def _load_sokupat_mod():
    spec = importlib.util.spec_from_file_location("buy_sokupat_jemi3", str(ROOT / "buy_sokupat_jemi3.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["buy_sokupat_jemi3"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_sim(race_id: str, n_runners: int = 8) -> RaceSimulationResult:
    horse_nums = np.arange(1, n_runners + 1, dtype=np.int32)
    horse_ids = [f"{race_id}_H{i}" for i in range(1, n_runners + 1)]
    n_trials = 200
    base_rank = np.arange(1, n_runners + 1, dtype=np.uint8)
    ranks = np.tile(base_rank, (n_trials, 1))
    weights = np.array([max(0.45 - i * 0.05, 0.02) for i in range(n_runners)], dtype=np.float64)
    final_win = weights / weights.sum()
    final_top2 = np.minimum(final_win * 1.8, 0.92)
    final_place = np.minimum(final_win * 2.4, 0.96)
    return RaceSimulationResult(
        race_id=race_id,
        horse_nums=horse_nums,
        horse_ids=horse_ids,
        final_win_probs=final_win,
        final_top2_probs=final_top2,
        final_place_probs=final_place,
        traffic_risks=np.zeros(n_runners, dtype=np.float64),
        draw_biases=np.zeros(n_runners, dtype=np.float64),
        running_styles=["SENKO" if i % 2 == 0 else "SASHI" for i in range(n_runners)],
        early_speed_indices=np.linspace(0.7, 0.2, n_runners, dtype=np.float64),
        ranks_matrix=ranks,
        pace_summary={
            "n_trials": n_trials,
            "expected_pace": "MIDDLE",
            "pace_distribution": {"SLOW": 0.25, "MIDDLE": 0.50, "HIGH": 0.25},
        },
    )


def _make_flat_meta(
    race_id: str,
    race_num: int,
    venue_code: str,
    venue_name: str,
    race_name: str,
    start_time: str,
    is_win5_leg: int = 1,
    surface: str = "turf",
) -> dict:
    return {
        "race_id": race_id,
        "race_date": "2026-12-26",
        "venue_code": venue_code,
        "venue_name": venue_name,
        "race_num": race_num,
        "race_name": race_name,
        "start_time": start_time,
        "surface": surface,
        "distance": 1600,
        "grade_class": "G1" if race_num == 11 else "3勝クラス",
        "track_condition": "良",
        "is_win5_leg": is_win5_leg,
        "is_finished": 0,
    }


def _make_hinfo(race_id: str, n_runners: int = 8) -> dict[int, dict]:
    return {
        i: {
            "horse_id": f"{race_id}_H{i}",
            "horse_name": f"テスト馬{i}",
            "frame_num": ((i - 1) % 8) + 1,
            "jockey_name": "騎手A",
            "sex": "牡",
            "age": 4,
            "weight_carried": 57.0,
        }
        for i in range(1, n_runners + 1)
    }


def _make_odds_for_race(n_runners: int = 8) -> dict[str, dict[str, float]]:
    return {
        "tansho": {str(i): round(2.0 + i * 1.7, 1) for i in range(1, n_runners + 1)},
        "wide": {f"{a}-{b}": 4.5 for a in range(1, 5) for b in range(a + 1, 6)},
        "sanrenpuku": {
            f"{a}-{b}-{c}": 20.0
            for a in range(1, 4)
            for b in range(a + 1, 5)
            for c in range(b + 1, 6)
        },
    }


def test_incomplete_win5_skips_optimization_and_returns_empty_presets() -> None:
    probs_4 = [
        [0.40, 0.25, 0.15, 0.10],
        [0.35, 0.25, 0.20, 0.10],
        [0.30, 0.25, 0.20, 0.15],
        [0.28, 0.24, 0.20, 0.14],
    ]
    counts, hit_p = _optimize_leg_counts(probs_4, max_points=32, expected_legs=5)
    assert counts == []
    assert hit_p == 0.0

    race_objs = []
    for i, probs in enumerate(probs_4, start=1):
        race_objs.append(
            {
                "race_id": f"2026060507{8 + i:02d}",
                "race_date": "2026-12-26",
                "race_no": 8 + i,
                "venue": "中山",
                "race_name": f"テスト{i}R",
                "start_time": f"14:{20 + i * 15:02d}",
                "surface": "turf",
                "distance": 1600,
                "horses": [
                    {
                        "horse_num": idx + 1,
                        "frame_num": idx + 1,
                        "horse_name": f"馬{idx + 1}",
                        "jockey_name": "騎手A",
                        "l4_final_win_prob": p,
                        "l3_base_win_prob": p,
                        "win_odds": round(0.8 / p, 1),
                        "win_ev": 0.9,
                        "running_style": "SENKO",
                    }
                    for idx, p in enumerate(probs)
                ],
            }
        )

    missing_legs = [
        {
            "race_id": "202606050710",
            "race_date": "2026-12-26",
            "race_no": 10,
            "venue": "中山",
            "race_name": "中山大障害",
            "surface": "obstacle",
            "reason": "障害レース（平地AIモデル対象外）",
        }
    ]
    payload = build_win5_payload(
        target_date="2026-12-26",
        win5_race_objects=race_objs,
        missing_legs=missing_legs,
    )
    doc = CompatibleWin5Document(**payload)
    assert doc.is_complete_win5 is False
    assert doc.status == "INCOMPLETE_WIN5"
    assert doc.presets == {}
    assert doc.default_preset == ""
    assert doc.missing_legs == missing_legs
    assert doc.incomplete_reason is not None
    assert "中山大障害" in doc.incomplete_reason

    custom_4 = optimize_win5_for_max_points(doc.legs, max_points=32, expected_legs=5)
    assert custom_4["points"] == 0
    assert custom_4["budget_yen"] == 0
    assert custom_4["selections"] == []
    assert custom_4["counts_per_leg"] == []


def test_compute_market_fallback_win_probs_removes_takeout_and_handles_missing() -> None:
    # 控除率あり（合計 1.25 = オーバーラウンド25%）でも合計1.0へ正規化されること
    probs = compute_market_fallback_win_probs([1, 2, 3, 4], {1: 2.0, 2: 4.0, 3: 4.0, 4: 4.0})
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert probs[1] == pytest.approx(0.4, abs=1e-9)
    assert probs[2] == pytest.approx(0.2, abs=1e-9)

    # 一部欠損オッズでも全馬が正の確率を持ち合計1.0になること
    partial = compute_market_fallback_win_probs([1, 2, 3], {1: 2.5, 2: 5.0, 3: 0.0})
    assert sum(partial.values()) == pytest.approx(1.0, abs=1e-9)
    assert partial[1] > partial[2] > partial[3] > 0.0

    # 全馬オッズ未取得時は均等配分
    uniform = compute_market_fallback_win_probs([1, 2, 3, 4], {})
    assert all(p == pytest.approx(0.25, abs=1e-9) for p in uniform.values())


def test_compose_outputs_obstacle_win5_uses_market_fallback_and_forces_skip() -> None:
    flat_metas = [
        _make_flat_meta("202606050709", 9, "06", "中山", "ベストウィッシュC", "14:20", surface="turf"),
        _make_flat_meta("202609050710", 10, "09", "阪神", "摩耶S", "14:45", surface="dirt"),
        _make_flat_meta("202609050711", 11, "09", "阪神", "阪神C", "15:20", surface="turf"),
        _make_flat_meta("202606050711", 11, "06", "中山", "ホープフルS", "15:45", surface="turf"),
    ]
    obs_meta = _make_flat_meta("202606050710", 10, "06", "中山", "中山大障害", "15:01", surface="obstacle")
    obs_meta["distance"] = 4100

    race_meta = {m["race_id"]: m for m in flat_metas}
    race_meta[obs_meta["race_id"]] = obs_meta

    sim_results = {m["race_id"]: _make_sim(m["race_id"], n_runners=8) for m in flat_metas}
    hinfo_by_race = {m["race_id"]: _make_hinfo(m["race_id"], n_runners=8) for m in flat_metas}
    obs_hinfo = _make_hinfo(obs_meta["race_id"], n_runners=10)
    # 取消馬1頭はWIN5障害フォールバック対象外になること
    obs_hinfo[10]["finish_status"] = "取消"
    hinfo_by_race[obs_meta["race_id"]] = obs_hinfo

    l3_probs = {
        m["race_id"]: {i: (0.25, 0.55) for i in range(1, 9)}
        for m in flat_metas
    }
    odds_map = {m["race_id"]: _make_odds_for_race(8) for m in flat_metas}
    odds_map[obs_meta["race_id"]] = {
        "tansho": {str(i): round(2.2 + i * 2.0, 1) for i in range(1, 11)},
    }

    snapshot = SimulationSnapshot(
        dates=["2026-12-26"],
        created_at="2026-12-26T00:00:00+00:00",
        race_meta=race_meta,
        l3_probs_by_race=l3_probs,
        horse_info_by_race=hinfo_by_race,
        sim_results=sim_results,
        visual_notes_by_race={},
        obstacle_win5_race_meta={obs_meta["race_id"]: obs_meta},
        all_win5_db_races_by_date={"2026-12-26": [*flat_metas, obs_meta]},
    )

    preds_payload, win5_payload = _compose_outputs_from_snapshot(
        snapshot=snapshot,
        odds_map=odds_map,
        now_jst=datetime(2026, 12, 26, 10, 0, tzinfo=JST),
    )

    pred_doc = CompatiblePredictionsDocument(**preds_payload)
    w5_doc = CompatibleWin5Document(**win5_payload)

    assert w5_doc.is_complete_win5 is True
    assert w5_doc.status == "COMPLETE"
    assert w5_doc.missing_legs == []
    assert len(w5_doc.legs) == 5
    assert [leg["race_id"] for leg in w5_doc.legs] == [
        "202606050709",
        "202609050710",
        "202606050710",
        "202609050711",
        "202606050711",
    ]
    obs_leg = w5_doc.legs[2]
    assert obs_leg["prob_source"] == "market_fallback_obstacle"
    assert obs_leg["prob_source_label"] == OBSTACLE_FALLBACK_LABEL
    assert obs_leg["is_obstacle_fallback"] is True
    assert all(c["horse_num"] != 10 for c in obs_leg["candidates"])
    assert len(w5_doc.presets["middle"]["counts_per_leg"]) == 5
    assert 1 <= w5_doc.presets["middle"]["points"] <= 32

    # 通常predictions.jsonでは障害戦が強制SKIPとなり通常買い目へ一切混入しないこと
    obs_pred = next(r for r in pred_doc.races if r.race_id == "202606050710")
    assert obs_pred.action == "SKIP"
    assert obs_pred.main_action == "SKIP"
    assert obs_pred.box_numbers == []
    assert obs_pred.optimal_bets == []
    assert obs_pred.upset_bets == []
    assert obs_pred.prob_source == "market_fallback_obstacle"


def test_compose_outputs_reports_missing_win5_leg_and_stops_presets() -> None:
    flat_metas = [
        _make_flat_meta("202606050709", 9, "06", "中山", "ベストウィッシュC", "14:20", surface="turf"),
        _make_flat_meta("202609050710", 10, "09", "阪神", "摩耶S", "14:45", surface="dirt"),
        _make_flat_meta("202609050711", 11, "09", "阪神", "阪神C", "15:20", surface="turf"),
        _make_flat_meta("202606050711", 11, "06", "中山", "ホープフルS", "15:45", surface="turf"),
    ]
    missing_obs = _make_flat_meta("202606050710", 10, "06", "中山", "中山大障害", "15:01", surface="obstacle")

    snapshot = SimulationSnapshot(
        dates=["2026-12-26"],
        created_at="2026-12-26T00:00:00+00:00",
        race_meta={m["race_id"]: m for m in flat_metas},
        l3_probs_by_race={m["race_id"]: {i: (0.2, 0.5) for i in range(1, 9)} for m in flat_metas},
        horse_info_by_race={m["race_id"]: _make_hinfo(m["race_id"], n_runners=8) for m in flat_metas},
        sim_results={m["race_id"]: _make_sim(m["race_id"], n_runners=8) for m in flat_metas},
        visual_notes_by_race={},
        obstacle_win5_race_meta={},
        all_win5_db_races_by_date={"2026-12-26": [*flat_metas, missing_obs]},
    )

    _, win5_payload = _compose_outputs_from_snapshot(
        snapshot=snapshot,
        odds_map={m["race_id"]: _make_odds_for_race(8) for m in flat_metas},
        now_jst=datetime(2026, 12, 26, 10, 0, tzinfo=JST),
    )
    w5_doc = CompatibleWin5Document(**win5_payload)
    assert w5_doc.is_complete_win5 is False
    assert w5_doc.status == "INCOMPLETE_WIN5"
    assert w5_doc.presets == {}
    assert len(w5_doc.missing_legs) == 1
    assert w5_doc.missing_legs[0]["race_id"] == "202606050710"
    assert w5_doc.missing_legs[0]["race_name"] == "中山大障害"
    assert "障害" in w5_doc.missing_legs[0]["reason"]


def test_small_field_win5_leg_is_not_excluded_while_regular_bets_skip() -> None:
    metas = [
        _make_flat_meta("202606050709", 9, "06", "中山", "少頭数WIN1", "14:20", surface="turf"),
        _make_flat_meta("202609050710", 10, "09", "阪神", "WIN2", "14:45", surface="dirt"),
        _make_flat_meta("202606050710", 10, "06", "中山", "WIN3", "15:01", surface="turf"),
        _make_flat_meta("202609050711", 11, "09", "阪神", "WIN4", "15:20", surface="turf"),
        _make_flat_meta("202606050711", 11, "06", "中山", "WIN5", "15:45", surface="turf"),
    ]
    runners_map = {m["race_id"]: (6 if i == 0 else 8) for i, m in enumerate(metas)}

    snapshot = SimulationSnapshot(
        dates=["2026-12-26"],
        created_at="2026-12-26T00:00:00+00:00",
        race_meta={m["race_id"]: m for m in metas},
        l3_probs_by_race={
            m["race_id"]: {i: (0.2, 0.5) for i in range(1, runners_map[m["race_id"]] + 1)} for m in metas
        },
        horse_info_by_race={
            m["race_id"]: _make_hinfo(m["race_id"], n_runners=runners_map[m["race_id"]]) for m in metas
        },
        sim_results={m["race_id"]: _make_sim(m["race_id"], n_runners=runners_map[m["race_id"]]) for m in metas},
        visual_notes_by_race={},
        all_win5_db_races_by_date={"2026-12-26": metas},
    )

    preds_payload, win5_payload = _compose_outputs_from_snapshot(
        snapshot=snapshot,
        odds_map={m["race_id"]: _make_odds_for_race(runners_map[m["race_id"]]) for m in metas},
        min_runners=8,
        now_jst=datetime(2026, 12, 26, 10, 0, tzinfo=JST),
    )
    assert win5_payload["is_complete_win5"] is True
    assert len(win5_payload["legs"]) == 5
    assert win5_payload["legs"][0]["race_id"] == "202606050709"

    small_pred = next(r for r in preds_payload["races"] if r["race_id"] == "202606050709")
    assert small_pred["field_size"] == 6
    assert small_pred["action"] == "SKIP"
    assert small_pred["main_action"] == "SKIP"


def test_training_dataset_keeps_exclude_obstacle_enabled() -> None:
    wp_src = (ROOT / "src" / "jemi_yosou" / "export" / "weekend_pipeline.py").read_text(encoding="utf-8")
    assert "exclude_obstacle=True" in wp_src
    assert "(surface != 'obstacle' OR is_win5_leg = 1)" in wp_src


def test_buy_sokupat_jemi3_blocks_incomplete_win5(tmp_path: Path) -> None:
    mod = _load_sokupat_mod()
    # is_complete_win5=False かつ legs=5 でも安全にSKIPすること
    fake_legs = [
        {
            "leg_index": i,
            "race_id": f"2026060507{8 + i:02d}",
            "venue": "中山",
            "race_no": 8 + i,
            "race_name": f"テスト{i}",
            "candidates": [{"horse_num": 1, "l4_final_win_prob": 0.5}],
        }
        for i in range(1, 6)
    ]
    incomplete_5 = {
        "prediction_mode": "PRODUCTION",
        "is_production_prediction": True,
        "target_date": "2026-12-26",
        "is_complete_win5": False,
        "incomplete_reason": "障害レース欠落シミュレーション",
        "legs": fake_legs,
        "presets": {},
    }
    w5_date, w5_order, skipped = mod.build_win5_order(incomplete_5, preset_key="middle", history_dir=tmp_path)
    assert w5_date == "2026-12-26"
    assert w5_order is None
    assert any("is_complete_win5=False" in s for s in skipped)

    # 4レース時も安全にSKIPされ、カスタム点数関数でもSafetyAbortErrorとなること
    incomplete_4 = {
        **incomplete_5,
        "legs": fake_legs[:4],
    }
    _, w5_order_4, skipped_4 = mod.build_win5_order(incomplete_4, preset_key="middle", history_dir=tmp_path)
    assert w5_order_4 is None
    assert skipped_4
    with pytest.raises(mod.SafetyAbortError):
        mod.optimize_win5_custom_points(fake_legs[:4], max_points=32)


def test_ts_win5_optimizer_rejects_non_5_legs() -> None:
    optimizer_path = ROOT / "web" / "src" / "utils" / "win5Optimizer.ts"
    script = f"""
import {{ optimizeWin5Formation }} from {json.dumps(str(optimizer_path))};
const makeLeg = (idx) => ({{
  leg_index: idx,
  race_id: 'R' + idx,
  race_date: '2026-12-26',
  race_no: idx + 8,
  venue: '中山',
  race_name: 'Leg' + idx,
  start_time: '15:00',
  candidates: [
    {{ horse_num: 1, frame_num: 1, horse_name: 'A', l4_final_win_prob: 0.4, win_odds: 2.0, win_ev: 0.8 }},
    {{ horse_num: 2, frame_num: 2, horse_name: 'B', l4_final_win_prob: 0.3, win_odds: 3.0, win_ev: 0.9 }},
  ],
}});
const res4 = optimizeWin5Formation([makeLeg(1), makeLeg(2), makeLeg(3), makeLeg(4)], 32);
const res5 = optimizeWin5Formation([makeLeg(1), makeLeg(2), makeLeg(3), makeLeg(4), makeLeg(5)], 32);
console.log(JSON.stringify({{ res4, res5 }}));
"""
    proc = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["res4"]["points"] == 0
    assert out["res4"]["budget_yen"] == 0
    assert out["res4"]["selections"] == []
    assert 1 <= out["res5"]["points"] <= 32
    assert len(out["res5"]["selections"]) == 5
