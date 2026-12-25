"""発走済みレースの上書き禁止ロック・オッズAPI action=init・オッズ未取得表示・夜間前売りスケジュールの検証テスト。"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.weekend_pipeline import (
    SimulationSnapshot,
    _compose_outputs_from_snapshot,
    is_race_started_or_finished,
    normalize_race_date,
    refresh_live_odds_and_recompute,
)
from jemi_yosou.scraper.collector import ODDS_API_URL
from jemi_yosou.scraper.schedule_checker import resolve_jra_schedule_dates
from jemi_yosou.simulation.monte_carlo import RaceSimulationResult

JST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[1]


def _make_sim(race_id: str) -> RaceSimulationResult:
    horse_nums = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
    horse_ids = [f"H{i}" for i in range(1, 9)]
    n_trials = 5000
    ranks = np.tile(np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.uint8), (n_trials, 1))
    # 後半40%の試行では4番が3着以内に入り、3番が4着に落ちるパターンを混ぜる
    ranks[3000:, 2] = 4
    ranks[3000:, 3] = 3
    # BOX5内の全10通りに最低限の確率を付与（2500試行の後半一部で5番も絡む）
    ranks[4200:, 1] = 5
    ranks[4200:, 4] = 2
    final_win = np.array([0.36, 0.20, 0.14, 0.11, 0.07, 0.05, 0.04, 0.03], dtype=np.float64)
    final_top2 = np.array([0.60, 0.42, 0.32, 0.24, 0.17, 0.11, 0.08, 0.06], dtype=np.float64)
    final_place = np.array([0.78, 0.64, 0.50, 0.40, 0.28, 0.18, 0.12, 0.10], dtype=np.float64)
    return RaceSimulationResult(
        race_id=race_id,
        horse_nums=horse_nums,
        horse_ids=horse_ids,
        final_win_probs=final_win,
        final_top2_probs=final_top2,
        final_place_probs=final_place,
        traffic_risks=np.zeros(8, dtype=np.float64),
        draw_biases=np.zeros(8, dtype=np.float64),
        running_styles=["SENKO", "SASHI", "SASHI", "OIKOMI", "NIGE", "SASHI", "SENKO", "OIKOMI"],
        early_speed_indices=np.array([0.6, 0.4, 0.3, 0.2, 0.8, 0.3, 0.5, 0.7], dtype=np.float64),
        ranks_matrix=ranks,
        pace_summary={
            "n_trials": n_trials,
            "expected_pace": "MIDDLE",
            "pace_distribution": {"SLOW": 0.25, "MIDDLE": 0.50, "HIGH": 0.25},
        },
    )


def _make_snapshot_two_races() -> SimulationSnapshot:
    rid_early = "202606050509"  # 14:10 発走
    rid_late = "202606050511"  # 15:40 発走
    r_meta = {
        rid_early: {
            "race_id": rid_early,
            "race_date": "2026-12-19",
            "venue_code": "06",
            "venue_name": "中山",
            "race_num": 9,
            "race_name": "ひいらぎ賞",
            "start_time": "14:10",
            "surface": "turf",
            "distance": 1600,
            "grade_class": "1勝クラス",
            "track_condition": "良",
            "is_win5_leg": 0,
            "is_finished": 0,
        },
        rid_late: {
            "race_id": rid_late,
            "race_date": "2026-12-19",
            "venue_code": "06",
            "venue_name": "中山",
            "race_num": 11,
            "race_name": "ターコイズS",
            "start_time": "15:40",
            "surface": "turf",
            "distance": 1600,
            "grade_class": "G3",
            "track_condition": "良",
            "is_win5_leg": 0,
            "is_finished": 0,
        },
    }
    hinfo = {
        rid: {
            i: {
                "horse_id": f"H{i}",
                "horse_name": f"テスト馬{i}",
                "frame_num": i,
                "jockey_name": "騎手A",
                "sex": "牡",
                "age": 3,
                "weight_carried": 56.0,
            }
            for i in range(1, 9)
        }
        for rid in (rid_early, rid_late)
    }
    l3_probs = {
        rid: {
            1: (0.36, 0.78),
            2: (0.20, 0.64),
            3: (0.14, 0.50),
            4: (0.11, 0.40),
            5: (0.07, 0.28),
            6: (0.05, 0.18),
            7: (0.04, 0.12),
            8: (0.03, 0.10),
        }
        for rid in (rid_early, rid_late)
    }
    return SimulationSnapshot(
        dates=["2026-12-19"],
        created_at="2026-12-19T02:00:00+00:00",
        race_meta=r_meta,
        l3_probs_by_race=l3_probs,
        horse_info_by_race=hinfo,
        sim_results={rid_early: _make_sim(rid_early), rid_late: _make_sim(rid_late)},
        visual_notes_by_race={rid_early: {}, rid_late: {}},
    )


def test_odds_api_url_includes_action_init() -> None:
    """発走前・前売りオッズ（status=middle）を取得するため &action=init が必須であることを検証。"""
    assert "action=init" in ODDS_API_URL
    formatted = ODDS_API_URL.format(race_id="202609050611", api_type=5)
    assert formatted.endswith("&action=init")


def test_normalize_race_date_and_post_time_lock_boundaries() -> None:
    assert normalize_race_date("20261220") == "2026-12-20"
    assert normalize_race_date("2026/12/20") == "2026-12-20"
    assert normalize_race_date("2026-12-20") == "2026-12-20"
    with pytest.raises(ValueError):
        normalize_race_date("invalid-date")

    # 発走前（14:09 JST）は未ロック
    locked, _ = is_race_started_or_finished(
        "2026-12-19", "14:10", is_finished=False, now_jst=datetime(2026, 12, 19, 14, 9, tzinfo=JST)
    )
    assert locked is False

    # 発走時刻ちょうど（14:10 JST）および発走後（17:48 JST）はロック
    locked_exact, reason_exact = is_race_started_or_finished(
        "2026-12-19", "14:10", is_finished=False, now_jst=datetime(2026, 12, 19, 14, 10, tzinfo=JST)
    )
    assert locked_exact is True
    assert reason_exact and "14:10" in reason_exact

    locked_after, _ = is_race_started_or_finished(
        "2026-12-19", "14:10", is_finished=False, now_jst=datetime(2026, 12, 19, 17, 48, tzinfo=JST)
    )
    assert locked_after is True

    # 過去開催日（翌日朝）は必ずロック
    locked_past, _ = is_race_started_or_finished(
        "2026-12-19", "15:40", is_finished=False, now_jst=datetime(2026, 12, 20, 8, 30, tzinfo=JST)
    )
    assert locked_past is True

    # 確定済みフラグが立っていれば時刻に関わらずロック
    locked_fin, _ = is_race_started_or_finished(
        "2026-12-20", "15:40", is_finished=True, now_jst=datetime(2026, 12, 20, 9, 0, tzinfo=JST)
    )
    assert locked_fin is True


def test_post_race_lock_preserves_existing_prediction_and_blocks_post_race_buy() -> None:
    """発走前に SKIP だったレースが、発走後の高配当確定オッズで再計算されても後出し BUY に変わらないことを検証。"""
    snap = _make_snapshot_two_races()
    rid_early = "202606050509"
    rid_late = "202606050511"

    # Step 1: 発走前（11:00 JST）は低オッズのため両方 SKIP
    box5_all = ["1-2-3", "1-2-4", "1-2-5", "1-3-4", "1-3-5", "1-4-5", "2-3-4", "2-3-5", "2-4-5", "3-4-5"]
    low_odds = {
        rid_early: {"wide": {"1-2": 1.1, "1-3": 1.1, "1-4": 1.2}, "sanrenpuku": {c: 2.0 for c in box5_all}},
        rid_late: {"wide": {"1-2": 1.1, "1-3": 1.1, "1-4": 1.2}, "sanrenpuku": {c: 2.0 for c in box5_all}},
    }
    pre_preds, pre_win5 = _compose_outputs_from_snapshot(
        snapshot=snap,
        odds_map=low_odds,
        now_jst=datetime(2026, 12, 19, 11, 0, tzinfo=JST),
    )
    by_id_pre = {r["race_id"]: r for r in pre_preds["races"]}
    assert by_id_pre[rid_early]["main_action"] == "SKIP"
    assert by_id_pre[rid_late]["main_action"] == "SKIP"
    assert by_id_pre[rid_early]["is_locked_after_post"] is False

    # Step 2: 14:20 JST（9Rは発走済み・11Rは未発走）に高オッズが到着した場合
    #   - 9R（14:10発走済）: 発走前の SKIP のまま完全凍結（後出しBUY禁止！）
    #   - 11R（15:40未発走）: 最新オッズで BUY へ正常更新！
    high_odds = {
        rid_early: {"wide": {"1-2": 5.0, "1-3": 8.0, "1-4": 12.0}, "sanrenpuku": {c: 150.0 for c in box5_all}},
        rid_late: {"wide": {"1-2": 5.0, "1-3": 8.0, "1-4": 12.0}, "sanrenpuku": {c: 150.0 for c in box5_all}},
    }
    mid_preds, _ = _compose_outputs_from_snapshot(
        snapshot=snap,
        odds_map=high_odds,
        existing_races_by_id=by_id_pre,
        existing_win5_doc=pre_win5,
        now_jst=datetime(2026, 12, 19, 14, 20, tzinfo=JST),
    )
    by_id_mid = {r["race_id"]: r for r in mid_preds["races"]}
    assert by_id_mid[rid_early]["main_action"] == "SKIP"
    assert by_id_mid[rid_early]["action"] == "SKIP"
    assert by_id_mid[rid_early]["wide_nagashi3_bet"]["action"] == "SKIP"
    assert by_id_mid[rid_early]["is_locked_after_post"] is True
    assert (
        by_id_mid[rid_early]["wide_nagashi3_bet"]["expected_value"]
        == by_id_pre[rid_early]["wide_nagashi3_bet"]["expected_value"]
    )

    assert by_id_mid[rid_late]["main_action"] == "BUY"
    assert by_id_mid[rid_late]["wide_nagashi3_bet"]["action"] == "BUY"
    assert by_id_mid[rid_late]["action"] == "BUY"
    assert by_id_mid[rid_late]["is_locked_after_post"] is False


def test_new_started_race_without_existing_prediction_never_produces_post_race_buy() -> None:
    """既存 predictions.json が空でも、発走後に高オッズで新規実行された場合は後出し BUY を完全に禁止する。"""
    snap = _make_snapshot_two_races()
    box5_all = ["1-2-3", "1-2-4", "1-2-5", "1-3-4", "1-3-5", "1-4-5", "2-3-4", "2-3-5", "2-4-5", "3-4-5"]
    high_odds = {
        rid: {"wide": {"1-2": 5.0, "1-3": 8.0, "1-4": 12.0}, "sanrenpuku": {c: 150.0 for c in box5_all}}
        for rid in snap.sim_results
    }
    post_preds, _ = _compose_outputs_from_snapshot(
        snapshot=snap,
        odds_map=high_odds,
        existing_races_by_id={},
        now_jst=datetime(2026, 12, 19, 17, 48, 56, tzinfo=JST),
    )
    for r in post_preds["races"]:
        assert r["main_action"] == "SKIP"
        assert r["action"] == "SKIP"
        assert r["wide_nagashi3_bet"]["action"] == "SKIP"
        assert r["is_locked_after_post"] is True
        assert r["odds_status"] == "LOCKED_POST_RACE"
        assert r["optimal_bets"] == []
        assert r["upset_bets"] == []


def test_refresh_live_odds_skips_network_fetch_for_started_races(tmp_path: Path) -> None:
    """refresh_live_odds_and_recompute が発走済みレースへの collect_race_odds を1回も呼ばないことを検証。"""
    db_path = tmp_path / "test.db"
    repo = DatabaseRepository(db_path)
    repo.initialize()

    settings = Settings()
    settings.paths.db_path = str(db_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    settings.paths.models_dir = str(models_dir)
    out_dir = tmp_path / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)

    snap = _make_snapshot_two_races()
    with (models_dir / "latest_sim_snapshot.pkl").open("wb") as f:
        pickle.dump(snap, f)

    # 事前に発走前（11:00 JST）の SKIP 済み predictions.json を保存
    pre_preds, pre_win5 = _compose_outputs_from_snapshot(
        snapshot=snap,
        odds_map={},
        now_jst=datetime(2026, 12, 19, 11, 0, tzinfo=JST),
    )
    (out_dir / "predictions.json").write_text(json.dumps(pre_preds, ensure_ascii=False), encoding="utf-8")
    (out_dir / "win5.json").write_text(json.dumps(pre_win5, ensure_ascii=False), encoding="utf-8")

    called_rids: list[str] = []

    def _fake_collect_odds(self, race_id: str, **kwargs):
        called_rids.append(race_id)
        return 0

    with patch("jemi_yosou.export.weekend_pipeline.NetkeibaCollector.collect_race_odds", new=_fake_collect_odds):
        res = refresh_live_odds_and_recompute(
            settings=settings,
            output_dir=out_dir,
            repo=repo,
            now_jst=datetime(2026, 12, 19, 14, 20, tzinfo=JST),
        )

    # 14:10発走済みの 202606050509 にはオッズ取得を行わず、未発走の 202606050511 のみ取得する
    assert called_rids == ["202606050511"]
    assert res["locked_races"] == 1
    assert res["refreshed_races"] == 1


def test_pending_odds_status_distinguished_from_low_ev() -> None:
    """実オッズ未取得時は odds_status='PENDING_ODDS' かつ分かりやすいオッズ未取得理由が付与されることを検証。"""
    snap = _make_snapshot_two_races()
    preds, _ = _compose_outputs_from_snapshot(
        snapshot=snap,
        odds_map={},
        now_jst=datetime(2026, 12, 18, 12, 30, tzinfo=JST),
    )
    for r in preds["races"]:
        assert r["odds_status"] == "PENDING_ODDS"
        assert r["main_action"] == "SKIP"
        assert "オッズ未取得" in (r["wide_nagashi3_bet"]["skip_reason"] or "")
        assert "オッズ未取得" in (r["baseline_bet"]["skip_reason"] or "")


def test_schedule_checker_evening_advance_sale_and_workflow_crons() -> None:
    kaisai = ["2026-12-19", "2026-12-20"]
    # 金曜11:00 JST は非開催日昼間なので refresh-odds スキップ
    assert (
        resolve_jra_schedule_dates(
            mode="refresh-odds",
            fetch_month_fn=lambda y, m: kaisai,
            now_jst=datetime(2026, 12, 18, 11, 0, tzinfo=JST),
        )
        == []
    )
    # 金曜21:00 JST は翌日土曜の前売りオッズ反映のため ["2026-12-19"] を返す
    assert resolve_jra_schedule_dates(
        mode="refresh-odds",
        fetch_month_fn=lambda y, m: kaisai,
        now_jst=datetime(2026, 12, 18, 21, 0, tzinfo=JST),
    ) == ["2026-12-19"]

    # 土曜21:00 JST は当日＋翌日日曜を返す（当日分は発走済ロックでスキップされ日曜分のみ更新）
    assert resolve_jra_schedule_dates(
        mode="refresh-odds",
        fetch_month_fn=lambda y, m: kaisai,
        now_jst=datetime(2026, 12, 19, 21, 0, tzinfo=JST),
    ) == ["2026-12-19", "2026-12-20"]

    wf_raw = (ROOT / ".github" / "workflows" / "weekend_predict.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_raw)
    crons = [item["cron"] for item in wf[True]["schedule"]]
    for expected in ("30 23 * * *", "0 2 * * *", "30 3 * * *", "20 4 * * *", "5 5 * * *", "0 12 * * *"):
        assert expected in crons

    dp_raw = (ROOT / ".github" / "workflows" / "deploy_pages.yml").read_text(encoding="utf-8")
    assert "workflow_run:" in dp_raw
