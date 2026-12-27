"""分離ファイル docs/race_results.json 出力および /api/results の単体テスト。"""

from __future__ import annotations

import json
from pathlib import Path

from jemi_yosou.api.server import create_app
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.performance_exporter import export_performance_history, export_race_results


def _seed_race(
    repo: DatabaseRepository,
    *,
    race_id: str,
    race_date: str,
    venue_name: str,
    race_num: int,
    race_name: str,
    is_finished: int = 1,
    race_status: str = "FINISHED",
    entries: list[dict],
    payouts: list[dict] | None = None,
) -> None:
    repo.upsert_race(
        {
            "race_id": race_id,
            "race_date": race_date,
            "venue_code": race_id[4:6],
            "venue_name": venue_name,
            "race_num": race_num,
            "race_name": race_name,
            "surface": "turf",
            "distance": 1800,
            "grade_class": "3勝",
            "field_size": len(entries),
            "is_finished": is_finished,
            "race_status": race_status,
        }
    )
    repo.upsert_entries(race_id, entries)
    if payouts:
        repo.upsert_payouts(race_id, payouts)


def _entry(
    horse_num: int,
    horse_name: str,
    finish_pos: int | None,
    *,
    finish_status: str = "OK",
    frame_num: int | None = None,
    popularity: int | None = None,
    win_odds: float | None = None,
    margin: str | None = None,
) -> dict:
    return {
        "horse_num": horse_num,
        "frame_num": frame_num or ((horse_num - 1) // 2 + 1),
        "horse_id": f"2022100{horse_num:03d}",
        "horse_name": horse_name,
        "finish_pos": finish_pos,
        "finish_status": finish_status,
        "popularity": popularity,
        "win_odds": win_odds,
        "margin": margin,
    }


def test_export_race_results_preserves_prediction_files_and_handles_edge_cases(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    history_dir = docs_dir / "history"
    history_dir.mkdir(parents=True)
    repo = DatabaseRepository(tmp_path / "test.db")

    # レース1: 確定済み・3着同着・取消馬あり（メイン①的中+1点返還 / メイン②不的中 / 新12点F的中 / EV厳選ワイド的中）
    rid_fin = "202606050809"
    _seed_race(
        repo,
        race_id=rid_fin,
        race_date="2026-12-26",
        venue_name="中山",
        race_num=9,
        race_name="テスト特別",
        entries=[
            _entry(5, "アルファ", 1, popularity=1, win_odds=2.8, margin=""),
            _entry(8, "ベータ", 2, popularity=5, win_odds=12.4, margin="1/2"),
            _entry(3, "ガンマ", 3, popularity=2, win_odds=4.1, margin="クビ"),
            _entry(11, "デルタ", 3, popularity=8, win_odds=25.0, margin="同着"),
            _entry(2, "取消ホース", None, finish_status="取消", popularity=None, win_odds=None),
        ],
        payouts=[
            {"bet_type": "tansho", "combination": "5", "payout_yen": 280, "popularity": 1},
            {"bet_type": "fukusho", "combination": "5", "payout_yen": 140, "popularity": 1},
            {"bet_type": "fukusho", "combination": "8", "payout_yen": 390, "popularity": 5},
            {"bet_type": "fukusho", "combination": "3", "payout_yen": 170, "popularity": 2},
            {"bet_type": "fukusho", "combination": "11", "payout_yen": 780, "popularity": 8},
            {"bet_type": "wide", "combination": "5-8", "payout_yen": 1660, "popularity": 12},
            {"bet_type": "wide", "combination": "3-5", "payout_yen": 380, "popularity": 2},
            {"bet_type": "wide", "combination": "5-11", "payout_yen": 2400, "popularity": 18},
            {"bet_type": "sanrenpuku", "combination": "3-5-8", "payout_yen": 4200, "popularity": 10},
            {"bet_type": "sanrenpuku", "combination": "5-8-11", "payout_yen": 15800, "popularity": 45},
        ],
    )

    # レース2: 開催中止
    rid_cancel = "202606050810"
    _seed_race(
        repo,
        race_id=rid_cancel,
        race_date="2026-12-26",
        venue_name="中山",
        race_num=10,
        race_name="中止レース",
        is_finished=0,
        race_status="CANCELED",
        entries=[_entry(1, "中止馬", None, finish_status="UPCOMING")],
    )

    # レース3: 未確定（race_results.json に絶対に含めない）
    rid_upcoming = "202606050811"
    _seed_race(
        repo,
        race_id=rid_upcoming,
        race_date="2026-12-27",
        venue_name="中山",
        race_num=11,
        race_name="未確定レース",
        is_finished=0,
        race_status="UPCOMING",
        entries=[_entry(1, "出走予定馬", None, finish_status="UPCOMING")],
    )

    # 予想アーカイブ（history + predictions.json）
    pred_doc = {
        "schema_version": "3.2",
        "model_version": "3.2.0",
        "is_production_prediction": True,
        "races": [
            {
                "race_id": rid_fin,
                "race_date": "2026-12-26",
                "action": "BUY",
                "box_numbers": [1, 4, 6, 7, 9],
                "wide_nagashi3_bet": {
                    "type": "wide_nagashi_3",
                    "action": "BUY",
                    "unit_yen": 300,
                    "tickets": [
                        {"combination": "5-8", "stake_yen": 300},
                        {"combination": "2-5", "stake_yen": 300},  # 2番取消で返還
                        {"combination": "5-6", "stake_yen": 300},
                    ],
                },
                "sanrenpuku_form12_bet": {
                    "type": "sanrenpuku_form_12",
                    "action": "BUY",
                    "unit_yen": 100,
                    "col1": [5],
                    "col2": [3, 8],
                    "col3": [3, 8, 11],
                    "tickets": [
                        {"combination": "3-5-8", "stake_yen": 100},
                        {"combination": "5-8-11", "stake_yen": 100},
                    ],
                },
                "optimal_bets": [
                    {
                        "bet_type": "wide",
                        "combination": "8-5",  # 未正規化組番
                        "stake_yen": 1000,
                        "is_quant_bet": True,
                        "source_strategies": ["quant_wide"],
                    },
                    {
                        "bet_type": "wide",
                        "combination": "5-11",
                        "stake_yen": 500,
                        "is_upset_bet": True,
                        "source_strategies": ["upset_overlay"],
                    },
                ],
            },
            {
                "race_id": rid_cancel,
                "race_date": "2026-12-26",
                "action": "SKIP",
                "box_numbers": [1, 2, 3, 4, 5],
                "wide_nagashi3_bet": {
                    "type": "wide_nagashi_3",
                    "action": "BUY",
                    "unit_yen": 300,
                    "tickets": [{"combination": "1-2", "stake_yen": 300}],
                },
                "optimal_bets": [],
            },
            {
                "race_id": rid_upcoming,
                "race_date": "2026-12-27",
                "action": "SKIP",
                "box_numbers": [1, 2, 3, 4, 5],
                "optimal_bets": [],
            },
        ],
    }
    pred_path = docs_dir / "predictions.json"
    hist_path = history_dir / "predictions_2026-12-26.json"
    pred_bytes = json.dumps(pred_doc, ensure_ascii=False, indent=2).encode("utf-8")
    hist_bytes = json.dumps(
        {**pred_doc, "races": [r for r in pred_doc["races"] if r["race_date"] == "2026-12-26"]},
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")
    pred_path.write_bytes(pred_bytes)
    hist_path.write_bytes(hist_bytes)

    # 既存 race_results.json に DB 未存在の過去分を配置（非破壊マージ確認）
    legacy_rid = "202606040101"
    results_path = docs_dir / "race_results.json"
    results_path.write_text(
        json.dumps(
            {
                "schema_version": "3.2",
                "generated_at": "2026-12-01T00:00:00+00:00",
                "total_races": 1,
                "available_dates": ["2026-12-01"],
                "results": {
                    legacy_rid: {
                        "race_id": legacy_rid,
                        "race_date": "2026-12-01",
                        "is_finished": True,
                        "race_status": "FINISHED",
                        "top3": [],
                        "scratched_horse_nums": [],
                        "payouts": {"tansho": [], "fukusho": [], "wide": [], "sanrenpuku": []},
                        "settlement": {},
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = export_race_results(docs_dir=docs_dir, repo=repo)
    assert summary["total_races"] == 3  # legacy + finished + canceled（未確定は除外）

    # 予想ファイルは1バイトも変更されていないこと
    assert pred_path.read_bytes() == pred_bytes
    assert hist_path.read_bytes() == hist_bytes

    out = json.loads(results_path.read_text(encoding="utf-8"))
    results = out["results"]
    assert legacy_rid in results
    assert rid_upcoming not in results
    assert rid_fin in results
    assert rid_cancel in results

    fin = results[rid_fin]
    assert fin["is_finished"] is True
    assert fin["race_status"] == "FINISHED"
    # 3着同着のため4頭すべて top3 に含まれる
    assert [(x["finish_pos"], x["horse_num"]) for x in fin["top3"]] == [
        (1, 5),
        (2, 8),
        (3, 3),
        (3, 11),
    ]
    assert fin["scratched_horse_nums"] == [2]
    assert len(fin["payouts"]["tansho"]) == 1
    assert len(fin["payouts"]["fukusho"]) == 4
    assert len(fin["payouts"]["wide"]) == 3
    assert len(fin["payouts"]["sanrenpuku"]) == 2
    assert fin["payouts"]["sanrenpuku"][0]["combination"] == "3-5-8"

    st = fin["settlement"]
    # メイン①: 5-8的中(300円*1660/100=4980円) + 2-5取消返還(300円) + 5-6ハズレ(300円)
    assert st["wide_nagashi3"]["status"] == "HIT"
    assert st["wide_nagashi3"]["stake_yen"] == 600
    assert st["wide_nagashi3"]["refund_yen"] == 300
    assert st["wide_nagashi3"]["return_yen"] == 4980
    assert st["wide_nagashi3"]["profit_yen"] == 4380
    assert st["wide_nagashi3"]["hit_combos"] == ["5-8"]

    # メイン②: BOX5 ハズレ
    assert st["sanrenpuku_box5"]["status"] == "MISS"
    assert st["sanrenpuku_box5"]["stake_yen"] == 1000
    assert st["sanrenpuku_box5"]["return_yen"] == 0

    # 新方式12点F: 3-5-8 と 5-8-11 両方的中
    assert st["sanrenpuku_form12"]["status"] == "HIT"
    assert st["sanrenpuku_form12"]["stake_yen"] == 200
    assert st["sanrenpuku_form12"]["return_yen"] == 20000
    assert st["sanrenpuku_form12"]["hit_combos"] == ["3-5-8", "5-8-11"]

    # EV厳選ワイド: 8-5 -> 5-8 に正規化され的中、upset_overlay は別区分なので含めない
    assert st["quant_wide"]["status"] == "HIT"
    assert st["quant_wide"]["stake_yen"] == 1000
    assert st["quant_wide"]["return_yen"] == 16600
    assert st["quant_wide"]["hit_combos"] == ["5-8"]

    # 開催中止レース: wide_nagashi3 は全額返還、その他は SKIP
    canc = results[rid_cancel]
    assert canc["is_finished"] is False
    assert canc["race_status"] == "CANCELED"
    assert canc["settlement"]["wide_nagashi3"]["status"] == "REFUND"
    assert canc["settlement"]["wide_nagashi3"]["refund_yen"] == 300
    assert canc["settlement"]["wide_nagashi3"]["stake_yen"] == 0
    assert canc["settlement"]["sanrenpuku_box5"]["status"] == "SKIP"

    # export_performance_history 経由でも自動出力され、返却サマリーにパスと件数が含まれる
    perf_summary = export_performance_history(docs_dir=docs_dir, repo=repo)
    assert perf_summary["race_results_path"] == str(results_path)
    assert perf_summary["race_results_count"] == 3
    assert pred_path.read_bytes() == pred_bytes
    assert hist_path.read_bytes() == hist_bytes


def test_api_results_endpoint_serves_race_results_json(tmp_path: Path, monkeypatch) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    payload = {
        "schema_version": "3.2",
        "generated_at": "2026-12-27T00:00:00+00:00",
        "total_races": 1,
        "available_dates": ["2026-12-26"],
        "results": {"202606050809": {"race_id": "202606050809", "is_finished": True}},
    }
    (docs_dir / "race_results.json").write_text(json.dumps(payload), encoding="utf-8")

    app = create_app()
    route_paths = {r.path for r in app.routes}
    assert "/api/results" in route_paths

    from jemi_yosou import config as cfg_mod

    orig_load = cfg_mod.load_settings

    class _DummySettings:
        def __init__(self) -> None:
            self._base = orig_load()
            self.docs_dir_path = docs_dir
            self.visual_features_file = tmp_path / "horse_features.json"
            self.layer2_visual = self._base.layer2_visual

    monkeypatch.setattr("jemi_yosou.api.server.load_settings", _DummySettings)
    patched_app = create_app()
    results_route = next(r for r in patched_app.routes if r.path == "/api/results")
    body = results_route.endpoint()
    assert body["total_races"] == 1
    assert "202606050809" in body["results"]
