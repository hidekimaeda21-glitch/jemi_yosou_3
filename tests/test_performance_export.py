"""的中率・回収率トラッカー用の全5区分実払戻精算・非破壊マージテスト。"""

from __future__ import annotations

import json
from pathlib import Path

from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.performance_exporter import export_performance_history


def test_export_performance_history_settles_all_five_categories_and_preserves_history(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)

    # 過去のウォークフォワード検証実績（2026-12-05）
    (docs_dir / "backtest_report.json").write_text(
        json.dumps(
            {
                "strategy_matrix": [
                    {
                        "strategy": "sanrenpuku_box5_ev_l3_place",
                        "ev_threshold": 1.80,
                        "equity_curve": [
                            {
                                "date": "2026-12-05",
                                "buy_races": 2,
                                "hit_races": 1,
                                "stake_yen": 2000,
                                "return_yen": 4500,
                            },
                            # 同日(2026-12-13)にバックテスト値があっても、本番精算値が優先されるべき
                            {
                                "date": "2026-12-13",
                                "buy_races": 9,
                                "hit_races": 0,
                                "stake_yen": 9000,
                                "return_yen": 0,
                            },
                        ],
                    },
                    {
                        "strategy": "wide_ev",
                        "ev_threshold": 1.25,
                        "equity_curve": [
                            {
                                "date": "2026-12-05",
                                "buy_races": 3,
                                "hit_races": 1,
                                "stake_yen": 1500,
                                "return_yen": 1800,
                            }
                        ],
                    },
                    {
                        "strategy": "sanrenpuku_formation_ev",
                        "ev_threshold": 1.60,
                        "equity_curve": [
                            {
                                "date": "2026-12-05",
                                "buy_races": 2,
                                "hit_races": 0,
                                "stake_yen": 600,
                                "return_yen": 0,
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # 確定レース5本（WIN5対象5レース兼用）＋払戻金＋未確定レース1本をSQLiteへ登録
    repo = DatabaseRepository(tmp_path / "perf.db")
    with repo.transaction() as conn:
        for i in range(1, 6):
            rid = f"2026060504{i:02d}"
            conn.execute(
                """
                INSERT INTO races (
                    race_id, race_date, venue_code, venue_name, race_num, race_name,
                    surface, distance, field_size, is_finished, updated_at
                ) VALUES (?, '2026-12-13', '06', '中山', ?, ?, 'turf', 1600, 12, 1, '2026-12-13T10:00:00Z');
                """,
                (rid, 7 + i, f"確定テスト{i}R"),
            )
            conn.execute(
                """
                INSERT INTO race_entries (
                    race_id, horse_id, frame_num, horse_num, horse_name, finish_pos, updated_at
                ) VALUES (?, ?, 1, ?, ?, 1, '2026-12-13T10:00:00Z');
                """,
                (rid, f"202200000{i}", i, f"勝馬{i}"),
            )

        # 未確定レース（精算に含まれてはいけない）
        conn.execute(
            """
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name,
                surface, distance, field_size, is_finished, updated_at
            ) VALUES (
                '202606050499', '2026-12-13', '06', '中山', 12, '未確定テスト',
                'turf', 1600, 12, 0, '2026-12-13T10:00:00Z'
            );
            """
        )

        # 202606050401 の払戻金（3連複 1-3-5 = 4200円、ワイド 1-3 = 650円、ワイド 1-12 = 1850円）
        conn.execute(
            """
            INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
            VALUES
                ('202606050401', 'sanrenpuku', '1-3-5', 4200, 12, '2026-12-13T10:00:00Z'),
                ('202606050401', 'wide', '1-3', 650, 4, '2026-12-13T10:00:00Z'),
                ('202606050401', 'wide', '1-12', 1850, 10, '2026-12-13T10:00:00Z');
            """
        )

    # predictions.json（全4レース区分：BOX5・定量ワイド・定量3連複F・展開逆転穴）
    (docs_dir / "predictions.json").write_text(
        json.dumps(
            {
                "is_production_prediction": True,
                "races": [
                    {
                        "race_id": "202606050401",
                        "race_date": "2026-12-13",
                        "action": "BUY",
                        "box_numbers": [1, 2, 3, 4, 5],  # 1-3-5 的中 -> 4,200円
                        "optimal_bets": [
                            {"bet_type": "wide", "combination": "1-3", "stake_yen": 300},  # 的中 -> 1,950円
                            {"bet_type": "wide", "combination": "1-4", "stake_yen": 200},  # ハズレ
                            {"bet_type": "sanrenpuku", "combination": "1-3-5", "stake_yen": 100},  # 的中 -> 4,200円
                            # is_upset_bet=True のワイドは通常定量EV厳選へ二重計上しないこと
                            {
                                "bet_type": "wide",
                                "combination": "1-12",
                                "stake_yen": 200,
                                "is_upset_bet": True,
                            },
                        ],
                        "upset_bets": [
                            {"bet_type": "wide", "combination": "1-12", "stake_yen": 200},  # 的中 -> 3,700円
                            {"bet_type": "sanrenpuku", "combination": "1-2-12", "stake_yen": 100},
                        ],
                    },
                    {
                        # 未確定レースは全区分で無視されること
                        "race_id": "202606050499",
                        "race_date": "2026-12-13",
                        "action": "BUY",
                        "box_numbers": [1, 2, 3, 4, 5],
                        "optimal_bets": [{"bet_type": "wide", "combination": "1-2", "stake_yen": 500}],
                        "upset_bets": [{"bet_type": "wide", "combination": "1-9", "stake_yen": 200}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # win5.json（全5レースの勝馬 1,2,3,4,5 をすべて含む的中フォーメーション）
    (docs_dir / "win5.json").write_text(
        json.dumps(
            {
                "is_production_prediction": True,
                "target_date": "2026-12-13",
                "legs": [{"race_id": f"2026060504{i:02d}"} for i in range(1, 6)],
                "presets": {
                    "middle": {
                        "budget_yen": 3200,
                        "selections": [[1, 6], [2, 7], [3, 8], [4, 9], [5, 10]],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    res = export_performance_history(docs_dir=docs_dir, repo=repo)
    assert res["settled_live_count"] == 5
    assert res["settled_live_dates"] == ["2026-12-13"]

    data = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    rec_map = {(r["date"], r["category"]): r for r in data["daily_records"]}

    # 過去日（2026-12-05）のバックテスト実績が保持されていること
    assert rec_map[("2026-12-05", "sanrenpuku_box5")]["return_yen"] == 4500

    # 2026-12-13 の全5区分が1円単位で厳密精算されていること
    box = rec_map[("2026-12-13", "sanrenpuku_box5")]
    assert box["source"] == "settled_live_prediction"
    assert box["buy_races"] == 1 and box["hit_races"] == 1
    assert box["stake_yen"] == 1000 and box["return_yen"] == 4200

    wide = rec_map[("2026-12-13", "quant_wide")]
    assert wide["buy_races"] == 1 and wide["hit_races"] == 1
    assert wide["stake_yen"] == 500 and wide["return_yen"] == 1950

    form = rec_map[("2026-12-13", "quant_formation")]
    assert form["buy_races"] == 1 and form["hit_races"] == 1
    assert form["stake_yen"] == 100 and form["return_yen"] == 4200

    upset = rec_map[("2026-12-13", "upset_overlay")]
    assert upset["buy_races"] == 1 and upset["hit_races"] == 1
    assert upset["stake_yen"] == 300 and upset["return_yen"] == 3700

    win5 = rec_map[("2026-12-13", "win5_middle")]
    assert win5["buy_races"] == 1 and win5["hit_races"] == 1
    assert win5["stake_yen"] == 3200

    # 翌週 predictions.json が差し替わった状態で再実行しても、2026-12-13 の本番精算値がバックテストで潰されないこと
    (docs_dir / "predictions.json").write_text(json.dumps({"is_production_prediction": True, "races": []}))
    export_performance_history(docs_dir=docs_dir, repo=repo)
    data2 = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    rec_map2 = {(r["date"], r["category"]): r for r in data2["daily_records"]}
    assert rec_map2[("2026-12-13", "sanrenpuku_box5")]["return_yen"] == 4200
    assert rec_map2[("2026-12-13", "sanrenpuku_box5")]["source"] == "settled_live_prediction"


def test_daily_archives_preserve_weekend_predictions_and_settle_all_days(tmp_path: Path) -> None:
    """日別アーカイブ(docs/history/)により、翌週predictions.json上書きやLOCKED_POST_RACE後でも土日両日が精算されること。"""
    from jemi_yosou.export.json_exporter import export_compatible_json
    from jemi_yosou.export.performance_exporter import find_unsettled_prediction_dates

    repo = DatabaseRepository(tmp_path / "arch_settle.db")
    # 12/19 は確定済み、12/20 はまだ未確定で登録
    for rid, rdate, fin in [("202606050511", "2026-12-19", 1), ("202606050611", "2026-12-20", 0)]:
        repo.upsert_race(
            {
                "race_id": rid,
                "race_date": rdate,
                "venue_code": "06",
                "venue_name": "中山",
                "race_num": 11,
                "race_name": f"テスト{rdate}",
                "surface": "turf",
                "distance": 1800,
                "is_finished": fin,
            }
        )
    repo.upsert_payouts(
        "202606050511",
        [{"bet_type": "sanrenpuku", "combination": "1-2-3", "payout_yen": 3500, "popularity": 5}],
    )

    docs_dir = tmp_path / "docs"

    def _make_race(rid: str, rdate: str, action: str, odds_status: str) -> dict:
        return {
            "race_date": rdate,
            "race_no": 11,
            "venue": "中山",
            "race_name": f"テスト{rdate}",
            "start_time": "15:20",
            "rank": "A" if action == "BUY" else "C",
            "confidence": 75.0,
            "action": action,
            "box_numbers": [1, 2, 3, 4, 5],
            "race_id": rid,
            "race_num": 11,
            "venue_code": "06",
            "odds_status": odds_status,
            "main_action": action,
        }

    win5_empty = {
        "target_date": "2026-12-20",
        "race_date": "2026-12-20",
        "generated_at": "2026-12-19T12:00:00+00:00",
        "is_complete_win5": False,
        "legs": [],
        "presets": {},
    }
    pred_weekend = {
        "race_date": "2026-12-20",
        "available_dates": ["2026-12-19", "2026-12-20"],
        "generated_at": "2026-12-19T12:00:00+00:00",
        "odds_updated_at": "2026-12-19T12:00:00+00:00",
        "races": [
            _make_race("202606050511", "2026-12-19", "BUY", "AVAILABLE"),
            _make_race("202606050611", "2026-12-20", "BUY", "AVAILABLE"),
        ],
    }
    export_compatible_json(pred_weekend, win5_empty, output_dir=docs_dir)
    assert (docs_dir / "history" / "predictions_2026-12-19.json").exists()
    assert (docs_dir / "history" / "predictions_2026-12-20.json").exists()

    # 未確定開催日の自動検出：12/20 だけが未確定として返ること
    assert find_unsettled_prediction_dates(docs_dir, repo, today_jst="2026-12-22") == ["2026-12-20"]

    # 後から 12/19 が LOCKED_POST_RACE（SKIP）で再出力＆翌週 12/26 で predictions.json が差し替わっても保護されること
    pred_overwritten = {
        "race_date": "2026-12-26",
        "available_dates": ["2026-12-19", "2026-12-26"],
        "generated_at": "2026-12-25T12:00:00+00:00",
        "odds_updated_at": "2026-12-25T12:00:00+00:00",
        "races": [
            _make_race("202606050511", "2026-12-19", "SKIP", "LOCKED_POST_RACE"),
            _make_race("202606050711", "2026-12-26", "SKIP", "PENDING_ODDS"),
        ],
    }
    export_compatible_json(pred_overwritten, win5_empty, output_dir=docs_dir)

    # 12/20 も確定済みに更新して精算すると、12/19（アーカイブ保護されたBUY）と12/20の両日が精算されること
    repo.upsert_race(
        {
            "race_id": "202606050611",
            "race_date": "2026-12-20",
            "venue_code": "06",
            "venue_name": "中山",
            "race_num": 11,
            "race_name": "テスト2026-12-20",
            "surface": "turf",
            "distance": 1800,
            "is_finished": 1,
        }
    )
    repo.upsert_payouts(
        "202606050611",
        [{"bet_type": "sanrenpuku", "combination": "1-2-3", "payout_yen": 2400, "popularity": 4}],
    )
    res = export_performance_history(docs_dir=docs_dir, repo=repo)
    assert res["settled_live_dates"] == ["2026-12-19", "2026-12-20"]
    assert res["date_range"] == ["2026-12-19", "2026-12-20"]

    perf = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    rec_map = {(r["date"], r["category"]): r for r in perf["daily_records"]}
    assert rec_map[("2026-12-19", "sanrenpuku_box5")]["return_yen"] == 3500
    assert rec_map[("2026-12-20", "sanrenpuku_box5")]["return_yen"] == 2400


def test_all_skip_finished_day_records_zero_stake_and_never_overwrites_buy(tmp_path: Path) -> None:
    """全R見送り(BUY=0)の確定日でも0円精算済として記録され、既存のBUY精算済レコードは上書きしないこと。"""
    repo = DatabaseRepository(tmp_path / "skip_day.db")
    repo.upsert_race(
        {
            "race_id": "202606050511",
            "race_date": "2026-12-19",
            "venue_code": "06",
            "venue_name": "中山",
            "race_num": 11,
            "race_name": "テスト12/19",
            "surface": "turf",
            "distance": 1800,
            "is_finished": 1,
        }
    )
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    (docs_dir / "predictions.json").write_text(
        json.dumps(
            {
                "is_production_prediction": True,
                "races": [
                    {
                        "race_id": "202606050511",
                        "race_date": "2026-12-19",
                        "action": "SKIP",
                        "odds_status": "LOCKED_POST_RACE",
                        "wide_nagashi3_bet": {"type": "wide_nagashi_3", "action": "SKIP", "tickets": []},
                        "box_numbers": [1, 2, 3, 4, 5],
                        "optimal_bets": [],
                        "upset_bets": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    res = export_performance_history(docs_dir=docs_dir, repo=repo)
    assert res["settled_live_count"] == 2
    assert res["settled_live_dates"] == ["2026-12-19"]
    assert res["date_range"] == ["2026-12-19", "2026-12-19"]

    # 既に BUY=1 の実績が保存されている場合、0件見送りでは上書きされないこと
    perf = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    for rec in perf["daily_records"]:
        if rec["category"] == "sanrenpuku_box5":
            rec["buy_races"] = 1
            rec["hit_races"] = 1
            rec["stake_yen"] = 1000
            rec["return_yen"] = 5000
    (docs_dir / "performance_history.json").write_text(json.dumps(perf, ensure_ascii=False), encoding="utf-8")

    export_performance_history(docs_dir=docs_dir, repo=repo)
    perf2 = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    rec_map2 = {(r["date"], r["category"]): r for r in perf2["daily_records"]}
    assert rec_map2[("2026-12-19", "sanrenpuku_box5")]["buy_races"] == 1
    assert rec_map2[("2026-12-19", "sanrenpuku_box5")]["return_yen"] == 5000


def test_fetch_race_list_auto_refreshes_stale_pre_race_cache_for_past_date(tmp_path: Path) -> None:
    """過去日のrace_list_subキャッシュが未確定(shutuba.html)のままなら自動で1回force_refreshすること。"""
    from unittest.mock import MagicMock

    from jemi_yosou.config import Settings
    from jemi_yosou.scraper.cache_store import CachedResponse
    from jemi_yosou.scraper.client import NetkeibaClient
    from jemi_yosou.scraper.collector import NetkeibaCollector

    repo = DatabaseRepository(tmp_path / "stale_cache.db")
    stale_html = """
    <div class="RaceList_DataList">
      <p class="RaceList_DataTitle">5回 中山 6日目</p>
      <li class="RaceList_DataItem">
        <a href="../race/shutuba.html?race_id=202606050611">
          <div class="Race_Num">11R</div>
          <span class="ItemTitle">ディセンバーS</span>
          <span class="RaceList_ItemLong">芝1800m</span>
        </a>
      </li>
    </div>
    """
    fresh_html = stale_html.replace("shutuba.html", "result.html")

    stale_resp = CachedResponse(
        url="https://race.netkeiba.com/top/race_list_sub.html?kaisai_date=20261220",
        cache_type="race_list",
        status_code=200,
        content_type="text/html",
        encoding="utf-8",
        body_bytes=stale_html.encode("utf-8"),
        fetched_at="2026-12-19T12:00:00+00:00",
        from_cache=True,
    )
    fresh_resp = CachedResponse(
        url="https://race.netkeiba.com/top/race_list_sub.html?kaisai_date=20261220",
        cache_type="race_list",
        status_code=200,
        content_type="text/html",
        encoding="utf-8",
        body_bytes=fresh_html.encode("utf-8"),
        fetched_at="2026-12-22T00:00:00+00:00",
        from_cache=False,
    )

    mock_client = MagicMock(spec=NetkeibaClient)
    mock_client.get.side_effect = [stale_resp, fresh_resp]

    collector = NetkeibaCollector(settings=Settings(), repo=repo, client=mock_client)
    items = collector.fetch_race_list_for_date("2026-12-20", force_refresh=False)

    assert len(items) == 1
    assert items[0].is_finished is True
    assert mock_client.get.call_count == 2
    assert mock_client.get.call_args_list[1].kwargs["force_refresh"] is True
