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

        # 202606050401 の払戻金（3連複 1-3-5 = 4200円、ワイド 1-3 = 650円、ワイド 1-12 = 1850円）＋WIN5確定払戻
        conn.execute(
            """
            INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
            VALUES
                ('202606050401', 'sanrenpuku', '1-3-5', 4200, 12, '2026-12-13T10:00:00Z'),
                ('202606050401', 'wide', '1-3', 650, 4, '2026-12-13T10:00:00Z'),
                ('202606050401', 'wide', '1-12', 1850, 10, '2026-12-13T10:00:00Z'),
                ('202606050405', 'win5', '1-2-3-4-5', 1250000, NULL, '2026-12-13T10:00:00Z');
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
    assert win5["return_yen"] == 1_250_000
    assert win5["status"] == "SETTLED"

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


def test_refunds_for_scratched_excluded_and_not_pulled_up(tmp_path: Path) -> None:
    """H-2：取消・除外馬を含む買い目はJRA規則通り返還し、「中止（競走中止）」馬は返還対象外であること。"""
    repo = DatabaseRepository(tmp_path / "refunds.db")
    with repo.transaction() as conn:
        # R1：2番=取消、3番=中止（2番のみ返還・3番は不的中損失のまま）
        conn.execute(
            """
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name,
                surface, distance, field_size, is_finished, race_status, updated_at
            ) VALUES (
                '202606050601', '2026-12-20', '06', '中山', 9, '返還テスト1',
                'turf', 1600, 12, 1, 'FINISHED', '2026-12-20T10:00:00Z'
            );
            """
        )
        conn.execute(
            """
            INSERT INTO race_entries (
                race_id, horse_id, frame_num, horse_num, horse_name, finish_pos, finish_status, updated_at
            ) VALUES
                ('202606050601', 'h1', 1, 1, '軸馬', 1, 'OK', '2026-12-20T10:00:00Z'),
                ('202606050601', 'h2', 2, 2, '取消馬', NULL, '取消', '2026-12-20T10:00:00Z'),
                ('202606050601', 'h3', 3, 3, '中止馬', NULL, '中止', '2026-12-20T10:00:00Z'),
                ('202606050601', 'h4', 4, 4, '相手4', 2, 'OK', '2026-12-20T10:00:00Z');
            """
        )
        conn.execute(
            """
            INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
            VALUES ('202606050601', 'wide', '1-4', 500, 3, '2026-12-20T10:00:00Z');
            """
        )
        # R2：軸馬1番が除外 → ワイド◎軸流し3点は全額返還（buy_races=0, refund_yen=900）
        conn.execute(
            """
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name,
                surface, distance, field_size, is_finished, race_status, updated_at
            ) VALUES (
                '202606050602', '2026-12-20', '06', '中山', 10, '返還テスト2',
                'turf', 1600, 12, 1, 'FINISHED', '2026-12-20T10:00:00Z'
            );
            """
        )
        conn.execute(
            """
            INSERT INTO race_entries (
                race_id, horse_id, frame_num, horse_num, horse_name, finish_pos, finish_status, updated_at
            ) VALUES ('202606050602', 'h10', 1, 1, '除外軸', NULL, '除外', '2026-12-20T10:00:00Z');
            """
        )

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    (docs_dir / "predictions.json").write_text(
        json.dumps(
            {
                "is_production_prediction": True,
                "races": [
                    {
                        "race_id": "202606050601",
                        "race_date": "2026-12-20",
                        "action": "BUY",
                        "box_numbers": [1, 2, 3, 4, 5],  # 2番を含む6点=600円返還、残り4点=400円有効
                        "wide_nagashi3_bet": {
                            "type": "wide_nagashi_3",
                            "action": "BUY",
                            "unit_yen": 300,
                            "tickets": [
                                {"bet_type": "wide", "combination": "1-2", "stake_yen": 300},  # 取消返還
                                {"bet_type": "wide", "combination": "1-3", "stake_yen": 300},  # 中止(返還なし)
                                {"bet_type": "wide", "combination": "1-4", "stake_yen": 300},  # 的中 1,500円
                            ],
                        },
                        "optimal_bets": [],
                        "upset_bets": [],
                    },
                    {
                        "race_id": "202606050602",
                        "race_date": "2026-12-20",
                        "action": "SKIP",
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
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    export_performance_history(docs_dir=docs_dir, repo=repo)
    perf = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    rec_map = {(r["date"], r["category"]): r for r in perf["daily_records"]}

    wn3 = rec_map[("2026-12-20", "wide_nagashi3")]
    assert wn3["buy_races"] == 1  # R2は全額返還なので buy_races にカウントしない
    assert wn3["hit_races"] == 1
    assert wn3["stake_yen"] == 600  # R1の 1-3(中止) + 1-4(的中) のみ有効
    assert wn3["return_yen"] == 1500
    assert wn3["refund_yen"] == 1200  # R1 300円 + R2 900円

    box = rec_map[("2026-12-20", "sanrenpuku_box5")]
    assert box["buy_races"] == 1
    assert box["stake_yen"] == 400
    assert box["refund_yen"] == 600


def test_win5_partial_full_canceled_refund_and_pending_payout_guard(tmp_path: Path, caplog) -> None:
    """H-2/H-3：WIN5の取消返還・中止全額返還・的中払戻未取得時HIT_PAYOUT_PENDING保留・同着合算を検証。"""
    import logging

    repo = DatabaseRepository(tmp_path / "win5_edge.db")
    with repo.transaction() as conn:
        for i in range(1, 6):
            rid = f"2026060507{i:02d}"
            conn.execute(
                """
                INSERT INTO races (
                    race_id, race_date, venue_code, venue_name, race_num, race_name,
                    surface, distance, field_size, is_finished, race_status, updated_at
                ) VALUES (?, '2026-12-20', '06', '中山', ?, ?, 'turf', 1600, 12, 1, 'FINISHED', '2026-12-20T10:00:00Z');
                """,
                (rid, 7 + i, f"WIN5テスト{i}R"),
            )
            conn.execute(
                """
                INSERT INTO race_entries (
                    race_id, horse_id, frame_num, horse_num, horse_name, finish_pos, finish_status, updated_at
                ) VALUES (?, ?, 1, ?, ?, 1, 'OK', '2026-12-20T10:00:00Z');
                """,
                (rid, f"w{i}_1", i, f"勝馬{i}"),
            )
        # 1R目の6番が取消 → 32点([1,6],[2,7],[3,8],[4,9],[5,10]) が 16点(有効1,600円・返還1,600円)へ縮小
        conn.execute(
            """
            INSERT INTO race_entries (
                race_id, horse_id, frame_num, horse_num, horse_name, finish_pos, finish_status, updated_at
            ) VALUES ('202606050701', 'w1_6', 6, 6, '取消馬6', NULL, '取消', '2026-12-20T10:00:00Z');
            """
        )

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    win5_doc = {
        "is_production_prediction": True,
        "target_date": "2026-12-20",
        "legs": [{"race_id": f"2026060507{i:02d}"} for i in range(1, 6)],
        "presets": {
            "middle": {
                "budget_yen": 3200,
                "selections": [[1, 6], [2, 7], [3, 8], [4, 9], [5, 10]],
            }
        },
    }
    (docs_dir / "win5.json").write_text(json.dumps(win5_doc), encoding="utf-8")

    # 1) 的中だが payouts に win5 行が無い → 0円確定せず HIT_PAYOUT_PENDING 保留＆警告ログ
    with caplog.at_level(logging.WARNING):
        res1 = export_performance_history(docs_dir=docs_dir, repo=repo)
    assert any("HIT_PAYOUT_PENDING" in rec.message for rec in caplog.records)
    assert len(res1["pending_payout_records"]) == 1
    pending = res1["pending_payout_records"][0]
    assert pending["status"] == "HIT_PAYOUT_PENDING"
    assert pending["return_yen"] is None
    assert pending["stake_yen"] == 1600
    assert pending["refund_yen"] == 1600
    perf1 = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    assert all(r["category"] != "win5_middle" for r in perf1["daily_records"])

    # 2) 5R目が1着同着(5番と10番)で payouts に2組登録 → 両方とも的中組なので合算払戻＆SETTLEDへ昇格
    with repo.transaction() as conn:
        conn.execute(
            """
            INSERT INTO race_entries (
                race_id, horse_id, frame_num, horse_num, horse_name, finish_pos, finish_status, updated_at
            ) VALUES ('202606050705', 'w5_10', 8, 10, '同着勝馬10', 1, 'OK', '2026-12-20T10:00:00Z');
            """
        )
        conn.execute(
            """
            INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
            VALUES
                ('202606050705', 'win5', '1-2-3-4-5', 500000, NULL, '2026-12-20T10:00:00Z'),
                ('202606050705', 'win5', '1-2-3-4-10', 300000, NULL, '2026-12-20T10:00:00Z');
            """
        )
    res2 = export_performance_history(docs_dir=docs_dir, repo=repo)
    assert res2["pending_payout_records"] == []
    perf2 = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    w5 = next(r for r in perf2["daily_records"] if r["category"] == "win5_middle")
    assert w5["status"] == "SETTLED"
    assert w5["stake_yen"] == 1600
    assert w5["refund_yen"] == 1600
    assert w5["return_yen"] == 800_000

    # 3) 1レースでも CANCELED なら全額返還 (CANCELED_REFUND)
    repo_c = DatabaseRepository(tmp_path / "win5_canceled.db")
    with repo_c.transaction() as conn:
        for i in range(1, 6):
            st = "CANCELED" if i == 3 else "FINISHED"
            fin = 0 if i == 3 else 1
            conn.execute(
                """
                INSERT INTO races (
                    race_id, race_date, venue_code, venue_name, race_num, race_name,
                    surface, distance, field_size, is_finished, race_status, updated_at
                ) VALUES (?, '2026-12-20', '06', '中山', ?, ?, 'turf', 1600, 12, ?, ?, '2026-12-20T10:00:00Z');
                """,
                (f"2026060507{i:02d}", 7 + i, f"WIN5中止{i}R", fin, st),
            )
    docs_c = tmp_path / "docs_c"
    docs_c.mkdir(parents=True)
    (docs_c / "win5.json").write_text(json.dumps(win5_doc), encoding="utf-8")
    export_performance_history(docs_dir=docs_c, repo=repo_c)
    perf_c = json.loads((docs_c / "performance_history.json").read_text(encoding="utf-8"))
    w5_c = next(r for r in perf_c["daily_records"] if r["category"] == "win5_middle")
    assert w5_c["status"] == "CANCELED_REFUND"
    assert w5_c["buy_races"] == 0 and w5_c["stake_yen"] == 0 and w5_c["refund_yen"] == 3200


def test_find_unsettled_prediction_dates_respects_lookback_and_canceled(tmp_path: Path) -> None:
    """H-2：中止レース(CANCELED)および14日超の過去開催日は無限再取得対象に含めないこと。"""
    from jemi_yosou.export.performance_exporter import find_unsettled_prediction_dates

    repo = DatabaseRepository(tmp_path / "unsettled_guard.db")
    repo.upsert_race(
        {
            "race_id": "202606050511",
            "race_date": "2026-12-19",
            "venue_code": "06",
            "venue_name": "中山",
            "race_num": 11,
            "race_name": "中止テストR",
            "surface": "turf",
            "is_finished": 0,
            "race_status": "CANCELED",
        }
    )
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    (docs_dir / "predictions.json").write_text(
        json.dumps(
            {
                "is_production_prediction": True,
                "races": [
                    {"race_id": "202605010111", "race_date": "2026-11-01"},  # 14日超の過去欠損
                    {"race_id": "202606050511", "race_date": "2026-12-19"},  # 中止済み
                    {"race_id": "202606050611", "race_date": "2026-12-20"},  # 直近・未確定
                ],
            }
        ),
        encoding="utf-8",
    )
    assert find_unsettled_prediction_dates(docs_dir, repo, today_jst="2026-12-22", max_lookback_days=14) == [
        "2026-12-20"
    ]


def test_optimal_bets_overlap_preserves_quant_ev_settlement(tmp_path: Path) -> None:
    """H-4：source_strategies=['quant_wide','upset_overlay'] の重複買い目が両区分で漏れなく精算されること。"""
    repo = DatabaseRepository(tmp_path / "overlap_h4.db")
    with repo.transaction() as conn:
        conn.execute(
            """
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name,
                surface, distance, field_size, is_finished, race_status, updated_at
            ) VALUES (
                '202606050612', '2026-12-20', '06', '中山', 12, '重複テスト',
                'turf', 1600, 12, 1, 'FINISHED', '2026-12-20T10:00:00Z'
            );
            """
        )
        conn.execute(
            """
            INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
            VALUES ('202606050612', 'wide', '1-11', 900, 10, '2026-12-20T10:00:00Z');
            """
        )

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    (docs_dir / "predictions.json").write_text(
        json.dumps(
            {
                "is_production_prediction": True,
                "races": [
                    {
                        "race_id": "202606050612",
                        "race_date": "2026-12-20",
                        "action": "SKIP",
                        "box_numbers": [1, 2, 3, 4, 5],
                        "optimal_bets": [
                            {
                                "bet_type": "wide",
                                "combination": "1-11",
                                "stake_yen": 300,
                                "upset_stake_yen": 200,
                                "source_strategies": ["quant_wide", "upset_overlay"],
                                "is_quant_bet": True,
                                "is_upset_bet": True,
                            }
                        ],
                        "upset_bets": [
                            {
                                "bet_type": "wide",
                                "combination": "1-11",
                                "stake_yen": 200,
                                "source_strategies": ["upset_overlay"],
                                "is_quant_bet": False,
                                "is_upset_bet": True,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    export_performance_history(docs_dir=docs_dir, repo=repo)
    perf = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    rec_map = {(r["date"], r["category"]): r for r in perf["daily_records"]}

    qw = rec_map[("2026-12-20", "quant_wide")]
    assert qw["buy_races"] == 1 and qw["hit_races"] == 1
    assert qw["stake_yen"] == 300 and qw["return_yen"] == 2700

    up = rec_map[("2026-12-20", "upset_overlay")]
    assert up["buy_races"] == 1 and up["hit_races"] == 1
    assert up["stake_yen"] == 200 and up["return_yen"] == 1800


def test_oos_mark_accuracy_computation() -> None:
    import pandas as pd

    from jemi_yosou.backtest.walk_forward import _compute_mark_accuracy_from_oos

    oos_df = pd.DataFrame(
        [
            {"race_id": "R1", "race_date": "2026-12-05", "horse_num": 1, "target_win": 0, "target_place": 1},
            {"race_id": "R1", "race_date": "2026-12-05", "horse_num": 2, "target_win": 1, "target_place": 1},
            {"race_id": "R1", "race_date": "2026-12-05", "horse_num": 3, "target_win": 0, "target_place": 0},
            {"race_id": "R1", "race_date": "2026-12-05", "horse_num": 4, "target_win": 0, "target_place": 1},
            {"race_id": "R1", "race_date": "2026-12-05", "horse_num": 5, "target_win": 0, "target_place": 0},
            {"race_id": "R1", "race_date": "2026-12-05", "horse_num": 6, "target_win": 0, "target_place": 0},
        ]
    )
    # 印順序（L3基礎複勝降順・同値馬番昇順）: ◎2 -> ○4 -> ▲1 -> △1:5 -> △2:3
    l3_place = {"R1": {2: 0.60, 4: 0.50, 1: 0.40, 5: 0.30, 3: 0.30, 6: 0.10}}
    payouts = {
        "R1": {
            "tansho": {"2": 320},
            "fukusho": {"2": 140, "4": 250, "1": 180},
        }
    }
    acc, daily = _compute_mark_accuracy_from_oos(oos_df, payouts, l3_place)
    by_key = {row["key"]: row for row in acc}

    assert by_key["honmei"]["win_hits"] == 1
    assert by_key["honmei"]["place_hits"] == 1
    assert by_key["honmei"]["win_rate"] == 1.0
    assert by_key["honmei"]["place_rate"] == 1.0
    assert by_key["honmei"]["tansho_roi_pct"] == 320.0
    assert by_key["honmei"]["fukusho_roi_pct"] == 140.0

    assert by_key["taikou"]["place_hits"] == 1 and by_key["taikou"]["fukusho_roi_pct"] == 250.0
    assert by_key["tanana"]["place_hits"] == 1 and by_key["tanana"]["fukusho_roi_pct"] == 180.0
    assert by_key["renshita1"]["place_hits"] == 0 and by_key["renshita1"]["fukusho_roi_pct"] == 0.0
    assert by_key["renshita2"]["place_hits"] == 0 and by_key["renshita2"]["fukusho_roi_pct"] == 0.0
    assert len(daily) == 5
    assert all(d["source"] == "walk_forward_backtest" for d in daily)


def test_mark_accuracy_settlement_small_field_scratch_and_live_override(tmp_path: Path) -> None:
    from jemi_yosou.export.performance_exporter import _extract_race_marks

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)

    # backtest_report.json に同日(2026-12-20)のWF印レコードを入れても本番確定結果が優先されること
    (docs_dir / "backtest_report.json").write_text(
        json.dumps(
            {
                "strategy_matrix": [],
                "mark_daily_records": [
                    {
                        "date": "2026-12-20",
                        "mark": "honmei",
                        "symbol": "◎",
                        "label": "本命",
                        "races": 9,
                        "win_hits": 0,
                        "place_hits": 0,
                        "tansho_return_yen": 0,
                        "fukusho_return_yen": 0,
                    },
                    {
                        "date": "2026-12-05",
                        "mark": "honmei",
                        "symbol": "◎",
                        "label": "本命",
                        "races": 10,
                        "win_hits": 3,
                        "place_hits": 6,
                        "tansho_return_yen": 900,
                        "fukusho_return_yen": 850,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 8頭立てのうち1頭が取消 -> 有効出走7頭のため JRA 複勝圏は 2着内
    repo = DatabaseRepository(tmp_path / "marks.db")
    with repo.transaction() as conn:
        conn.execute(
            """
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name,
                surface, distance, field_size, is_finished, updated_at
            ) VALUES (
                '202606050610', '2026-12-20', '06', '中山', 10, '少頭数テスト',
                'turf', 2000, 8, 1, '2026-12-20T10:00:00Z'
            );
            """
        )
        entries = [
            (1, 1, ""),
            (2, 2, ""),
            (3, 3, ""),  # 7頭有効なので3着は複勝圏外
            (4, 4, ""),
            (5, 5, ""),
            (6, None, "取消"),  # ☆馬が取消 -> 分母から除外
            (7, 6, ""),
            (8, 7, ""),
        ]
        for hn, fp, fs in entries:
            conn.execute(
                """
                INSERT INTO race_entries (
                    race_id, horse_id, frame_num, horse_num, horse_name, finish_pos, finish_status, updated_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, '2026-12-20T10:00:00Z');
                """,
                ("202606050610", f"H{hn}", hn, f"馬{hn}", fp, fs),
            )
        conn.execute(
            """
            INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
            VALUES
                ('202606050610', 'tansho', '1', 210, 1, '2026-12-20T10:00:00Z'),
                ('202606050610', 'fukusho', '1', 120, 1, '2026-12-20T10:00:00Z'),
                ('202606050610', 'fukusho', '2', 190, 2, '2026-12-20T10:00:00Z');
            """
        )

    race_doc = {
        "race_id": "202606050610",
        "race_date": "2026-12-20",
        "wide_nagashi3_bet": {"axis_horse_num": 1, "partner_horse_nums": [2, 3, 4]},
        "box_numbers": [1, 2, 3, 4, 5],
        "upset_candidates": [{"horse_num": 6}, {"horse_num": 7}],
        "horses": [
            {"horse_num": i, "l4_final_win_prob": 0.25 - i * 0.02, "l4_final_place_prob": 0.55 - i * 0.04}
            for i in range(1, 9)
        ],
    }
    extracted = _extract_race_marks(race_doc)
    assert [(k, hn) for k, _s, _l, hn in extracted] == [
        ("honmei", 1),
        ("taikou", 2),
        ("tanana", 3),
        ("renshita1", 4),
        ("renshita2", 5),
        ("ana", 6),
        ("ana", 7),
    ]

    (docs_dir / "predictions.json").write_text(
        json.dumps({"is_production_prediction": True, "races": [race_doc]}),
        encoding="utf-8",
    )
    export_performance_history(docs_dir=docs_dir, repo=repo)
    perf = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    assert len(perf["mark_specs"]) == 6

    m_map = {(r["date"], r["mark"]): r for r in perf["mark_daily_records"]}
    # 過去WFは保持
    assert m_map[("2026-12-05", "honmei")]["source"] == "walk_forward_backtest"
    assert m_map[("2026-12-05", "honmei")]["races"] == 10
    # 同日は本番確定結果が優先
    h = m_map[("2026-12-20", "honmei")]
    assert h["source"] == "settled_live_prediction"
    assert h["races"] == 1 and h["win_hits"] == 1 and h["place_hits"] == 1
    assert h["tansho_return_yen"] == 210 and h["fukusho_return_yen"] == 120
    # 7頭有効のため3着(馬3)は複勝圏外
    assert m_map[("2026-12-20", "taikou")]["place_hits"] == 1
    assert m_map[("2026-12-20", "tanana")]["place_hits"] == 0
    # ☆馬6は取消のため除外され、☆は馬7の1頭のみカウント
    assert m_map[("2026-12-20", "ana")]["races"] == 1
    assert m_map[("2026-12-20", "ana")]["place_hits"] == 0

