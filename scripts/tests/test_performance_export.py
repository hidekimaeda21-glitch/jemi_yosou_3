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
