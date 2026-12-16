"""的中率・回収率トラッカー用の日別・区分別実績エクスポートテスト。"""

from __future__ import annotations

import json
from pathlib import Path

from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.performance_exporter import export_performance_history


def test_export_performance_history_aggregates_backtest_and_settled_upset_bets(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)

    # 最小限の backtest_report.json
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
                            }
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
                            {"date": "2026-12-05", "buy_races": 2, "hit_races": 0, "stake_yen": 600, "return_yen": 0}
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # 確定レース + 払戻金をSQLiteへ登録
    repo = DatabaseRepository(tmp_path / "perf.db")
    with repo.transaction() as conn:
        conn.execute(
            """
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name,
                surface, distance, field_size, is_finished, updated_at
            ) VALUES (
                '202606050411', '2026-12-13', '06', '中山', 11, 'テストS',
                'turf', 1600, 12, 1, '2026-12-13T10:00:00Z'
            );
            """
        )
        conn.execute(
            """
            INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
            VALUES ('202606050411', 'wide', '1-12', 1850, 10, '2026-12-13T10:00:00Z');
            """
        )

    # predictions.json に upset_bets を設定
    (docs_dir / "predictions.json").write_text(
        json.dumps(
            {
                "is_production_prediction": True,
                "races": [
                    {
                        "race_id": "202606050411",
                        "race_date": "2026-12-13",
                        "upset_bets": [
                            {"bet_type": "wide", "combination": "1-12", "stake_yen": 200},
                            {"bet_type": "sanrenpuku", "combination": "1-2-12", "stake_yen": 100},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_path = export_performance_history(docs_dir=docs_dir, repo=repo)
    data = json.loads(out_path.read_text(encoding="utf-8"))

    assert data["date_range"] == ["2026-12-05", "2026-12-13"]
    assert len(data["categories"]) == 5

    upset_recs = [r for r in data["daily_records"] if r["category"] == "upset_overlay"]
    assert len(upset_recs) == 1
    assert upset_recs[0]["stake_yen"] == 300
    assert upset_recs[0]["return_yen"] == 3700  # 1850 * (200 / 100)
    assert upset_recs[0]["hit_races"] == 1
