"""物理隔離されたオラクル・リプレイ（テスト専用再現機能）。

【厳格な隔離ルール】
- 本モジュールは UI表示・払戻計算検算・互換JSON連携の動作確認専用です。
- 本番の学習・予測・バックテストコード（features / models / simulation / backtest）から
  本モジュールをインポートすることは tests/test_no_leakage.py で構造的に禁止されています。
- 生成されるすべてのJSONには `prediction_mode: "TEST_ORACLE_REPLAY"` および
  `is_production_prediction: false` が強制付与されます。
- デフォルト出力先は `data/test_replay/` に固定され、本番 `docs/` を誤上書きしません。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from jemi_yosou.db.repository import DatabaseRepository


def build_oracle_replay_payloads(
    repo: DatabaseRepository,
    race_date: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """指定開催日の確定済みレース結果から、テスト専用の再現JSON（predictions / win5）を合成する。"""
    with repo.connect() as conn:
        races = conn.execute(
            """
            SELECT * FROM races
            WHERE race_date = ? AND is_finished = 1
            ORDER BY venue_code ASC, race_num ASC;
            """,
            (race_date,),
        ).fetchall()

        if not races:
            raise ValueError(f"確定済みレースが見つかりません: {race_date}")

        race_payloads: list[dict[str, Any]] = []
        win5_legs: list[dict[str, Any]] = []
        win5_winning_selections: list[list[int]] = []

        for r in races:
            rid = r["race_id"]
            entries = conn.execute(
                """
                SELECT * FROM race_entries
                WHERE race_id = ?
                ORDER BY COALESCE(finish_pos, 999) ASC, horse_num ASC;
                """,
                (rid,),
            ).fetchall()
            payouts = conn.execute(
                "SELECT bet_type, combination, payout_yen, popularity FROM payouts WHERE race_id = ?;",
                (rid,),
            ).fetchall()

            finished_entries = [e for e in entries if e["finish_pos"] is not None]
            top5_nums = sorted([int(e["horse_num"]) for e in finished_entries[:5]])
            winner_num = int(finished_entries[0]["horse_num"]) if finished_entries else None

            payout_by_type: dict[str, list[dict[str, Any]]] = {}
            for p in payouts:
                payout_by_type.setdefault(p["bet_type"], []).append(dict(p))

            sanrenpuku_pay = (
                payout_by_type.get("sanrenpuku", [{}])[0].get("payout_yen", 0)
                if payout_by_type.get("sanrenpuku")
                else 0
            )
            tansho_pay = (
                payout_by_type.get("tansho", [{}])[0].get("payout_yen", 0) if payout_by_type.get("tansho") else 0
            )

            # 確定着順どおりの合成確率（テスト視覚化用）
            horses_json: list[dict[str, Any]] = []
            for e in entries:
                fpos = e["finish_pos"]
                win_p = 0.85 if fpos == 1 else (0.05 if fpos in (2, 3) else 0.005)
                place_p = 0.95 if (fpos is not None and fpos <= 3) else 0.02
                win_odds = float(e["win_odds"]) if e["win_odds"] else 0.0
                horses_json.append(
                    {
                        "frame_num": e["frame_num"],
                        "horse_num": int(e["horse_num"]),
                        "horse_id": e["horse_id"],
                        "horse_name": e["horse_name"],
                        "finish_pos_actual": fpos,
                        "l3_base_win_prob": win_p,
                        "l3_base_place_prob": place_p,
                        "l4_final_win_prob": win_p,
                        "l4_final_place_prob": place_p,
                        "win_odds": win_odds,
                        "win_ev": round(win_p * win_odds, 3) if win_odds else 0.0,
                        "traffic_risk": 0.0,
                        "visual_note_decay": {"active": False, "weight": 0.0, "summary": None},
                    }
                )
            horses_json.sort(key=lambda x: x["horse_num"])

            race_obj = {
                "race_id": rid,
                "race_date": race_date,
                "race_no": int(r["race_num"]),
                "race_num": int(r["race_num"]),
                "venue": r["venue_name"],
                "race_name": r["race_name"],
                "start_time": str(r["start_time"] or ""),
                "rank": "S",
                "confidence": 99.0,
                "action": "BUY",
                "skip_reason": None,
                "box_numbers": top5_nums,
                "baseline_bet": {
                    "type": "sanrenpuku_box_5",
                    "cost_yen": 1000,
                    "expected_value": round(sanrenpuku_pay / 1000.0, 3) if sanrenpuku_pay else 0.0,
                    "hit_prob": 1.0 if len(top5_nums) >= 3 else 0.0,
                    "actual_payout_yen": sanrenpuku_pay,
                },
                "optimal_bets": (
                    [
                        {
                            "bet_type": "tansho",
                            "combination": str(winner_num),
                            "prob": 0.85,
                            "odds": round(tansho_pay / 100.0, 1) if tansho_pay else 0.0,
                            "ev": round(0.85 * (tansho_pay / 100.0), 3) if tansho_pay else 0.0,
                            "stake_yen": 100,
                            "actual_payout_yen": tansho_pay,
                        }
                    ]
                    if winner_num is not None
                    else []
                ),
                "actual_payouts": payout_by_type,
                "simulation_summary": {
                    "n_trials": 0,
                    "expected_pace": "ORACLE_REPLAY",
                    "pace_distribution": {"SLOW": 0.0, "MIDDLE": 1.0, "HIGH": 0.0},
                },
                "horses": horses_json,
            }
            race_payloads.append(race_obj)

            if r["is_win5_leg"] == 1 and winner_num is not None:
                win5_legs.append(
                    {
                        "leg_index": len(win5_legs) + 1,
                        "race_id": rid,
                        "venue": r["venue_name"],
                        "race_num": int(r["race_num"]),
                        "race_name": r["race_name"],
                        "candidates": [
                            {
                                "horse_num": int(e["horse_num"]),
                                "horse_name": e["horse_name"],
                                "l4_final_win_prob": 0.90 if idx == 0 else 0.05,
                                "win_odds": float(e["win_odds"]) if e["win_odds"] else 0.0,
                                "ev": 1.0,
                            }
                            for idx, e in enumerate(finished_entries[:3])
                        ],
                    }
                )
                win5_winning_selections.append([winner_num])

    now_iso = datetime.now(timezone.utc).isoformat()
    common_meta = {
        "schema_version": "3.0",
        "prediction_mode": "TEST_ORACLE_REPLAY",
        "is_production_prediction": False,
        "warning": "確定結果から合成したテスト・動作確認専用出力です（本番予想ではありません）",
        "race_date": race_date,
        "available_dates": [race_date],
        "generated_at": now_iso,
    }

    predictions_json = {
        **common_meta,
        "races": race_payloads,
    }

    win5_json = {
        **common_meta,
        "target_date": race_date,
        "legs": win5_legs,
        "presets": {
            "oracle_exact": {
                "label": "オラクル正解(1点・テスト専用)",
                "budget_yen": 100 if win5_winning_selections else 0,
                "points": 1 if win5_winning_selections else 0,
                "selections": win5_winning_selections,
                "est_hit_prob": 1.0 if win5_winning_selections else 0.0,
            }
        },
    }
    return predictions_json, win5_json


def export_oracle_replay(
    repo: DatabaseRepository,
    race_date: str,
    output_dir: Optional[Path] = None,
) -> tuple[Path, Path]:
    """オラクル・リプレイJSONを安全なテスト専用ディレクトリ（デフォルト data/test_replay）へ出力する。"""
    out = output_dir or (repo.db_path.parent / "test_replay")
    out.mkdir(parents=True, exist_ok=True)
    preds, win5 = build_oracle_replay_payloads(repo, race_date)

    pred_path = out / "predictions.json"
    win5_path = out / "win5.json"
    pred_path.write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
    win5_path.write_text(json.dumps(win5, ensure_ascii=False, indent=2), encoding="utf-8")
    return pred_path, win5_path
