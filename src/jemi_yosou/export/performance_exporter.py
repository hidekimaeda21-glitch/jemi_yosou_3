"""「的中率・回収率」ダッシュボード用の日別・買い目区分別実績 JSON 生成モジュール。

- `docs/backtest_report.json` のウォークフォワード検証実績（3連複5頭BOX・ワイドEV・3連複F EV）
- `docs/predictions.json` / `docs/win5.json` の確定済みレース実績（展開逆転穴馬ヒモ・抑え / WIN5 ミドル32点）
を統合し、`docs/performance_history.json` として出力する。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from jemi_yosou.db.repository import DatabaseRepository

CATEGORY_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "sanrenpuku_box5",
        "label": "3連複5頭BOX（EV≧1.80）",
        "group": "メインBOX",
        "description": "L3基礎複勝上位5頭 × L4 MC 同時EV≧1.80（1,000円固定）",
    },
    {
        "key": "quant_wide",
        "label": "通常定量EV厳選（ワイド）",
        "group": "定量EV厳選",
        "description": "1,000回MC同時確率 × オッズ EV≧1.25 のワイド厳選",
    },
    {
        "key": "quant_formation",
        "label": "通常定量EV厳選（3連複F）",
        "group": "定量EV厳選",
        "description": "1,000回MC同時確率 × オッズ EV≧1.60 の3連複フォーメーション",
    },
    {
        "key": "upset_overlay",
        "label": "展開逆転穴（ヒモ・抑え）",
        "group": "展開逆転穴",
        "description": "過去同条件・上がり実績・L2特注の穴馬ヒモ3連複/抑えワイド（EV≧1.50）",
    },
    {
        "key": "win5_middle",
        "label": "WIN5（ミドル最大32点）",
        "group": "WIN5",
        "description": "Layer 4最終1着確率 大域最適化フォーメーション（初期プリセット基準）",
    },
)


def _find_strategy_curve(
    backtest_data: dict[str, Any],
    strategy_name: str,
    ev_threshold: float,
) -> list[dict[str, Any]]:
    for row in backtest_data.get("strategy_matrix", []):
        if row.get("strategy") == strategy_name and abs(float(row.get("ev_threshold", -1.0)) - ev_threshold) < 1e-6:
            return list(row.get("equity_curve", []))
    return []


def _settle_upset_bets_from_db(
    repo: DatabaseRepository,
    predictions_data: dict[str, Any],
) -> dict[str, dict[str, int]]:
    """predictions.json 内の確定済みレースについて upset_bets を SQLite payouts で厳密精算する。"""
    races = predictions_data.get("races", [])
    if not races:
        return {}

    race_ids = [str(r["race_id"]) for r in races if r.get("race_id")]
    if not race_ids:
        return {}

    placeholders = ",".join("?" for _ in race_ids)
    finished_ids: set[str] = set()
    payout_map: dict[tuple[str, str, str], int] = {}

    with repo.connect() as conn:
        for row in conn.execute(
            f"SELECT race_id FROM races WHERE race_id IN ({placeholders}) AND is_finished = 1;",
            race_ids,
        ).fetchall():
            finished_ids.add(str(row["race_id"]))

        if finished_ids:
            fin_list = sorted(finished_ids)
            ph_f = ",".join("?" for _ in fin_list)
            for row in conn.execute(
                f"SELECT race_id, bet_type, combination, payout_yen FROM payouts WHERE race_id IN ({ph_f});",
                fin_list,
            ).fetchall():
                payout_map[(str(row["race_id"]), str(row["bet_type"]), str(row["combination"]))] = int(
                    row["payout_yen"]
                )

    daily: dict[str, dict[str, int]] = {}
    for r in races:
        rid = str(r.get("race_id") or "")
        if rid not in finished_ids:
            continue
        upset_bets = r.get("upset_bets") or []
        if not upset_bets:
            continue

        r_date = str(r["race_date"])
        rec = daily.setdefault(r_date, {"buy_races": 0, "hit_races": 0, "stake_yen": 0, "return_yen": 0})
        rec["buy_races"] += 1
        race_return = 0
        for ub in upset_bets:
            bt = str(ub.get("bet_type") or "")
            combo = str(ub.get("combination") or "")
            stake = int(ub.get("stake_yen") or 0)
            rec["stake_yen"] += stake
            pay_per_100 = payout_map.get((rid, bt, combo), 0)
            if pay_per_100 > 0 and stake > 0:
                race_return += int(pay_per_100 * (stake // 100))
        rec["return_yen"] += race_return
        if race_return > 0:
            rec["hit_races"] += 1

    return daily


def _settle_win5_from_db(
    repo: DatabaseRepository,
    win5_data: dict[str, Any],
    preset_key: str = "middle",
) -> dict[str, dict[str, int]]:
    """win5.json の確定済み対象日について指定プリセット（デフォルト middle）の的中・投資額を照合する。"""
    legs = win5_data.get("legs") or []
    presets = win5_data.get("presets") or {}
    if len(legs) != 5:
        return {}
    preset = presets.get(preset_key) or presets.get("standard")
    if not preset:
        return {}

    target_date = str(win5_data.get("target_date") or win5_data.get("race_date") or "")
    leg_ids = [str(leg["race_id"]) for leg in legs]
    placeholders = ",".join("?" for _ in leg_ids)

    winners_by_race: dict[str, set[int]] = {}
    finished_count = 0
    with repo.connect() as conn:
        finished_count = int(
            conn.execute(
                f"SELECT COUNT(*) FROM races WHERE race_id IN ({placeholders}) AND is_finished = 1;",
                leg_ids,
            ).fetchone()[0]
        )
        if finished_count < 5:
            return {}
        for row in conn.execute(
            f"SELECT race_id, horse_num FROM race_entries WHERE race_id IN ({placeholders}) AND finish_pos = 1;",
            leg_ids,
        ).fetchall():
            winners_by_race.setdefault(str(row["race_id"]), set()).add(int(row["horse_num"]))

    selections = preset.get("selections") or []
    if len(selections) != 5:
        return {}

    all_hit = True
    for leg_id, sel in zip(leg_ids, selections):
        win_nums = winners_by_race.get(leg_id, set())
        if not win_nums or not any(int(n) in win_nums for n in sel):
            all_hit = False
            break

    stake = int(preset.get("budget_yen") or 0)
    # WIN5公式払戻はnetkeibaの個別レースpayoutsテーブル外のため、的中時は参考値0（手元入力可）とし的中フラグを正確に計上
    return {
        target_date: {
            "buy_races": 1,
            "hit_races": 1 if all_hit else 0,
            "stake_yen": stake,
            "return_yen": 0,
        }
    }


def export_performance_history(
    docs_dir: Path,
    repo: Optional[DatabaseRepository] = None,
) -> Path:
    """日別・区分別の実績JSON（docs/performance_history.json）を生成・更新する。"""
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "performance_history.json"

    # 既存履歴があれば読み込んで過去日付を保持する
    merged_records: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for rec in prev.get("daily_records", []):
                key = (str(rec["date"]), str(rec["category"]))
                merged_records[key] = dict(rec)
        except Exception:
            pass

    # 1. backtest_report.json のウォークフォワード検証実績を取り込み
    bt_path = docs_dir / "backtest_report.json"
    if bt_path.exists():
        try:
            bt_data = json.loads(bt_path.read_text(encoding="utf-8"))
            curve_mapping = (
                ("sanrenpuku_box5", "sanrenpuku_box5_ev_l3_place", 1.80),
                ("quant_wide", "wide_ev", 1.25),
                ("quant_formation", "sanrenpuku_formation_ev", 1.60),
            )
            for cat_key, strat_name, ev_thr in curve_mapping:
                for pt in _find_strategy_curve(bt_data, strat_name, ev_thr):
                    d_str = str(pt["date"])
                    merged_records[(d_str, cat_key)] = {
                        "date": d_str,
                        "category": cat_key,
                        "buy_races": int(pt.get("buy_races", 0)),
                        "hit_races": int(pt.get("hit_races", 0)),
                        "stake_yen": int(pt.get("stake_yen", 0)),
                        "return_yen": int(pt.get("return_yen", 0)),
                        "source": "walk_forward_backtest",
                    }
        except Exception:
            pass

    # 2. predictions.json / win5.json の確定済みレースを SQLite 実払戻金と照合して反映
    if repo is not None:
        pred_path = docs_dir / "predictions.json"
        if pred_path.exists():
            try:
                pred_data = json.loads(pred_path.read_text(encoding="utf-8"))
                if pred_data.get("is_production_prediction", True):
                    for d_str, vals in _settle_upset_bets_from_db(repo, pred_data).items():
                        merged_records[(d_str, "upset_overlay")] = {
                            "date": d_str,
                            "category": "upset_overlay",
                            **vals,
                            "source": "settled_live_prediction",
                        }
            except Exception:
                pass

        win5_path = docs_dir / "win5.json"
        if win5_path.exists():
            try:
                w5_data = json.loads(win5_path.read_text(encoding="utf-8"))
                if w5_data.get("is_production_prediction", True):
                    for d_str, vals in _settle_win5_from_db(repo, w5_data, preset_key="middle").items():
                        merged_records[(d_str, "win5_middle")] = {
                            "date": d_str,
                            "category": "win5_middle",
                            **vals,
                            "source": "settled_live_prediction",
                        }
            except Exception:
                pass

    ordered_records = sorted(merged_records.values(), key=lambda x: (x["date"], x["category"]))
    dates = sorted({r["date"] for r in ordered_records})

    payload = {
        "schema_version": "3.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "date_range": [dates[0], dates[-1]] if dates else [],
        "categories": list(CATEGORY_SPECS),
        "daily_records": ordered_records,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
