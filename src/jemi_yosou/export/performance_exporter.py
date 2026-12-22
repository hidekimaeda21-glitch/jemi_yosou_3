"""「的中率・回収率」ダッシュボード用の日別・買い目区分別実績 JSON 生成・自動精算モジュール。

月曜 07:00 JST の `collect-results` 完了直後に `jemi settle-performance` から実行され、
前週末の `docs/predictions.json` および `docs/win5.json` に記載された全5区分：
  1. `sanrenpuku_box5` : 3連複5頭BOX（EV≧1.80、BUY判定レース 1,000円固定）
  2. `quant_wide`      : 通常定量EV厳選（ワイド）
  3. `quant_formation` : 通常定量EV厳選（3連複フォーメーション）
  4. `upset_overlay`   : 展開逆転穴（ヒモ3連複・抑えワイド）
  5. `win5_middle`     : WIN5（ミドル最大32点基準）
を SQLite の確定結果・実払戻金（`payouts` / `race_entries`）と1円単位で厳密照合し、
過去の蓄積実績（`docs/performance_history.json` / `docs/backtest_report.json`）と
非破壊マージして `docs/performance_history.json` を最新化する。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

from jemi_yosou.db.repository import DatabaseRepository

CATEGORY_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "wide_nagashi3",
        "label": "【メイン①】ワイド ◎軸流し3点（900円・EV≧1.20）",
        "group": "メイン2本立て",
        "description": "安定収益の柱：L4最終複勝1位◎ → 2〜4位○▲△ の3点（300円×3点＝900円固定・EV≧1.20）",
    },
    {
        "key": "sanrenpuku_box5",
        "label": "【メイン②】3連複5頭BOX（1,000円・EV≧1.80）",
        "group": "メイン2本立て",
        "description": "高配当狙いの柱：上位5頭BOX × L4 MC 同時EV≧1.80（100円×10点＝1,000円固定）",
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


def _normalize_combo(combo: str) -> str:
    """組番文字列（例 '3-1-12' や '12-3'）を数値昇順のハイフン区切りへ正規化する。"""
    parts = [p.strip() for p in combo.replace("=", "-").split("-") if p.strip().isdigit()]
    if not parts:
        return combo.strip()
    return "-".join(str(x) for x in sorted(int(p) for p in parts))


def _settle_predictions_all_categories(
    repo: DatabaseRepository,
    predictions_data: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    """predictions.json 内の確定済みレースを SQLite 実払戻金と厳密照合し、メイン2本立て＋各区分を日別集計する。"""
    races = predictions_data.get("races", [])
    if not races:
        return {}

    race_ids = [str(r["race_id"]) for r in races if r.get("race_id")]
    if not race_ids:
        return {}

    placeholders = ",".join("?" for _ in race_ids)
    finished_ids: set[str] = set()
    # 同着複数払戻にも対応するため合算辞書で保持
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
                k = (str(row["race_id"]), str(row["bet_type"]), _normalize_combo(str(row["combination"])))
                payout_map[k] = payout_map.get(k, 0) + int(row["payout_yen"])

    if not finished_ids:
        return {}

    daily: dict[tuple[str, str], dict[str, int]] = {}

    def _add(date_str: str, cat_key: str, stake: int, ret: int) -> None:
        rec = daily.setdefault(
            (date_str, cat_key),
            {"buy_races": 0, "hit_races": 0, "stake_yen": 0, "return_yen": 0},
        )
        rec["buy_races"] += 1
        rec["stake_yen"] += stake
        rec["return_yen"] += ret
        if ret > 0:
            rec["hit_races"] += 1

    finished_dates: set[str] = set()
    for r in races:
        rid = str(r.get("race_id") or "")
        if rid not in finished_ids:
            continue
        r_date = str(r["race_date"])
        finished_dates.add(r_date)

        # 0. 【メイン①】ワイド ◎軸流し3点（300円×3点＝900円固定・wide_nagashi3_bet.action == "BUY"）
        wn3 = r.get("wide_nagashi3_bet") or {}
        if wn3.get("type") == "wide_nagashi_3" and wn3.get("action") == "BUY":
            wn3_tickets = wn3.get("tickets") or []
            m_stake = 0
            m_ret = 0
            for t in wn3_tickets:
                st = int(t.get("stake_yen") or wn3.get("unit_yen") or 300)
                combo = _normalize_combo(str(t.get("combination") or ""))
                m_stake += st
                pay100 = payout_map.get((rid, "wide", combo), 0)
                if pay100 > 0 and st > 0:
                    m_ret += int(pay100 * (st // 100))
            if m_stake > 0:
                _add(r_date, "wide_nagashi3", m_stake, m_ret)

        # 1. 【メイン②】3連複5頭BOX（action == "BUY" のみ 1,000円固定・10通り精算）
        box_nums = [int(x) for x in (r.get("box_numbers") or [])]
        if r.get("action") == "BUY" and len(box_nums) == 5:
            sorted_box = sorted(box_nums)
            box_ret = 0
            for a, b, c in combinations(sorted_box, 3):
                combo = f"{a}-{b}-{c}"
                box_ret += payout_map.get((rid, "sanrenpuku", combo), 0)
            _add(r_date, "sanrenpuku_box5", 1000, box_ret)

        # 2. 通常定量EV厳選（ワイド）＆ 3. 通常定量EV厳選（3連複F）
        opt_bets = r.get("optimal_bets") or []
        wide_tickets = [t for t in opt_bets if t.get("bet_type") == "wide" and not t.get("is_upset_bet")]
        if wide_tickets:
            w_stake = 0
            w_ret = 0
            for t in wide_tickets:
                st = int(t.get("stake_yen") or 0)
                combo = _normalize_combo(str(t.get("combination") or ""))
                w_stake += st
                pay100 = payout_map.get((rid, "wide", combo), 0)
                if pay100 > 0 and st > 0:
                    w_ret += int(pay100 * (st // 100))
            if w_stake > 0:
                _add(r_date, "quant_wide", w_stake, w_ret)

        form_tickets = [t for t in opt_bets if t.get("bet_type") == "sanrenpuku" and not t.get("is_upset_bet")]
        if form_tickets:
            f_stake = 0
            f_ret = 0
            for t in form_tickets:
                st = int(t.get("stake_yen") or 0)
                combo = _normalize_combo(str(t.get("combination") or ""))
                f_stake += st
                pay100 = payout_map.get((rid, "sanrenpuku", combo), 0)
                if pay100 > 0 and st > 0:
                    f_ret += int(pay100 * (st // 100))
            if f_stake > 0:
                _add(r_date, "quant_formation", f_stake, f_ret)

        # 4. 展開逆転穴（ヒモ3連複・抑えワイド）
        upset_bets = r.get("upset_bets") or []
        if upset_bets:
            u_stake = 0
            u_ret = 0
            for ub in upset_bets:
                bt = str(ub.get("bet_type") or "")
                combo = _normalize_combo(str(ub.get("combination") or ""))
                st = int(ub.get("stake_yen") or 0)
                u_stake += st
                pay100 = payout_map.get((rid, bt, combo), 0)
                if pay100 > 0 and st > 0:
                    u_ret += int(pay100 * (st // 100))
            if u_stake > 0:
                _add(r_date, "upset_overlay", u_stake, u_ret)

    # 確定済みレースがあるにもかかわらず全区分で BUY=0（戦略的見送り / 発走後ロック等）の開催日は、
    # 「未確定」ではなく「投資0円・見送り精算済」としてメイン2区分へ記録し date_range 漏れを防ぐ
    dates_with_buys = {d for d, _cat in daily.keys()}
    for d_str in sorted(finished_dates - dates_with_buys):
        for cat_key in ("wide_nagashi3", "sanrenpuku_box5"):
            daily[(d_str, cat_key)] = {
                "buy_races": 0,
                "hit_races": 0,
                "stake_yen": 0,
                "return_yen": 0,
            }

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for (d_str, cat_key), vals in daily.items():
        out[(d_str, cat_key)] = {
            "date": d_str,
            "category": cat_key,
            **vals,
            "source": "settled_live_prediction",
        }
    return out


def _load_merged_prediction_races(docs_dir: Path) -> list[dict[str, Any]]:
    """docs/history/predictions_*.json と docs/predictions.json の全本番予想レースを race_id 単位で統合する。

    同一 race_id が複数ファイルにある場合、発走前の有効予想（odds_status != 'LOCKED_POST_RACE'）を
    常に優先して採用する。
    """
    by_rid: dict[str, dict[str, Any]] = {}
    candidates: list[Path] = []
    history_dir = docs_dir / "history"
    if history_dir.exists():
        candidates.extend(sorted(history_dir.glob("predictions_*.json")))
    pred_path = docs_dir / "predictions.json"
    if pred_path.exists():
        candidates.append(pred_path)

    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if doc.get("is_production_prediction", True) is False:
            continue
        for r in doc.get("races", []):
            rid = str(r.get("race_id") or "")
            if not rid:
                continue
            prev = by_rid.get(rid)
            prev_ok = prev is not None and str(prev.get("odds_status") or "") != "LOCKED_POST_RACE"
            new_ok = str(r.get("odds_status") or "") != "LOCKED_POST_RACE"
            if prev_ok and not new_ok:
                continue
            by_rid[rid] = r
    return list(by_rid.values())


def _load_merged_win5_docs(docs_dir: Path) -> list[dict[str, Any]]:
    """docs/history/win5_*.json と docs/win5.json を target_date 単位で統合して返す。"""
    by_date: dict[str, dict[str, Any]] = {}
    candidates: list[Path] = []
    history_dir = docs_dir / "history"
    if history_dir.exists():
        candidates.extend(sorted(history_dir.glob("win5_*.json")))
    w5_path = docs_dir / "win5.json"
    if w5_path.exists():
        candidates.append(w5_path)

    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if doc.get("is_production_prediction", True) is False:
            continue
        t_date = str(doc.get("target_date") or doc.get("race_date") or "").strip()
        if t_date and len(doc.get("legs") or []) == 5:
            by_date[t_date] = doc
    return [by_date[d] for d in sorted(by_date.keys())]


def find_unsettled_prediction_dates(
    docs_dir: Path,
    repo: DatabaseRepository,
    today_jst: Optional[str] = None,
) -> list[str]:
    """予想アーカイブ（docs/predictions.json + docs/history/）にあり開催終了済みなのに
    SQLite で未確定（is_finished=0 または未保存）の開催日一覧を昇順で返す。
    """
    from datetime import timedelta

    jst_now = datetime.now(timezone(timedelta(hours=9)))
    cutoff_date = today_jst or jst_now.date().isoformat()
    races = _load_merged_prediction_races(docs_dir)
    if not races:
        return []

    rids_by_date: dict[str, list[str]] = {}
    for r in races:
        rd = str(r.get("race_date") or "").strip()
        rid = str(r.get("race_id") or "").strip()
        if rd and rid and rd < cutoff_date:
            rids_by_date.setdefault(rd, []).append(rid)

    unsettled: list[str] = []
    with repo.connect() as conn:
        for rd, rids in sorted(rids_by_date.items()):
            ph = ",".join("?" for _ in rids)
            fin_cnt = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM races WHERE race_id IN ({ph}) AND is_finished = 1;",
                    rids,
                ).fetchone()[0]
            )
            if fin_cnt < len(rids):
                unsettled.append(rd)
    return unsettled


def _settle_win5_from_db(
    repo: DatabaseRepository,
    win5_data: dict[str, Any],
    preset_key: str = "middle",
) -> dict[tuple[str, str], dict[str, Any]]:
    """win5.json の確定済み対象日について指定プリセット（デフォルト middle）の的中・投資額を厳密照合する。"""
    legs = win5_data.get("legs") or []
    presets = win5_data.get("presets") or {}
    if len(legs) != 5:
        return {}
    preset = presets.get(preset_key) or presets.get("standard")
    if not preset:
        return {}

    target_date = str(win5_data.get("target_date") or win5_data.get("race_date") or "")
    if not target_date:
        return {}

    leg_ids = [str(leg["race_id"]) for leg in legs]
    placeholders = ",".join("?" for _ in leg_ids)

    winners_by_race: dict[str, set[int]] = {}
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

        # 将来 payouts に bet_type='win5' が格納された場合は払戻金も自動取得
        w5_pay_row = conn.execute(
            f"SELECT MAX(payout_yen) FROM payouts WHERE race_id IN ({placeholders}) AND bet_type = 'win5';",
            leg_ids,
        ).fetchone()
        win5_payout = int(w5_pay_row[0]) if (w5_pay_row and w5_pay_row[0] is not None) else 0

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
    return {
        (target_date, "win5_middle"): {
            "date": target_date,
            "category": "win5_middle",
            "buy_races": 1,
            "hit_races": 1 if all_hit else 0,
            "stake_yen": stake,
            "return_yen": win5_payout if all_hit else 0,
            "source": "settled_live_prediction",
        }
    }


def export_performance_history(
    docs_dir: Path,
    repo: Optional[DatabaseRepository] = None,
) -> dict[str, Any]:
    """全区分の日別実績を非破壊マージして `docs/performance_history.json` へ保存し、サマリーを返す。"""
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "performance_history.json"

    # 1. 既存の蓄積実績を読み込み（過去開催日を永続保持）
    merged_records: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for rec in prev.get("daily_records", []):
                key = (str(rec["date"]), str(rec["category"]))
                merged_records[key] = dict(rec)
        except Exception:
            pass

    # 2. backtest_report.json のウォークフォワード検証実績を補完
    #    ※ 既に本番確定精算済み（settled_live_prediction）の同日・同区分は上書きしない
    bt_path = docs_dir / "backtest_report.json"
    if bt_path.exists():
        try:
            bt_data = json.loads(bt_path.read_text(encoding="utf-8"))
            curve_mapping = (
                ("wide_nagashi3", "wide_nagashi3_ev", 1.20),
                ("sanrenpuku_box5", "sanrenpuku_box5_ev_l3_place", 1.80),
                ("quant_wide", "wide_ev", 1.25),
                ("quant_formation", "sanrenpuku_formation_ev", 1.60),
            )
            for cat_key, strat_name, ev_thr in curve_mapping:
                for pt in _find_strategy_curve(bt_data, strat_name, ev_thr):
                    d_str = str(pt["date"])
                    key = (d_str, cat_key)
                    existing = merged_records.get(key)
                    if existing and existing.get("source") == "settled_live_prediction":
                        continue
                    merged_records[key] = {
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

    # 3. docs/history/ アーカイブ＋現行 predictions.json / win5.json の確定済み全区分を SQLite 実払戻金と厳密照合
    settled_live_keys: list[tuple[str, str]] = []
    if repo is not None:
        all_races = _load_merged_prediction_races(docs_dir)
        if all_races:
            try:
                live_recs = _settle_predictions_all_categories(
                    repo,
                    {"is_production_prediction": True, "races": all_races},
                )
                for key, rec in live_recs.items():
                    existing = merged_records.get(key)
                    # 既に同日・同区分に本番購入(buy_races > 0)の確定記録がある場合、0件見送りでは絶対に上書きしない
                    if (
                        existing
                        and existing.get("source") == "settled_live_prediction"
                        and int(existing.get("buy_races", 0)) > 0
                        and int(rec.get("buy_races", 0)) == 0
                    ):
                        continue
                    merged_records[key] = rec
                    settled_live_keys.append(key)
            except Exception:
                pass

        for w5_data in _load_merged_win5_docs(docs_dir):
            try:
                w5_recs = _settle_win5_from_db(repo, w5_data, preset_key="middle")
                for key, rec in w5_recs.items():
                    merged_records[key] = rec
                    settled_live_keys.append(key)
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

    # 区分別累計サマリーを計算して呼び出し元（CLI表示等）へ返却
    cat_summary: dict[str, dict[str, int]] = {}
    for rec in ordered_records:
        c = cat_summary.setdefault(
            str(rec["category"]),
            {"buy_races": 0, "hit_races": 0, "stake_yen": 0, "return_yen": 0},
        )
        c["buy_races"] += int(rec["buy_races"])
        c["hit_races"] += int(rec["hit_races"])
        c["stake_yen"] += int(rec["stake_yen"])
        c["return_yen"] += int(rec["return_yen"])

    return {
        "output_path": str(out_path),
        "date_range": payload["date_range"],
        "total_records": len(ordered_records),
        "settled_live_count": len(settled_live_keys),
        "settled_live_dates": sorted({d for d, _ in settled_live_keys}),
        "category_summary": cat_summary,
    }
