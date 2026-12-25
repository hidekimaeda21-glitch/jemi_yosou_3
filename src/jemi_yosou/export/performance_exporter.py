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
import logging
import math
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

from jemi_yosou.db.repository import DatabaseRepository, normalize_combination_str

logger = logging.getLogger(__name__)
# JRA規則上の返還対象（出走取消・競走除外）。「中止（競走中止）」は返還対象外のため含めない。
_REFUND_STATUSES: frozenset[str] = frozenset({"取消", "除外", "出走取消", "競走除外"})

CATEGORY_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "wide_nagashi3",
        "label": "【メイン①】ワイド ◎軸流し3点（900円・EV≧1.20）",
        "group": "メイン2本立て",
        "description": (
            "安定収益の柱：L3基礎複勝上位4頭（◎→○▲△）× L4 MC（5,000回）"
            "同時EV≧1.20・トリガミ回避配分対応（計900円）"
        ),
    },
    {
        "key": "sanrenpuku_box5",
        "label": "【メイン②】3連複5頭BOX（1,000円・EV≧1.10）",
        "group": "メイン2本立て",
        "description": "高配当狙いの柱：L3基礎複勝上位5頭 × L4 MC（5,000回）同時EV≧1.10（100円×10点＝1,000円固定）",
    },
    {
        "key": "quant_wide",
        "label": "通常定量EV厳選（ワイド）",
        "group": "定量EV厳選",
        "description": "5,000回MC同時確率 × オッズ EV≧1.25 のワイド厳選",
    },
    {
        "key": "quant_formation",
        "label": "通常定量EV厳選（3連複F）",
        "group": "定量EV厳選",
        "description": "5,000回MC同時確率 × オッズ EV≧1.60 の3連複フォーメーション",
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
    return normalize_combination_str(combo)


def _combo_horse_nums(combo: str) -> set[int]:
    """組番文字列から含まれる馬番の整数集合を抽出する。"""
    return {int(p.strip()) for p in combo.replace("=", "-").split("-") if p.strip().isdigit()}


def _is_quant_ticket(ticket: dict[str, Any], expected_strategy: str) -> bool:
    """optimal_bets のチケットが指定定量EV戦略に属するか判定する（H-4重複保護＋旧JSON互換）。"""
    srcs = ticket.get("source_strategies")
    if isinstance(srcs, list):
        return expected_strategy in srcs
    if "is_quant_bet" in ticket:
        return bool(ticket["is_quant_bet"])
    return not ticket.get("is_upset_bet")


def _settle_ticket_list(
    race_id: str,
    tickets: list[tuple[str, str, int]],
    payout_map: dict[tuple[str, str, str], int],
    scratched_nums: set[int],
    is_race_canceled: bool,
) -> tuple[int, int, int]:
    """チケット群 [(bet_type, combo, stake_yen), ...] を精算し (有効投資額, 払戻額, 返還額) を返す。"""
    effective_stake = 0
    payout_return = 0
    refund_yen = 0
    for bet_type, raw_combo, st in tickets:
        if st <= 0:
            continue
        combo = _normalize_combo(raw_combo)
        hnums = _combo_horse_nums(combo)
        if is_race_canceled or (scratched_nums and (hnums & scratched_nums)):
            refund_yen += st
            continue
        effective_stake += st
        pay100 = payout_map.get((race_id, bet_type, combo), 0)
        if pay100 > 0:
            payout_return += int(pay100 * (st // 100))
    return effective_stake, payout_return, refund_yen


def _settle_predictions_all_categories(
    repo: DatabaseRepository,
    predictions_data: dict[str, Any],
    archive_by_date: Optional[dict[str, str]] = None,
    model_version_by_date: Optional[dict[str, str]] = None,
    default_model_version: str = "3.2.0",
) -> dict[tuple[str, str], dict[str, Any]]:
    """predictions.json 内の確定済み・中止レースを SQLite 実払戻金および取消返還と厳密照合して日別集計する。"""
    races = predictions_data.get("races", [])
    if not races:
        return {}

    race_ids = [str(r["race_id"]) for r in races if r.get("race_id")]
    if not race_ids:
        return {}

    placeholders = ",".join("?" for _ in race_ids)
    finished_ids: set[str] = set()
    canceled_ids: set[str] = set()
    scratched_by_race: dict[str, set[int]] = {}

    with repo.connect() as conn:
        for row in conn.execute(
            f"SELECT race_id, is_finished, race_status FROM races WHERE race_id IN ({placeholders});",
            race_ids,
        ).fetchall():
            rid_str = str(row["race_id"])
            if int(row["is_finished"] or 0) == 1:
                finished_ids.add(rid_str)
            elif str(row["race_status"] or "") == "CANCELED":
                canceled_ids.add(rid_str)

        settled_ids = finished_ids | canceled_ids
        if settled_ids:
            set_list = sorted(settled_ids)
            ph_s = ",".join("?" for _ in set_list)
            for row in conn.execute(
                f"SELECT race_id, horse_num, finish_status FROM race_entries WHERE race_id IN ({ph_s});",
                set_list,
            ).fetchall():
                if str(row["finish_status"] or "").strip() in _REFUND_STATUSES:
                    scratched_by_race.setdefault(str(row["race_id"]), set()).add(int(row["horse_num"]))

    # 共通払戻ローダーで同着合算・正規化済みの確定払戻金を取得
    payout_map: dict[tuple[str, str, str], int] = {}
    if finished_ids:
        payouts_by_race = repo.load_payouts_for_races(sorted(finished_ids))
        for rid_s, by_bt in payouts_by_race.items():
            for bt_s, by_combo in by_bt.items():
                for combo_s, pay_y in by_combo.items():
                    payout_map[(rid_s, bt_s, combo_s)] = int(pay_y)

    settled_ids = finished_ids | canceled_ids
    if not settled_ids:
        return {}

    daily: dict[tuple[str, str], dict[str, int]] = {}
    settled_rids_by_key: dict[tuple[str, str], set[str]] = {}
    settled_rids_by_date: dict[str, set[str]] = {}

    def _add(date_str: str, cat_key: str, race_id: str, effective_stake: int, ret: int, refund_yen: int = 0) -> None:
        if effective_stake <= 0 and refund_yen <= 0:
            return
        k = (date_str, cat_key)
        rec = daily.setdefault(
            k,
            {"buy_races": 0, "hit_races": 0, "stake_yen": 0, "return_yen": 0, "refund_yen": 0},
        )
        settled_rids_by_key.setdefault(k, set()).add(race_id)
        rec["refund_yen"] += refund_yen
        if effective_stake > 0:
            rec["buy_races"] += 1
            rec["stake_yen"] += effective_stake
            rec["return_yen"] += ret
            if ret > 0:
                rec["hit_races"] += 1

    settled_dates: set[str] = set()
    for r in races:
        rid = str(r.get("race_id") or "")
        if rid not in settled_ids:
            continue
        r_date = str(r["race_date"])
        settled_dates.add(r_date)
        settled_rids_by_date.setdefault(r_date, set()).add(rid)
        is_race_canceled = rid in canceled_ids
        scratched_nums = scratched_by_race.get(rid, set())

        # 0. 【メイン①】ワイド ◎軸流し3点（計900円・wide_nagashi3_bet.action == "BUY"）
        wn3 = r.get("wide_nagashi3_bet") or {}
        if wn3.get("type") == "wide_nagashi_3" and wn3.get("action") == "BUY":
            wn3_items = [
                ("wide", str(t.get("combination") or ""), int(t.get("stake_yen") or wn3.get("unit_yen") or 300))
                for t in (wn3.get("tickets") or [])
            ]
            eff, ret, ref = _settle_ticket_list(rid, wn3_items, payout_map, scratched_nums, is_race_canceled)
            _add(r_date, "wide_nagashi3", rid, eff, ret, ref)

        # 1. 【メイン②】3連複5頭BOX（action == "BUY" のみ 1,000円固定・10通り精算）
        box_nums = [int(x) for x in (r.get("box_numbers") or [])]
        if r.get("action") == "BUY" and len(box_nums) == 5:
            sorted_box = sorted(box_nums)
            box_items = [("sanrenpuku", f"{a}-{b}-{c}", 100) for a, b, c in combinations(sorted_box, 3)]
            eff, ret, ref = _settle_ticket_list(rid, box_items, payout_map, scratched_nums, is_race_canceled)
            _add(r_date, "sanrenpuku_box5", rid, eff, ret, ref)

        # 2. 通常定量EV厳選（ワイド）＆ 3. 通常定量EV厳選（3連複F）
        opt_bets = r.get("optimal_bets") or []
        wide_items = [
            ("wide", str(t.get("combination") or ""), int(t.get("stake_yen") or 0))
            for t in opt_bets
            if t.get("bet_type") == "wide" and _is_quant_ticket(t, "quant_wide")
        ]
        if wide_items:
            eff, ret, ref = _settle_ticket_list(rid, wide_items, payout_map, scratched_nums, is_race_canceled)
            _add(r_date, "quant_wide", rid, eff, ret, ref)

        form_items = [
            ("sanrenpuku", str(t.get("combination") or ""), int(t.get("stake_yen") or 0))
            for t in opt_bets
            if t.get("bet_type") == "sanrenpuku" and _is_quant_ticket(t, "quant_formation")
        ]
        if form_items:
            eff, ret, ref = _settle_ticket_list(rid, form_items, payout_map, scratched_nums, is_race_canceled)
            _add(r_date, "quant_formation", rid, eff, ret, ref)

        # 4. 展開逆転穴（ヒモ3連複・抑えワイド）
        upset_bets = r.get("upset_bets") or []
        if upset_bets:
            upset_items = [
                (str(ub.get("bet_type") or ""), str(ub.get("combination") or ""), int(ub.get("stake_yen") or 0))
                for ub in upset_bets
            ]
            eff, ret, ref = _settle_ticket_list(rid, upset_items, payout_map, scratched_nums, is_race_canceled)
            _add(r_date, "upset_overlay", rid, eff, ret, ref)

    # 確定済み・中止レースがあるにもかかわらず全区分で記録0件の開催日は、
    # 「未確定」ではなく「投資0円・見送り精算済」としてメイン2区分へ記録し date_range 漏れを防ぐ
    dates_with_records = {d for d, _cat in daily.keys()}
    for d_str in sorted(settled_dates - dates_with_records):
        for cat_key in ("wide_nagashi3", "sanrenpuku_box5"):
            k = (d_str, cat_key)
            daily[k] = {
                "buy_races": 0,
                "hit_races": 0,
                "stake_yen": 0,
                "return_yen": 0,
                "refund_yen": 0,
            }
            settled_rids_by_key[k] = set(settled_rids_by_date.get(d_str, set()))

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for (d_str, cat_key), vals in daily.items():
        arch_f = (archive_by_date or {}).get(d_str) or f"history/predictions_{d_str}.json"
        m_ver = (model_version_by_date or {}).get(d_str) or str(
            predictions_data.get("model_version") or default_model_version
        )
        out[(d_str, cat_key)] = {
            "date": d_str,
            "category": cat_key,
            **vals,
            "source": "settled_live_prediction",
            "archive_file": arch_f,
            "settled_race_ids": sorted(settled_rids_by_key.get((d_str, cat_key), set())),
            "model_version": m_ver,
        }
    return out


def _resolve_doc_model_version(doc: dict[str, Any], default_version: str = "3.2.0") -> str:
    mv = doc.get("model_version")
    if mv:
        return str(mv)
    sv = doc.get("schema_version")
    if sv:
        return str(sv)
    return default_version


def _load_merged_prediction_races_with_meta(
    docs_dir: Path,
    default_model_version: str = "3.2.0",
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """docs/history/predictions_*.json と docs/predictions.json の本番レース＋日別来歴メタデータを統合する。"""
    by_rid: dict[str, dict[str, Any]] = {}
    archive_by_date: dict[str, str] = {}
    version_by_date: dict[str, str] = {}
    candidates: list[tuple[Path, str]] = []
    history_dir = docs_dir / "history"
    if history_dir.exists():
        for p in sorted(history_dir.glob("predictions_*.json")):
            candidates.append((p, f"history/{p.name}"))
    pred_path = docs_dir / "predictions.json"
    if pred_path.exists():
        candidates.append((pred_path, "predictions.json"))

    for path, rel_label in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if doc.get("is_production_prediction", True) is False:
            continue
        doc_ver = _resolve_doc_model_version(doc, default_model_version)
        for r in doc.get("races", []):
            rid = str(r.get("race_id") or "")
            if not rid:
                continue
            r_date = str(r.get("race_date") or "").strip()
            if r_date:
                # history/predictions_*.json が存在すればそちらを優先して来歴に記録する
                if r_date not in archive_by_date or rel_label.startswith("history/"):
                    archive_by_date[r_date] = rel_label
                if r_date not in version_by_date or rel_label.startswith("history/"):
                    version_by_date[r_date] = doc_ver
            prev = by_rid.get(rid)
            prev_ok = prev is not None and str(prev.get("odds_status") or "") != "LOCKED_POST_RACE"
            new_ok = str(r.get("odds_status") or "") != "LOCKED_POST_RACE"
            if prev_ok and not new_ok:
                continue
            by_rid[rid] = r
    return list(by_rid.values()), archive_by_date, version_by_date


def _load_merged_prediction_races(docs_dir: Path) -> list[dict[str, Any]]:
    """docs/history/predictions_*.json と docs/predictions.json の全本番予想レースを race_id 単位で統合する。"""
    races, _, _ = _load_merged_prediction_races_with_meta(docs_dir)
    return races


def _load_merged_win5_docs_with_meta(
    docs_dir: Path,
    default_model_version: str = "3.2.0",
) -> list[tuple[dict[str, Any], str, str]]:
    """docs/history/win5_*.json と docs/win5.json を (doc, archive_file, model_version) 形式で統合して返す。"""
    by_date: dict[str, tuple[dict[str, Any], str, str]] = {}
    candidates: list[tuple[Path, str]] = []
    history_dir = docs_dir / "history"
    if history_dir.exists():
        for p in sorted(history_dir.glob("win5_*.json")):
            candidates.append((p, f"history/{p.name}"))
    w5_path = docs_dir / "win5.json"
    if w5_path.exists():
        candidates.append((w5_path, "win5.json"))

    for path, rel_label in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if doc.get("is_production_prediction", True) is False:
            continue
        t_date = str(doc.get("target_date") or doc.get("race_date") or "").strip()
        if t_date and len(doc.get("legs") or []) == 5:
            doc_ver = _resolve_doc_model_version(doc, default_model_version)
            # archive ファイルが既にある場合は archive_file 名を保持
            prev_entry = by_date.get(t_date)
            keep_label = (
                prev_entry[1] if (prev_entry and prev_entry[1].startswith("history/")) else rel_label
            )
            by_date[t_date] = (doc, keep_label, doc_ver)
    return [by_date[d] for d in sorted(by_date.keys())]


def _load_merged_win5_docs(docs_dir: Path) -> list[dict[str, Any]]:
    """docs/history/win5_*.json と docs/win5.json を target_date 単位で統合して返す。"""
    return [doc for doc, _, _ in _load_merged_win5_docs_with_meta(docs_dir)]


def find_unsettled_prediction_dates(
    docs_dir: Path,
    repo: DatabaseRepository,
    today_jst: Optional[str] = None,
    max_lookback_days: int = 14,
) -> list[str]:
    """予想アーカイブ（docs/predictions.json + docs/history/）にあり開催終了済みなのに
    SQLite で未確定（is_finished=0 かつ race_status!='CANCELED' または未保存）の開催日一覧を昇順で返す。

    開催中止や欠損レースによる無限再スクレイピングを防止するため、直近 max_lookback_days 日以内のみを対象とする。
    """
    jst_now = datetime.now(timezone(timedelta(hours=9)))
    cutoff_date = today_jst or jst_now.date().isoformat()
    min_date = (date.fromisoformat(cutoff_date) - timedelta(days=max(1, int(max_lookback_days)))).isoformat()
    races = _load_merged_prediction_races(docs_dir)
    if not races:
        return []

    rids_by_date: dict[str, list[str]] = {}
    for r in races:
        rd = str(r.get("race_date") or "").strip()
        rid = str(r.get("race_id") or "").strip()
        if rd and rid and min_date <= rd < cutoff_date:
            rids_by_date.setdefault(rd, []).append(rid)

    unsettled: list[str] = []
    with repo.connect() as conn:
        for rd, rids in sorted(rids_by_date.items()):
            ph = ",".join("?" for _ in rids)
            done_cnt = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*) FROM races
                    WHERE race_id IN ({ph}) AND (is_finished = 1 OR race_status = 'CANCELED');
                    """,
                    rids,
                ).fetchone()[0]
            )
            if done_cnt < len(rids):
                unsettled.append(rd)
    return unsettled


def _settle_win5_from_db(
    repo: DatabaseRepository,
    win5_data: dict[str, Any],
    preset_key: str = "middle",
    archive_file: Optional[str] = None,
    model_version: Optional[str] = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """win5.json の確定済み・中止対象日について指定プリセット（デフォルト middle）を厳密照合する。

    - H-2：取消・除外馬を含む組点数分をJRA規則通りに返還、1レースでも開催中止なら全額返還。
    - H-3：的中（all_hit=True）なのに払戻金がDB未取得の場合は 0円確定せず HIT_PAYOUT_PENDING とし警告ログを出す。
    """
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

    selections = preset.get("selections") or []
    if len(selections) != 5:
        return {}

    orig_sels = [[int(n) for n in sel] for sel in selections]
    orig_points = math.prod(len(s) for s in orig_sels)
    orig_stake = int(preset.get("budget_yen") or (orig_points * 100))
    unit_yen = int(round(orig_stake / orig_points)) if (orig_points > 0 and orig_stake > 0) else 100
    if unit_yen <= 0:
        unit_yen = 100

    leg_ids = [str(leg["race_id"]) for leg in legs]
    placeholders = ",".join("?" for _ in leg_ids)
    arch_label = archive_file or f"history/win5_{target_date}.json"
    ver_label = model_version or _resolve_doc_model_version(win5_data)
    meta_extra = {
        "archive_file": arch_label,
        "settled_race_ids": list(leg_ids),
        "model_version": ver_label,
    }

    winners_by_race: dict[str, set[int]] = {}
    scratched_by_race: dict[str, set[int]] = {}
    win5_payout_rows: list[tuple[str, int]] = []
    with repo.connect() as conn:
        status_rows = conn.execute(
            f"SELECT race_id, is_finished, race_status FROM races WHERE race_id IN ({placeholders});",
            leg_ids,
        ).fetchall()
        has_canceled = any(str(r["race_status"] or "") == "CANCELED" for r in status_rows)
        if has_canceled:
            return {
                (target_date, "win5_middle"): {
                    "date": target_date,
                    "category": "win5_middle",
                    "buy_races": 0,
                    "hit_races": 0,
                    "stake_yen": 0,
                    "return_yen": 0,
                    "refund_yen": orig_stake,
                    "status": "CANCELED_REFUND",
                    "source": "settled_live_prediction",
                    **meta_extra,
                }
            }
        finished_count = sum(1 for r in status_rows if int(r["is_finished"] or 0) == 1)
        if finished_count < 5:
            return {}

        for row in conn.execute(
            f"""
            SELECT race_id, horse_num, finish_pos, finish_status
            FROM race_entries
            WHERE race_id IN ({placeholders});
            """,
            leg_ids,
        ).fetchall():
            rid_str = str(row["race_id"])
            hnum = int(row["horse_num"])
            if row["finish_pos"] is not None and int(row["finish_pos"]) == 1:
                winners_by_race.setdefault(rid_str, set()).add(hnum)
            if str(row["finish_status"] or "").strip() in _REFUND_STATUSES:
                scratched_by_race.setdefault(rid_str, set()).add(hnum)

        for row in conn.execute(
            f"""
            SELECT combination, payout_yen FROM payouts
            WHERE race_id IN ({placeholders}) AND bet_type = 'win5';
            """,
            leg_ids,
        ).fetchall():
            win5_payout_rows.append((str(row["combination"] or "").strip(), int(row["payout_yen"] or 0)))

    # 取消・除外馬を除外した有効フォーメーションと返還額を算出
    valid_sels = [
        [n for n in sel if n not in scratched_by_race.get(leg_id, set())]
        for leg_id, sel in zip(leg_ids, orig_sels)
    ]
    valid_points = math.prod(len(s) for s in valid_sels)
    effective_stake = valid_points * unit_yen
    refund_yen = max(orig_stake - effective_stake, 0)

    if valid_points == 0:
        return {
            (target_date, "win5_middle"): {
                "date": target_date,
                "category": "win5_middle",
                "buy_races": 0,
                "hit_races": 0,
                "stake_yen": 0,
                "return_yen": 0,
                "refund_yen": orig_stake,
                "status": "REFUNDED",
                "source": "settled_live_prediction",
                **meta_extra,
            }
        }

    all_hit = True
    for leg_id, sel in zip(leg_ids, valid_sels):
        win_nums = winners_by_race.get(leg_id, set())
        if not win_nums or not any(n in win_nums for n in sel):
            all_hit = False
            break

    if not all_hit:
        return {
            (target_date, "win5_middle"): {
                "date": target_date,
                "category": "win5_middle",
                "buy_races": 1,
                "hit_races": 0,
                "stake_yen": effective_stake,
                "return_yen": 0,
                "refund_yen": refund_yen,
                "status": "SETTLED",
                "source": "settled_live_prediction",
                **meta_extra,
            }
        }

    # 的中時：5トークン組番（レース順）を照合して複数同着も合算、無ければ汎用WIN5行を参照
    multiplier = max(1, unit_yen // 100)
    five_token_rows: list[tuple[list[int], int]] = []
    generic_payouts: list[int] = []
    for combo_raw, pay_yen in win5_payout_rows:
        if pay_yen <= 0:
            continue
        parts = [p.strip() for p in combo_raw.replace("=", "-").split("-") if p.strip().isdigit()]
        if len(parts) == 5:
            five_token_rows.append(([int(p) for p in parts], pay_yen))
        else:
            generic_payouts.append(pay_yen)

    matched_payout = 0
    if five_token_rows:
        valid_sets = [set(s) for s in valid_sels]
        for combo_nums, pay_yen in five_token_rows:
            if all(w in vs for w, vs in zip(combo_nums, valid_sets)):
                matched_payout += pay_yen * multiplier
    elif generic_payouts:
        matched_payout = max(generic_payouts) * multiplier

    if matched_payout <= 0:
        logger.warning(
            "WIN5 (%s) は5レース完全的中しましたが払戻金がDBに未登録です。"
            "0円確定を禁止し HIT_PAYOUT_PENDING として保留します。",
            target_date,
        )
        return {
            (target_date, "win5_middle"): {
                "date": target_date,
                "category": "win5_middle",
                "buy_races": 1,
                "hit_races": 1,
                "stake_yen": effective_stake,
                "return_yen": None,
                "refund_yen": refund_yen,
                "status": "HIT_PAYOUT_PENDING",
                "source": "pending_win5_payout",
                **meta_extra,
            }
        }

    return {
        (target_date, "win5_middle"): {
            "date": target_date,
            "category": "win5_middle",
            "buy_races": 1,
            "hit_races": 1,
            "stake_yen": effective_stake,
            "return_yen": matched_payout,
            "refund_yen": refund_yen,
            "status": "SETTLED",
            "source": "settled_live_prediction",
            **meta_extra,
        }
    }


def _resolve_backtest_box5_threshold(bt_data: dict[str, Any]) -> float:
    """backtest_report.json の dual_main_strategies または strategy_matrix からメイン②採用閾値を動的取得する。"""
    dms = (bt_data.get("walk_forward_summary") or {}).get("dual_main_strategies")
    if isinstance(dms, list):
        for item in dms:
            if isinstance(item, dict) and item.get("strategy") == "sanrenpuku_box5_ev_l3_place":
                thr = item.get("ev_threshold")
                if thr is not None:
                    return float(thr)
    for cand in (1.10, 1.80):
        if _find_strategy_curve(bt_data, "sanrenpuku_box5_ev_l3_place", cand):
            return cand
    return 1.10


def export_performance_history(
    docs_dir: Path,
    repo: Optional[DatabaseRepository] = None,
    model_version: str = "3.2.0",
) -> dict[str, Any]:
    """全区分の日別実績を非破壊マージして `docs/performance_history.json` へ保存し、サマリーを返す。"""
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "performance_history.json"
    bt_path = docs_dir / "backtest_report.json"

    # 1. 既存の蓄積実績を読み込み（過去開催日を永続保持）
    #    ※ backtest_report.json から再構築できる場合は古い walk_forward_backtest 幽霊レコードを除外して更新する
    bt_data: Optional[dict[str, Any]] = None
    if bt_path.exists():
        try:
            bt_data = json.loads(bt_path.read_text(encoding="utf-8"))
        except Exception:
            bt_data = None

    merged_records: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for rec in prev.get("daily_records", []):
                if bt_data is not None and rec.get("source") == "walk_forward_backtest":
                    continue
                key = (str(rec["date"]), str(rec["category"]))
                merged_records[key] = dict(rec)
        except Exception:
            pass

    # 2. backtest_report.json のウォークフォワード検証実績を補完
    #    ※ 既に本番確定精算済み（settled_live_prediction）の同日・同区分は上書きしない
    if bt_data is not None:
        bt_ver = _resolve_doc_model_version(bt_data, model_version)
        box5_thr = _resolve_backtest_box5_threshold(bt_data)
        curve_mapping = (
            ("wide_nagashi3", "wide_nagashi3_ev", 1.20),
            ("sanrenpuku_box5", "sanrenpuku_box5_ev_l3_place", box5_thr),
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
                    "archive_file": "backtest_report.json",
                    "model_version": bt_ver,
                }

    # 3. docs/history/ アーカイブ＋現行 predictions.json / win5.json の確定済み全区分を SQLite 実払戻金と厳密照合
    settled_live_keys: list[tuple[str, str]] = []
    pending_payout_records: list[dict[str, Any]] = []
    if repo is not None:
        all_races, archive_by_date, version_by_date = _load_merged_prediction_races_with_meta(
            docs_dir,
            default_model_version=model_version,
        )
        if all_races:
            try:
                live_recs = _settle_predictions_all_categories(
                    repo,
                    {"is_production_prediction": True, "model_version": model_version, "races": all_races},
                    archive_by_date=archive_by_date,
                    model_version_by_date=version_by_date,
                    default_model_version=model_version,
                )
                for key, rec in live_recs.items():
                    existing = merged_records.get(key)
                    # 既に同日・同区分に本番購入(buy_races > 0)または返還記録がある場合、0件見送りでは上書きしない
                    if (
                        existing
                        and existing.get("source") == "settled_live_prediction"
                        and (int(existing.get("buy_races", 0)) > 0 or int(existing.get("refund_yen", 0)) > 0)
                        and int(rec.get("buy_races", 0)) == 0
                        and int(rec.get("refund_yen", 0)) == 0
                    ):
                        continue
                    merged_records[key] = rec
                    settled_live_keys.append(key)
            except Exception:
                pass

        for w5_data, w5_arch, w5_ver in _load_merged_win5_docs_with_meta(
            docs_dir,
            default_model_version=model_version,
        ):
            try:
                w5_recs = _settle_win5_from_db(
                    repo,
                    w5_data,
                    preset_key="middle",
                    archive_file=w5_arch,
                    model_version=w5_ver,
                )
                for key, rec in w5_recs.items():
                    if rec.get("status") == "HIT_PAYOUT_PENDING":
                        existing = merged_records.get(key)
                        # 既に確定済みの正常払戻がある場合は壊さない
                        if (
                            existing
                            and existing.get("status") == "SETTLED"
                            and int(existing.get("return_yen") or 0) > 0
                        ):
                            continue
                        pending_payout_records.append(rec)
                        continue
                    merged_records[key] = rec
                    settled_live_keys.append(key)
            except Exception:
                pass

    ordered_records = sorted(merged_records.values(), key=lambda x: (x["date"], x["category"]))
    dates = sorted({r["date"] for r in ordered_records})

    # CATEGORY_SPECS のメイン②表記を実バックテスト採用閾値と同期（存在する場合）
    categories_out = [dict(c) for c in CATEGORY_SPECS]
    if bt_data is not None:
        bt_box5_thr = _resolve_backtest_box5_threshold(bt_data)
        for c in categories_out:
            if c["key"] == "sanrenpuku_box5":
                c["label"] = f"【メイン②】3連複5頭BOX（1,000円・EV≧{bt_box5_thr:.2f}）"
                c["description"] = (
                    f"高配当狙いの柱：L3基礎複勝上位5頭 × L4 MC（5,000回）同時EV≧{bt_box5_thr:.2f}"
                    "（100円×10点＝1,000円固定）"
                )

    payload = {
        "schema_version": "3.2",
        "model_version": model_version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "date_range": [dates[0], dates[-1]] if dates else [],
        "categories": categories_out,
        "daily_records": ordered_records,
        "pending_payout_records": pending_payout_records,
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
        c["return_yen"] += int(rec.get("return_yen") or 0)

    return {
        "output_path": str(out_path),
        "date_range": payload["date_range"],
        "total_records": len(ordered_records),
        "settled_live_count": len(settled_live_keys),
        "settled_live_dates": sorted({d for d, _ in settled_live_keys}),
        "pending_payout_records": pending_payout_records,
        "category_summary": cat_summary,
    }
