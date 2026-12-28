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
        "key": "quant_wide",
        "label": "【主力①】★通常定量EV厳選（ワイド）",
        "group": "主力ポートフォリオ（実戦推奨）",
        "description": (
            "実戦主力①（--buy-mode primary / ev_only 対象）："
            "5,000回MC同時確率 × オッズ EV≧1.20 のワイド厳選"
        ),
    },
    {
        "key": "sanrenpuku_form12",
        "label": "【主力②】3連複7頭12点フォーメーション（1,200円・EV≧1.15）",
        "group": "主力ポートフォリオ（実戦推奨）",
        "description": "実戦主力②：1頭目1位 / 2頭目2〜4位 / 3頭目2〜7位（100円×12点＝1,200円・EV≧1.15）",
    },
    {
        "key": "wide_nagashi3",
        "label": "【補助①】ワイド ◎軸流し（死に票カット1〜3点・EV傾斜）",
        "group": "標準補助枠（死に票カット・L4 MC統一）",
        "description": (
            "個別票EV≧1.10のみ残し上限付きハーフ・ケリー傾斜配分"
            "（L3上位4頭 × L4 MC 同時EV≧1.20・トリガミ回避）"
        ),
    },
    {
        "key": "sanrenpuku_box5",
        "label": "【補助②】3連複5頭BOX（L4 MC選出・1,000円・EV≧1.10）",
        "group": "標準補助枠（死に票カット・L4 MC統一）",
        "description": "L4 MC最終複勝上位5頭 × L4 MC（5,000回）同時EV≧1.10（100円×10点＝1,000円固定）",
    },
    {
        "key": "win5_middle",
        "label": "WIN5（ミドル最大32点）",
        "group": "研究・参考枠（自動購入対象外）",
        "description": "Layer 4最終1着確率 大域最適化フォーメーション（参考・別枠購入）",
    },
    {
        "key": "quant_formation",
        "label": "研究参考：通常定量EV厳選（3連複F）",
        "group": "研究・参考枠（自動購入対象外）",
        "description": "低的中率・回収率低迷のため研究参考枠へ降格（EV≧1.60・自動購入対象外）",
    },
    {
        "key": "upset_overlay",
        "label": "研究参考：展開逆転穴（ヒモ・抑え）",
        "group": "研究・参考枠（自動購入対象外）",
        "description": "本番回収率0.0%のため研究参考枠へ降格（自動購入デフォルト除外）",
    },
)

MARK_SPECS: tuple[dict[str, str], ...] = (
    {"key": "honmei", "symbol": "◎", "label": "本命", "className": "mark-honmei"},
    {"key": "taikou", "symbol": "○", "label": "対抗", "className": "mark-taikou"},
    {"key": "tanana", "symbol": "▲", "label": "単穴", "className": "mark-tanana"},
    {"key": "renshita1", "symbol": "△1", "label": "連下1", "className": "mark-renshita"},
    {"key": "renshita2", "symbol": "△2", "label": "連下2", "className": "mark-renshita"},
    {"key": "ana", "symbol": "☆", "label": "展開逆転穴", "className": "mark-ana"},
)

_MARK_LABEL_MAP: dict[str, tuple[str, str]] = {
    spec["key"]: (spec["symbol"], spec["label"]) for spec in MARK_SPECS
}


def _extract_race_marks(race: dict[str, Any]) -> list[tuple[str, str, str, int]]:
    """web/src/utils/horseMarks.ts と完全一致するルールで予想印を抽出する。

    戻り値: [(mark_key, symbol, label, horse_num), ...]
    """
    horses = race.get("horses") or []
    horse_map: dict[int, dict[str, Any]] = {}
    for h in horses:
        if h.get("horse_num") is not None:
            horse_map[int(h["horse_num"])] = h

    def _rank_key(h: dict[str, Any]) -> tuple[float, float]:
        wp = float(h.get("l4_final_win_prob") or 0.0)
        pp = float(h.get("l4_final_place_prob") or 0.0)
        return (0.5 * wp + 0.5 * pp, wp)

    wn3 = race.get("wide_nagashi3_bet") or {}
    priority_nums: list[int] = []
    if wn3.get("axis_horse_num") is not None:
        priority_nums.append(int(wn3["axis_horse_num"]))
    for p in (wn3.get("partner_horse_nums") or []):
        ip = int(p)
        if ip not in priority_nums:
            priority_nums.append(ip)

    priority_horses = [horse_map[n] for n in priority_nums if n in horse_map]
    priority_set = {int(h["horse_num"]) for h in priority_horses}

    box_nums = [int(n) for n in (race.get("box_numbers") or [])]
    box_rest_horses = sorted(
        [horse_map[n] for n in box_nums if n not in priority_set and n in horse_map],
        key=_rank_key,
        reverse=True,
    )
    picked_set = {int(h["horse_num"]) for h in priority_horses + box_rest_horses}
    remaining_sorted = sorted(
        [h for h in horses if h.get("horse_num") is not None and int(h["horse_num"]) not in picked_set],
        key=_rank_key,
        reverse=True,
    )
    top5 = (priority_horses + box_rest_horses + remaining_sorted)[:5]

    out: list[tuple[str, str, str, int]] = []
    assigned: set[int] = set()
    for spec, h in zip(MARK_SPECS[:5], top5):
        hn = int(h["horse_num"])
        out.append((spec["key"], spec["symbol"], spec["label"], hn))
        assigned.add(hn)

    upset_nums: list[int] = []
    upset_cands = race.get("upset_candidates") or []
    if upset_cands:
        for u in upset_cands:
            if u.get("horse_num") is not None:
                upset_nums.append(int(u["horse_num"]))
    else:
        for h in horses:
            if h.get("upset_flag") and h.get("horse_num") is not None:
                upset_nums.append(int(h["horse_num"]))

    ana_spec = MARK_SPECS[5]
    for hn in upset_nums:
        if hn in assigned or hn not in horse_map:
            continue
        out.append((ana_spec["key"], ana_spec["symbol"], ana_spec["label"], hn))
        assigned.add(hn)

    return out


def _settle_mark_accuracy_from_predictions(
    repo: DatabaseRepository,
    predictions_data: dict[str, Any],
    archive_by_date: Optional[dict[str, str]] = None,
    model_version_by_date: Optional[dict[str, str]] = None,
    default_model_version: str = "3.2.0",
) -> dict[tuple[str, str], dict[str, Any]]:
    """確定済み本番予想レースについて、印別（◎・○・▲・△1・△2・☆）の勝率・複勝率・払戻を日別集計する。"""
    races = predictions_data.get("races", [])
    if not races:
        return {}

    race_ids = [str(r["race_id"]) for r in races if r.get("race_id")]
    if not race_ids:
        return {}

    placeholders = ",".join("?" for _ in race_ids)
    finished_ids: set[str] = set()
    entries_by_race: dict[str, dict[int, tuple[Optional[int], str]]] = {}
    with repo.connect() as conn:
        for row in conn.execute(
            f"SELECT race_id, is_finished FROM races WHERE race_id IN ({placeholders});",
            race_ids,
        ).fetchall():
            if int(row["is_finished"] or 0) == 1:
                finished_ids.add(str(row["race_id"]))

        if finished_ids:
            fin_list = sorted(finished_ids)
            ph_f = ",".join("?" for _ in fin_list)
            for row in conn.execute(
                f"""
                SELECT race_id, horse_num, finish_pos, finish_status
                FROM race_entries
                WHERE race_id IN ({ph_f});
                """,
                fin_list,
            ).fetchall():
                rid_s = str(row["race_id"])
                hn = int(row["horse_num"])
                fp = int(row["finish_pos"]) if row["finish_pos"] is not None else None
                fs = str(row["finish_status"] or "").strip()
                entries_by_race.setdefault(rid_s, {})[hn] = (fp, fs)

    if not finished_ids:
        return {}

    payouts_by_race = repo.load_payouts_for_races(sorted(finished_ids))
    daily: dict[tuple[str, str], dict[str, int]] = {}
    for r in races:
        rid = str(r.get("race_id") or "")
        if rid not in finished_ids:
            continue
        r_date = str(r.get("race_date") or "")
        if not r_date:
            continue
        entry_map = entries_by_race.get(rid, {})
        if not entry_map:
            continue
        n_starters = sum(1 for _fp, fs in entry_map.values() if fs not in _REFUND_STATUSES)
        place_cutoff = 2 if n_starters <= 7 else 3
        race_pay = payouts_by_race.get(rid, {})
        tansho_pay = race_pay.get("tansho", {})
        fukusho_pay = race_pay.get("fukusho", {})

        for mark_key, _sym, _lbl, hn in _extract_race_marks(r):
            if hn not in entry_map:
                continue
            fp, fs = entry_map[hn]
            if fs in _REFUND_STATUSES:
                continue
            is_win = 1 if (fp is not None and fp == 1) else 0
            is_place = 1 if (fp is not None and fp <= place_cutoff) else 0
            tp = int(tansho_pay.get(str(hn), 0))
            fp_yen = int(fukusho_pay.get(str(hn), 0))

            dk = (r_date, mark_key)
            rec = daily.setdefault(
                dk,
                {"races": 0, "win_hits": 0, "place_hits": 0, "tansho_return_yen": 0, "fukusho_return_yen": 0},
            )
            rec["races"] += 1
            rec["win_hits"] += is_win
            rec["place_hits"] += is_place
            rec["tansho_return_yen"] += tp
            rec["fukusho_return_yen"] += fp_yen

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for (d_str, mark_key), vals in daily.items():
        sym, lbl = _MARK_LABEL_MAP[mark_key]
        arch_f = (archive_by_date or {}).get(d_str) or f"history/predictions_{d_str}.json"
        m_ver = (model_version_by_date or {}).get(d_str) or default_model_version
        out[(d_str, mark_key)] = {
            "date": d_str,
            "mark": mark_key,
            "symbol": sym,
            "label": lbl,
            **vals,
            "source": "settled_live_prediction",
            "archive_file": arch_f,
            "model_version": m_ver,
        }
    return out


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


def _settle_ticket_list_detailed(
    race_id: str,
    tickets: list[tuple[str, str, int]],
    payout_map: dict[tuple[str, str, str], int],
    scratched_nums: set[int],
    is_race_canceled: bool,
) -> tuple[int, int, int, list[str]]:
    """チケット群を精算し (有効投資額, 払戻額, 返還額, 的中組番一覧) を返す。"""
    effective_stake = 0
    payout_return = 0
    refund_yen = 0
    hit_combos: list[str] = []
    seen_hits: set[str] = set()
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
            if combo not in seen_hits:
                seen_hits.add(combo)
                hit_combos.append(combo)
    return effective_stake, payout_return, refund_yen, hit_combos


def _settle_ticket_list(
    race_id: str,
    tickets: list[tuple[str, str, int]],
    payout_map: dict[tuple[str, str, str], int],
    scratched_nums: set[int],
    is_race_canceled: bool,
) -> tuple[int, int, int]:
    """チケット群 [(bet_type, combo, stake_yen), ...] を精算し (有効投資額, 払戻額, 返還額) を返す。"""
    effective_stake, payout_return, refund_yen, _ = _settle_ticket_list_detailed(
        race_id, tickets, payout_map, scratched_nums, is_race_canceled
    )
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

        # 1b. 【新方式】3連複7頭12点フォーメーション（sanrenpuku_form12_bet.action == "BUY"）
        f12 = r.get("sanrenpuku_form12_bet") or {}
        if f12.get("type") == "sanrenpuku_form_12" and f12.get("action") == "BUY":
            f12_tickets = f12.get("tickets") or []
            if f12_tickets:
                f12_items = [
                    (
                        "sanrenpuku",
                        str(t.get("combination") or ""),
                        int(t.get("stake_yen") or f12.get("unit_yen") or 100),
                    )
                    for t in f12_tickets
                ]
            else:
                c1 = [int(x) for x in (f12.get("col1") or [])]
                c2 = [int(x) for x in (f12.get("col2") or [])]
                c3 = [int(x) for x in (f12.get("col3") or [])]
                uniq_tris = {
                    tuple(sorted((a, b, c))) for a in c1 for b in c2 for c in c3 if len({a, b, c}) == 3
                }
                u_yen = int(f12.get("unit_yen") or 100)
                f12_items = [("sanrenpuku", f"{x}-{y}-{z}", u_yen) for x, y, z in sorted(uniq_tris)]
            if f12_items:
                eff, ret, ref = _settle_ticket_list(rid, f12_items, payout_map, scratched_nums, is_race_canceled)
                _add(r_date, "sanrenpuku_form12", rid, eff, ret, ref)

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
            if isinstance(item, dict) and item.get("strategy") in (
                "sanrenpuku_box5_ev",
                "sanrenpuku_box5_ev_l3_place",
            ):
                thr = item.get("ev_threshold")
                if thr is not None:
                    return float(thr)
    for strat_key in ("sanrenpuku_box5_ev", "sanrenpuku_box5_ev_l3_place"):
        for cand in (1.10, 1.80):
            if _find_strategy_curve(bt_data, strat_key, cand):
                return cand
    return 1.10


def _resolve_backtest_wide_ev_threshold(bt_data: dict[str, Any]) -> float:
    """backtest_report.json の primary_strategies または strategy_matrix から主力① wide_ev 閾値を動的取得する。"""
    ps = (bt_data.get("walk_forward_summary") or {}).get("primary_strategies")
    if isinstance(ps, list):
        for item in ps:
            if isinstance(item, dict) and item.get("strategy") == "wide_ev":
                thr = item.get("ev_threshold")
                if thr is not None:
                    return float(thr)
    for cand in (1.20, 1.25):
        if _find_strategy_curve(bt_data, "wide_ev", cand):
            return cand
    return 1.20


def _resolve_backtest_form12_threshold(bt_data: dict[str, Any]) -> float:
    """backtest_report.json の primary_strategies または strategy_matrix から主力② form12 閾値を動的取得する。"""
    ps = (bt_data.get("walk_forward_summary") or {}).get("primary_strategies")
    if isinstance(ps, list):
        for item in ps:
            if isinstance(item, dict) and item.get("strategy") in (
                "sanrenpuku_form12_ev_l3_place",
                "sanrenpuku_form12_ev",
            ):
                thr = item.get("ev_threshold")
                if thr is not None:
                    return float(thr)
    for strat_key in ("sanrenpuku_form12_ev_l3_place", "sanrenpuku_form12_ev"):
        for cand in (1.15, 1.10):
            if _find_strategy_curve(bt_data, strat_key, cand):
                return cand
    return _resolve_backtest_box5_threshold(bt_data)


def _empty_bet_settlement(action: str = "SKIP") -> dict[str, Any]:
    return {
        "status": "SKIP",
        "action": action,
        "stake_yen": 0,
        "return_yen": 0,
        "refund_yen": 0,
        "profit_yen": 0,
        "tickets_count": 0,
        "hit_combos": [],
    }


def _build_race_bet_settlement(
    race: dict[str, Any],
    race_id: str,
    payout_map: dict[tuple[str, str, str], int],
    scratched_nums: set[int],
    is_race_canceled: bool,
) -> dict[str, dict[str, Any]]:
    """1レース分の4区分買い目について、_settle_predictions_all_categories と同一基準で的中判定・収支を算出する。"""

    def _eval(is_buy: bool, items: list[tuple[str, str, int]]) -> dict[str, Any]:
        if not is_buy or not items:
            return _empty_bet_settlement("SKIP")
        eff, ret, ref, hit_combos = _settle_ticket_list_detailed(
            race_id, items, payout_map, scratched_nums, is_race_canceled
        )
        if eff == 0 and ref > 0:
            status = "REFUND"
        elif ret > 0:
            status = "HIT"
        else:
            status = "MISS"
        return {
            "status": status,
            "action": "BUY",
            "stake_yen": eff,
            "return_yen": ret,
            "refund_yen": ref,
            "profit_yen": ret - eff,
            "tickets_count": len(items),
            "hit_combos": hit_combos,
        }

    # 1. 【メイン①】ワイド ◎軸流し3点
    wn3 = race.get("wide_nagashi3_bet") or {}
    wn3_buy = wn3.get("type") == "wide_nagashi_3" and wn3.get("action") == "BUY"
    wn3_items = [
        ("wide", str(t.get("combination") or ""), int(t.get("stake_yen") or wn3.get("unit_yen") or 300))
        for t in (wn3.get("tickets") or [])
    ] if wn3_buy else []

    # 2. 【メイン②】3連複5頭BOX
    box_nums = [int(x) for x in (race.get("box_numbers") or [])]
    box_buy = race.get("action") == "BUY" and len(box_nums) == 5
    box_items = (
        [("sanrenpuku", f"{a}-{b}-{c}", 100) for a, b, c in combinations(sorted(box_nums), 3)]
        if box_buy
        else []
    )

    # 3. 【新方式】3連複7頭12点フォーメーション
    f12 = race.get("sanrenpuku_form12_bet") or {}
    f12_buy = f12.get("type") == "sanrenpuku_form_12" and f12.get("action") == "BUY"
    f12_items: list[tuple[str, str, int]] = []
    if f12_buy:
        f12_tickets = f12.get("tickets") or []
        if f12_tickets:
            f12_items = [
                (
                    "sanrenpuku",
                    str(t.get("combination") or ""),
                    int(t.get("stake_yen") or f12.get("unit_yen") or 100),
                )
                for t in f12_tickets
            ]
        else:
            c1 = [int(x) for x in (f12.get("col1") or [])]
            c2 = [int(x) for x in (f12.get("col2") or [])]
            c3 = [int(x) for x in (f12.get("col3") or [])]
            uniq_tris = {tuple(sorted((a, b, c))) for a in c1 for b in c2 for c in c3 if len({a, b, c}) == 3}
            u_yen = int(f12.get("unit_yen") or 100)
            f12_items = [("sanrenpuku", f"{x}-{y}-{z}", u_yen) for x, y, z in sorted(uniq_tris)]

    # 4. ★通常定量EV厳選（ワイド）
    opt_bets = race.get("optimal_bets") or []
    qw_items = [
        ("wide", str(t.get("combination") or ""), int(t.get("stake_yen") or 0))
        for t in opt_bets
        if t.get("bet_type") == "wide" and _is_quant_ticket(t, "quant_wide")
    ]
    qw_buy = bool(qw_items)

    return {
        "wide_nagashi3": _eval(wn3_buy, wn3_items),
        "sanrenpuku_box5": _eval(box_buy, box_items),
        "sanrenpuku_form12": _eval(f12_buy, f12_items),
        "quant_wide": _eval(qw_buy, qw_items),
    }


def export_race_results(
    docs_dir: Path,
    repo: DatabaseRepository,
    model_version: str = "3.2.0",
) -> dict[str, Any]:
    """確定済み・中止レースの結果・公式払戻金・買い目別的中判定を `docs/race_results.json` へ分離出力する。

    ※ 発走済み予想ファイル（docs/predictions.json / docs/history/predictions_*.json）は読み取り専用とし、
       一切書き換えない。既存の docs/race_results.json に含まれる過去分は非破壊で保持する。
    """
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "race_results.json"

    merged_results: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("results"), dict):
                for rid_k, entry in prev["results"].items():
                    if isinstance(entry, dict):
                        merged_results[str(rid_k)] = dict(entry)
        except Exception:
            pass

    all_races, _arch_by_date, _ver_by_date = _load_merged_prediction_races_with_meta(
        docs_dir,
        default_model_version=model_version,
    )
    race_by_id = {str(r["race_id"]): r for r in all_races if r.get("race_id")}

    if race_by_id:
        race_ids = sorted(race_by_id.keys())
        placeholders = ",".join("?" for _ in race_ids)
        race_rows_by_id: dict[str, dict[str, Any]] = {}
        finished_ids: set[str] = set()
        canceled_ids: set[str] = set()
        top3_by_race: dict[str, list[dict[str, Any]]] = {}
        scratched_by_race: dict[str, set[int]] = {}
        display_payouts_by_race: dict[str, dict[str, list[dict[str, Any]]]] = {}

        with repo.connect() as conn:
            for row in conn.execute(
                f"""
                SELECT race_id, race_date, venue_name, race_num, race_name, is_finished, race_status
                FROM races
                WHERE race_id IN ({placeholders});
                """,
                race_ids,
            ).fetchall():
                rid_s = str(row["race_id"])
                is_fin = int(row["is_finished"] or 0) == 1
                r_status = str(row["race_status"] or ("FINISHED" if is_fin else "UPCOMING"))
                if not is_fin and r_status != "CANCELED":
                    continue
                race_rows_by_id[rid_s] = {
                    "race_id": rid_s,
                    "race_date": str(row["race_date"] or ""),
                    "venue_name": str(row["venue_name"] or ""),
                    "race_num": int(row["race_num"]) if row["race_num"] is not None else None,
                    "race_name": str(row["race_name"] or ""),
                    "is_finished": is_fin,
                    "race_status": "FINISHED" if is_fin else "CANCELED",
                }
                if is_fin:
                    finished_ids.add(rid_s)
                else:
                    canceled_ids.add(rid_s)

            settled_ids = finished_ids | canceled_ids
            if settled_ids:
                set_list = sorted(settled_ids)
                ph_s = ",".join("?" for _ in set_list)
                for row in conn.execute(
                    f"""
                    SELECT race_id, horse_num, frame_num, horse_name, finish_pos, finish_status,
                           popularity, win_odds, finish_time_sec, margin, last_3f
                    FROM race_entries
                    WHERE race_id IN ({ph_s})
                    ORDER BY race_id ASC, COALESCE(finish_pos, 9999) ASC, horse_num ASC;
                    """,
                    set_list,
                ).fetchall():
                    rid_s = str(row["race_id"])
                    hnum = int(row["horse_num"])
                    f_status = str(row["finish_status"] or "").strip()
                    if f_status in _REFUND_STATUSES:
                        scratched_by_race.setdefault(rid_s, set()).add(hnum)
                    fp = int(row["finish_pos"]) if row["finish_pos"] is not None else None
                    if rid_s in finished_ids and fp is not None and fp <= 3:
                        top3_by_race.setdefault(rid_s, []).append(
                            {
                                "finish_pos": fp,
                                "horse_num": hnum,
                                "frame_num": int(row["frame_num"]) if row["frame_num"] is not None else None,
                                "horse_name": str(row["horse_name"] or ""),
                                "popularity": int(row["popularity"]) if row["popularity"] is not None else None,
                                "win_odds": float(row["win_odds"]) if row["win_odds"] is not None else None,
                                "finish_time_sec": (
                                    float(row["finish_time_sec"]) if row["finish_time_sec"] is not None else None
                                ),
                                "margin": str(row["margin"]).strip() if row["margin"] is not None else None,
                                "last_3f": float(row["last_3f"]) if row["last_3f"] is not None else None,
                            }
                        )

            if finished_ids:
                fin_list = sorted(finished_ids)
                ph_f = ",".join("?" for _ in fin_list)
                for row in conn.execute(
                    f"""
                    SELECT race_id, bet_type, combination, payout_yen, popularity
                    FROM payouts
                    WHERE race_id IN ({ph_f})
                      AND bet_type IN ('tansho', 'fukusho', 'wide', 'sanrenpuku');
                    """,
                    fin_list,
                ).fetchall():
                    rid_s = str(row["race_id"])
                    bt_s = str(row["bet_type"])
                    combo_s = normalize_combination_str(str(row["combination"] or ""))
                    pop_val = int(row["popularity"]) if row["popularity"] is not None else None
                    by_bt = display_payouts_by_race.setdefault(
                        rid_s,
                        {"tansho": [], "fukusho": [], "wide": [], "sanrenpuku": []},
                    )
                    by_bt[bt_s].append(
                        {
                            "combination": combo_s,
                            "payout_yen": int(row["payout_yen"] or 0),
                            "popularity": pop_val,
                        }
                    )

        # 精算照合用 payout_map は performance_history.json と完全に同じローダーで構築する
        payout_map: dict[tuple[str, str, str], int] = {}
        if finished_ids:
            payouts_by_race = repo.load_payouts_for_races(sorted(finished_ids))
            for rid_s, by_bt in payouts_by_race.items():
                for bt_s, by_combo in by_bt.items():
                    for combo_s, pay_y in by_combo.items():
                        payout_map[(rid_s, bt_s, combo_s)] = int(pay_y)

        for rid_s in sorted(race_rows_by_id.keys()):
            rmeta = race_rows_by_id[rid_s]
            pred_race = race_by_id[rid_s]
            scratched = scratched_by_race.get(rid_s, set())
            raw_pay = display_payouts_by_race.get(
                rid_s,
                {"tansho": [], "fukusho": [], "wide": [], "sanrenpuku": []},
            )
            sorted_pay: dict[str, list[dict[str, Any]]] = {}
            for bt_key in ("tansho", "fukusho", "wide", "sanrenpuku"):
                sorted_pay[bt_key] = sorted(
                    raw_pay.get(bt_key, []),
                    key=lambda x: (x["popularity"] is None, x["popularity"] or 9999, x["combination"]),
                )
            settlement = _build_race_bet_settlement(
                pred_race,
                rid_s,
                payout_map,
                scratched,
                is_race_canceled=(rmeta["race_status"] == "CANCELED"),
            )
            merged_results[rid_s] = {
                **rmeta,
                "race_date": rmeta["race_date"] or str(pred_race.get("race_date") or ""),
                "top3": sorted(
                    top3_by_race.get(rid_s, []),
                    key=lambda x: (x["finish_pos"], x["horse_num"]),
                ),
                "scratched_horse_nums": sorted(scratched),
                "payouts": sorted_pay,
                "settlement": settlement,
            }

    ordered_results = {rid_k: merged_results[rid_k] for rid_k in sorted(merged_results.keys())}
    avail_dates = sorted({str(v.get("race_date") or "") for v in ordered_results.values() if v.get("race_date")})
    payload = {
        "schema_version": "3.2",
        "model_version": model_version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_races": len(ordered_results),
        "available_dates": avail_dates,
        "results": ordered_results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "output_path": str(out_path),
        "total_races": len(ordered_results),
        "available_dates": avail_dates,
    }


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
    merged_mark_records: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for rec in prev.get("daily_records", []):
                if bt_data is not None and rec.get("source") == "walk_forward_backtest":
                    continue
                key = (str(rec["date"]), str(rec["category"]))
                merged_records[key] = dict(rec)
            for mrec in prev.get("mark_daily_records", []):
                if bt_data is not None and mrec.get("source") == "walk_forward_backtest":
                    continue
                mkey = (str(mrec["date"]), str(mrec["mark"]))
                merged_mark_records[mkey] = dict(mrec)
        except Exception:
            pass

    # 2. backtest_report.json のウォークフォワード検証実績を補完
    #    ※ 既に本番確定精算済み（settled_live_prediction）の同日・同区分は上書きしない
    if bt_data is not None:
        bt_ver = _resolve_doc_model_version(bt_data, model_version)
        box5_thr = _resolve_backtest_box5_threshold(bt_data)
        wide_ev_thr = _resolve_backtest_wide_ev_threshold(bt_data)
        form12_thr = _resolve_backtest_form12_threshold(bt_data)
        box5_strat = (
            "sanrenpuku_box5_ev"
            if _find_strategy_curve(bt_data, "sanrenpuku_box5_ev", box5_thr)
            else "sanrenpuku_box5_ev_l3_place"
        )
        curve_mapping = (
            ("wide_nagashi3", "wide_nagashi3_ev", 1.20),
            ("sanrenpuku_box5", box5_strat, box5_thr),
            ("sanrenpuku_form12", "sanrenpuku_form12_ev_l3_place", form12_thr),
            ("quant_wide", "wide_ev", wide_ev_thr),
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

        for mpt in bt_data.get("mark_daily_records", []):
            md_str = str(mpt["date"])
            mk_str = str(mpt["mark"])
            mkey = (md_str, mk_str)
            existing_m = merged_mark_records.get(mkey)
            if existing_m and existing_m.get("source") == "settled_live_prediction":
                continue
            sym, lbl = _MARK_LABEL_MAP.get(mk_str, (str(mpt.get("symbol") or ""), str(mpt.get("label") or "")))
            merged_mark_records[mkey] = {
                "date": md_str,
                "mark": mk_str,
                "symbol": sym,
                "label": lbl,
                "races": int(mpt.get("races", 0)),
                "win_hits": int(mpt.get("win_hits", 0)),
                "place_hits": int(mpt.get("place_hits", 0)),
                "tansho_return_yen": int(mpt.get("tansho_return_yen", 0)),
                "fukusho_return_yen": int(mpt.get("fukusho_return_yen", 0)),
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

            try:
                live_mark_recs = _settle_mark_accuracy_from_predictions(
                    repo,
                    {"is_production_prediction": True, "model_version": model_version, "races": all_races},
                    archive_by_date=archive_by_date,
                    model_version_by_date=version_by_date,
                    default_model_version=model_version,
                )
                for mkey, mrec in live_mark_recs.items():
                    existing_m = merged_mark_records.get(mkey)
                    if (
                        existing_m
                        and existing_m.get("source") == "settled_live_prediction"
                        and int(existing_m.get("races", 0)) > 0
                        and int(mrec.get("races", 0)) == 0
                    ):
                        continue
                    merged_mark_records[mkey] = mrec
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
    ordered_mark_records = sorted(merged_mark_records.values(), key=lambda x: (x["date"], x["mark"]))
    dates = sorted({r["date"] for r in ordered_records})

    # CATEGORY_SPECS のメイン②表記を実バックテスト採用閾値と同期（存在する場合）
    categories_out = [dict(c) for c in CATEGORY_SPECS]
    if bt_data is not None:
        bt_box5_thr = _resolve_backtest_box5_threshold(bt_data)
        bt_wide_ev_thr = _resolve_backtest_wide_ev_threshold(bt_data)
        bt_form12_thr = _resolve_backtest_form12_threshold(bt_data)
        for c in categories_out:
            if c["key"] == "quant_wide":
                c["description"] = (
                    "実戦主力①（--buy-mode primary / ev_only 対象）："
                    f"5,000回MC同時確率 × オッズ EV≧{bt_wide_ev_thr:.2f} のワイド厳選"
                )
            elif c["key"] == "sanrenpuku_box5":
                c["label"] = f"【補助②】3連複5頭BOX（L4 MC選出・1,000円・EV≧{bt_box5_thr:.2f}）"
                c["description"] = (
                    f"L4 MC最終複勝上位5頭 × L4 MC（5,000回）同時EV≧{bt_box5_thr:.2f}"
                    "（100円×10点＝1,000円固定）"
                )
            elif c["key"] == "sanrenpuku_form12":
                c["label"] = f"【主力②】3連複7頭12点フォーメーション（1,200円・EV≧{bt_form12_thr:.2f}）"
                c["description"] = (
                    f"実戦主力②：1頭目1位 / 2頭目2〜4位 / 3頭目2〜7位"
                    f"（100円×12点＝1,200円・EV≧{bt_form12_thr:.2f}）"
                )

    payload = {
        "schema_version": "3.2",
        "model_version": model_version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "date_range": [dates[0], dates[-1]] if dates else [],
        "categories": categories_out,
        "daily_records": ordered_records,
        "mark_specs": [dict(m) for m in MARK_SPECS],
        "mark_daily_records": ordered_mark_records,
        "pending_payout_records": pending_payout_records,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 週末予想画面向け：レース別の確定結果・払戻金・的中判定を分離出力（予想ファイルは一切書き換えない）
    race_results_summary: Optional[dict[str, Any]] = None
    if repo is not None:
        try:
            race_results_summary = export_race_results(
                docs_dir=docs_dir,
                repo=repo,
                model_version=model_version,
            )
        except Exception as exc:
            logger.warning("race_results.json の出力に失敗しました: %s", exc)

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

    result_summary: dict[str, Any] = {
        "output_path": str(out_path),
        "date_range": payload["date_range"],
        "total_records": len(ordered_records),
        "settled_live_count": len(settled_live_keys),
        "settled_live_dates": sorted({d for d, _ in settled_live_keys}),
        "pending_payout_records": pending_payout_records,
        "category_summary": cat_summary,
    }
    if race_results_summary is not None:
        result_summary["race_results_path"] = race_results_summary["output_path"]
        result_summary["race_results_count"] = race_results_summary["total_races"]
    return result_summary
