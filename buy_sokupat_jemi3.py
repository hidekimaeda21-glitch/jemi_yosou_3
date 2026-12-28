#!/usr/bin/env python3
"""ジェミ予想3（Jemi Yosou Next）専用 即PAT自動購入スクリプト（独立ファイル）。

【重要な安全・セキュリティ設計】
1. 既存の buy_sokupat.py / buy_sokupat_jemi2.py には一切触れず、ジェミ予想3専用として独立動作します。
2. 初期設定は安全のため `DRY_RUN = True`（購入確定ボタンの直前で必ず停止）です。
   自動決済まで実行する場合は、内容確認後に `DRY_RUN = False` かつ `--execute` を指定してください。
3. 即PATのログイン情報・認証情報は本ファイル内に一切直書きしません。
   必ず環境変数（または .gitignore 対象の .env ファイル）で設定してください：
     - SOKUPAT_INET_ID        : INET-ID
     - SOKUPAT_SUBSCRIBER_NO  : 加入者番号
     - SOKUPAT_PIN            : 暗証番号（4桁）
     - SOKUPAT_PARS_NO        : P-ARS番号（4桁）
4. テスト専用オラクルJSON（is_production_prediction=False / TEST_ORACLE_REPLAY）を
   誤って読み込んだ場合は自動的に実行を中断します。

【使用例（手元Windows PC）】
  # 1) ブラウザを起動せず、読み込み・BUY抽出・金額検算だけ確認（最も安全）
  python buy_sokupat_jemi3.py --mode races --buy-mode main_only --date 2026-12-27 --simulate-only
  python buy_sokupat_jemi3.py --mode races --buy-mode ev_only --date 2026-12-26 --simulate-only
  python buy_sokupat_jemi3.py --mode races --buy-mode both --sanrenpuku-type form12 --date 2026-12-27 --simulate-only
  python buy_sokupat_jemi3.py --mode win5 --preset standard --simulate-only

  # 2) GitHub Pages 上の最新 predictions.json を直接読み込んでドライラン確認
  python buy_sokupat_jemi3.py --predictions-source https://<user>.github.io/<repo>/predictions.json --simulate-only

  # 3) 即PAT画面操作のドライラン（購入確定ボタン直前で安全停止）
  python buy_sokupat_jemi3.py --mode races --date 2026-12-27
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path
from typing import Any, Optional

# ==============================================================================
# 安全設定（手元環境に合わせてここだけ確認・調整してください）
# ==============================================================================
DRY_RUN: bool = True  # True: 購入確定ボタン直前で安全停止 / False: 自動決済まで実行
MAX_DAILY_BUDGET_YEN: int = 25_000  # 1日の総投資上限（安全ブレーカー）
MAX_PER_RACE_YEN: int = 1_900  # 通常レース1レースあたり上限（ワイド3点900円 + 3連複BOX5 1,000円 = 1,900円）
MAX_EV_WIDE_PER_RACE_YEN: int = 1_000  # 通常定量EV厳選（ワイド）1レースあたり上限
MAX_UPSET_TICKET_YEN: int = 200  # 展開逆転穴馬（ヒモ・抑え専用）1点あたり上限
WIDE_NAGASHI3_UNIT_YEN: int = 300  # ワイド◎軸流し3点の1点あたり金額（3点×300円=900円）
BOX5_UNIT_YEN: int = 100  # 3連複5頭BOXの1点あたり金額（10点×100円=1,000円）
FORM12_UNIT_YEN: int = 100  # 3連複7頭12点フォーメーションの1点あたり金額（12点×100円=1,200円）
DEFAULT_BUY_MODE: str = "primary"  # primary（推奨デフォルト） / main_only / ev_only / both
DEFAULT_SANRENPUKU_TYPE: str = "form12"  # form12（主力デフォルト） / box5 / both
MIN_MINUTES_BEFORE_POST: int = 3  # 発走何分前までを購入対象とするか（締切間際の誤送信防止）
HEADLESS_BROWSER: bool = False  # False: ブラウザ画面を目視確認しながら操作

DEFAULT_PREDICTIONS_PATH = Path("docs/predictions.json")
DEFAULT_WIN5_PATH = Path("docs/win5.json")
DEFAULT_SELECTORS_PATH = Path("config/sokupat_selectors.json")
DEFAULT_SCREENSHOT_DIR = Path("logs/screenshots")
BET_HISTORY_DIR = Path("logs")

JST = timezone(timedelta(hours=9))

# 即PAT画面DOMセレクタ既定値（外部 config/sokupat_selectors.json がある場合はそちらで上書き）
SOKUPAT_CONFIG: dict[str, Any] = {
    "login_url": "https://www.ipat.jra.go.jp/",
    "inet_id_input": "input[name='inetid']",
    "login_submit_btn": "a[onclick*='DoLogin'], input[type='submit']",
    "subscriber_input": "input[name='i']",
    "pin_input": "input[name='p']",
    "pars_input": "input[name='r']",
    "auth_submit_btn": "a[onclick*='DoLogin'], button[type='submit']",
    "normal_bet_entry_btn": "a[href*='bet'], button:has-text('通常投票'), a:has-text('通常投票')",
    "venue_btn_template": "button:has-text('{venue}'), a:has-text('{venue}'), label:has-text('{venue}')",
    "race_btn_template": "button:has-text('{race_no}R'), a:has-text('{race_no}R'), li[data-race='{race_no}']",
    "bet_type_select": "select#bet-basic-type, select[name='type']",
    "bet_type_values": {"wide": "5", "sanrenpuku": "7"},
    "bet_type_btn_templates": {
        "wide": "button:has-text('ワイド'), a:has-text('ワイド'), label:has-text('ワイド')",
        "sanrenpuku": "button:has-text('3連複'), a:has-text('3連複'), label:has-text('3連複')",
    },
    "bet_method_select": "select#bet-basic-method, select[name='method']",
    "bet_method_values": {"normal": "1", "box": "3", "formation": "4", "nagashi": "2"},
    "bet_method_btn_templates": {
        "normal": "button:has-text('通常'), a:has-text('通常'), label:has-text('通常')",
        "box": "button:has-text('ボックス'), a:has-text('ボックス'), label:has-text('ボックス')",
        "formation": (
            "button:has-text('フォーメーション'), a:has-text('フォーメーション'), "
            "label:has-text('フォーメーション')"
        ),
        "nagashi": "button:has-text('ながし'), a:has-text('ながし'), label:has-text('ながし')",
    },
    "horse_checkbox_template": (
        "label[for='no{horse_num}'], input[name='horse'][value='{horse_num}'], "
        "tr[data-horse='{horse_num}'] input[type='checkbox']"
    ),
    "formation_col_horse_template": (
        "td.col{col_idx} input[value='{horse_num}'], input[name='col{col_idx}'][value='{horse_num}'], "
        "label[for='col{col_idx}_no{horse_num}']"
    ),
    "amount_hundred_input": "input[name='money'], input#input-money, input[ng-model*='money']",
    "set_btn": "button:has-text('セット'), a:has-text('セット'), input[value*='セット']",
    "vote_list_btn": "button:has-text('入力終了'), a:has-text('入力終了'), button:has-text('合計金額確認')",
    # 投票確定前の最終金額確認＆購入確定ボタン（DRY_RUN=True ではここで必ず停止）
    "final_amount_input": "input[name='sum']",
    "final_confirm_btn": "button.btn-vote-confirm, a[onclick*='VoteSubmit']",
}


class SafetyAbortError(RuntimeError):
    """安全ガード（テストJSON混入・予算超過・認証不足等）による実行中断例外。"""


def load_sokupat_selectors(path: Optional[Path] = None) -> dict[str, Any]:
    """外部JSONファイルから即PATセレクタ定義を読み込み既定値へマージする。

    - ファイルが存在しない場合は内蔵既定値 SOKUPAT_CONFIG をそのまま返す。
    - JSON構文エラーやdict以外のルート構造の場合は SafetyAbortError を送出する。
    """
    merged: dict[str, Any] = json.loads(json.dumps(SOKUPAT_CONFIG, ensure_ascii=False))
    target = Path(path) if path is not None else DEFAULT_SELECTORS_PATH
    if not target.exists():
        return merged
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SafetyAbortError(f"即PATセレクタJSONの読み込みに失敗しました ({target}): {exc}") from exc
    if not isinstance(loaded, dict):
        raise SafetyAbortError(f"即PATセレクタJSONのルートはオブジェクト(dict)である必要があります: {target}")
    for key, val in loaded.items():
        if str(key).startswith("_comment"):
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key].update(val)
        else:
            merged[key] = val
    return merged


def _send_notify_event(event: str, **kwargs: Any) -> dict[str, str]:
    """jemi_yosou.notify が利用可能な場合のみ Discord / LINE 通知を送る（未設定・失敗時は安全継続）。"""
    try:
        from jemi_yosou import notify as _notify_mod
    except ImportError:
        src_dir = Path(__file__).resolve().parent / "src"
        if src_dir.exists() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        try:
            from jemi_yosou import notify as _notify_mod
        except ImportError:
            return {"discord": "skipped_module_unavailable", "line": "skipped_module_unavailable"}
    try:
        if event == "buy_detected":
            return _notify_mod.notify_buy_detected(**kwargs)
        if event == "completed":
            return _notify_mod.notify_purchase_completed(**kwargs)
        if event == "error":
            return _notify_mod.notify_error(**kwargs)
    except Exception as exc:
        print(f"[WARN] 通知送信をスキップしました: {exc}", file=sys.stderr)
    return {"discord": "skipped_error", "line": "skipped_error"}


@dataclass(frozen=True)
class SokuPatCredentials:
    """環境変数から読み込む即PAT認証情報（__repr__で機密値をマスク）。"""

    inet_id: str
    subscriber_no: str
    pin: str
    pars_no: str

    def __repr__(self) -> str:
        return "SokuPatCredentials(inet_id='***', subscriber_no='***', pin='***', pars_no='***')"


@dataclass(frozen=True)
class RacePurchaseOrder:
    race_date: str
    race_no: int
    venue: str
    race_name: str
    start_time: str
    rank: str
    confidence: float
    action: str
    box_numbers: list[int]
    bet_type: str = "sanrenpuku_box_5"  # "wide_nagashi_3" / "sanrenpuku_box_5" / "sanrenpuku_form_12" / "quant_wide"
    points: int = 10
    unit_yen: int = BOX5_UNIT_YEN
    total_yen: int = 1000
    expected_ev: float = 0.0
    race_id: str = ""
    axis_horse_num: Optional[int] = None
    partner_horse_nums: list[int] = field(default_factory=list)
    combinations: list[str] = field(default_factory=list)
    ticket_stakes: dict[str, int] = field(default_factory=dict)
    formation_cols: list[list[int]] = field(default_factory=list)
    bet_label: str = ""


@dataclass(frozen=True)
class UpsetTicketOrder:
    """展開逆転穴馬のヒモ・抑え専用（ワイド100〜200円 / 3連複3列目100円）注文。"""

    race_date: str
    race_no: int
    venue: str
    race_name: str
    start_time: str
    bet_type: str  # "wide" or "sanrenpuku" のみ許可
    combination: str
    role: str
    upset_horse_num: int
    upset_horse_name: str
    ev: float
    stake_yen: int
    badges: list[str] = field(default_factory=list)
    reason: str = ""
    race_id: str = ""


@dataclass(frozen=True)
class Win5PurchaseOrder:
    target_date: str
    preset_key: str
    preset_label: str
    legs: list[dict[str, Any]]
    selections: list[list[int]]
    points: int
    budget_yen: int
    est_hit_prob: float


@dataclass
class ExecutionPlan:
    mode: str
    dry_run: bool
    target_date: str
    buy_mode: str = DEFAULT_BUY_MODE
    sanrenpuku_type: str = "box5"
    race_orders: list[RacePurchaseOrder] = field(default_factory=list)
    upset_orders: list[UpsetTicketOrder] = field(default_factory=list)
    win5_order: Optional[Win5PurchaseOrder] = None
    skipped_reasons: list[str] = field(default_factory=list)

    @property
    def total_budget_yen(self) -> int:
        race_sum = sum(o.total_yen for o in self.race_orders)
        upset_sum = sum(u.stake_yen for u in self.upset_orders)
        win5_sum = self.win5_order.budget_yen if self.win5_order else 0
        return race_sum + upset_sum + win5_sum


# ==============================================================================
# 環境変数 / .env 読込（認証情報の完全分離）
# ==============================================================================
def load_dotenv_file(dotenv_path: Path = Path(".env")) -> None:
    """手元環境の .env ファイルが存在すれば環境変数へ読み込む（既存環境変数を優先）。"""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def load_credentials_from_env() -> SokuPatCredentials:
    """環境変数から即PAT認証情報を読み込む。未設定時は安全な案内を出して中断する。"""
    load_dotenv_file()
    required = {
        "SOKUPAT_INET_ID": os.environ.get("SOKUPAT_INET_ID", "").strip(),
        "SOKUPAT_SUBSCRIBER_NO": os.environ.get("SOKUPAT_SUBSCRIBER_NO", "").strip(),
        "SOKUPAT_PIN": os.environ.get("SOKUPAT_PIN", "").strip(),
        "SOKUPAT_PARS_NO": os.environ.get("SOKUPAT_PARS_NO", "").strip(),
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        raise SafetyAbortError(
            "即PAT認証情報の環境変数が未設定です: "
            + ", ".join(missing)
            + "\n手元PCの .env（.gitignore 対象）または環境変数に設定してください（コード直書き禁止）。"
        )
    return SokuPatCredentials(
        inet_id=required["SOKUPAT_INET_ID"],
        subscriber_no=required["SOKUPAT_SUBSCRIBER_NO"],
        pin=required["SOKUPAT_PIN"],
        pars_no=required["SOKUPAT_PARS_NO"],
    )


# ==============================================================================
# JSON 読込・安全検証・購入計画構築
# ==============================================================================
def load_json_source(source: str | Path) -> dict[str, Any]:
    """ローカルファイルパスまたは GitHub Pages 等の HTTP(S) URL から JSON を読み込む。"""
    src_str = str(source)
    if src_str.startswith(("http://", "https://")):
        req = urllib.request.Request(src_str, headers={"User-Agent": "JemiYosou3-Client/3.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    path = Path(src_str)
    if not path.exists():
        raise FileNotFoundError(f"JSONファイルが見つかりません: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_production_json(payload: dict[str, Any], label: str) -> None:
    """テスト専用オラクルJSON（TEST_ORACLE_REPLAY）の誤購入を構造的にブロックする。"""
    if payload.get("is_production_prediction") is False or payload.get("prediction_mode") == "TEST_ORACLE_REPLAY":
        raise SafetyAbortError(
            f"安全ガード発動：{label} はテスト専用（TEST_ORACLE_REPLAY）データのため投票処理を実行できません。"
        )


def _load_already_bought_keys(target_date: str, history_dir: Path = BET_HISTORY_DIR) -> set[str]:
    hist_file = history_dir / f"bet_history_{target_date}.json"
    if not hist_file.exists():
        return set()
    try:
        data = json.loads(hist_file.read_text(encoding="utf-8"))
        return set(data.get("bought_keys", []))
    except Exception:
        return set()


def _save_bought_key(target_date: str, key: str, history_dir: Path = BET_HISTORY_DIR) -> None:
    history_dir.mkdir(parents=True, exist_ok=True)
    hist_file = history_dir / f"bet_history_{target_date}.json"
    keys = _load_already_bought_keys(target_date, history_dir)
    keys.add(key)
    hist_file.write_text(
        json.dumps(
            {"date": target_date, "updated_at": datetime.now(JST).isoformat(), "bought_keys": sorted(keys)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _is_before_post_deadline(
    race_date: str,
    start_time: str,
    now_jst: Optional[datetime] = None,
    min_minutes_before: int = MIN_MINUTES_BEFORE_POST,
) -> bool:
    """発走時刻の min_minutes_before 分前より前であれば True（購入可能）。"""
    if not start_time or ":" not in start_time:
        return True
    now = now_jst or datetime.now(JST)
    hh, mm = (int(x) for x in start_time.split(":")[:2])
    y, m, d = (int(x) for x in race_date.split("-"))
    post_dt = datetime(y, m, d, hh, mm, tzinfo=JST)
    return now <= (post_dt - timedelta(minutes=min_minutes_before))


def _is_quant_wide_ticket(ticket: dict[str, Any]) -> bool:
    """optimal_bets のチケットが通常定量EV厳選（ワイド）に属するか判定する（重複保護＋旧JSON互換）。"""
    if str(ticket.get("bet_type") or "") != "wide":
        return False
    srcs = ticket.get("source_strategies")
    if isinstance(srcs, list):
        return "quant_wide" in srcs
    if "is_quant_bet" in ticket:
        return bool(ticket["is_quant_bet"])
    return not ticket.get("is_upset_bet")


def _parse_wide_combo(raw_combo: str) -> Optional[str]:
    parts = str(raw_combo or "").strip().replace("=", "-").split("-")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return None
    a_n, b_n = int(parts[0]), int(parts[1])
    if not (1 <= a_n <= 18 and 1 <= b_n <= 18 and a_n != b_n):
        return None
    return f"{min(a_n, b_n)}-{max(a_n, b_n)}"


def _build_form12_combos_local(col1: list[int], col2: list[int], col3: list[int]) -> list[str]:
    uniq: set[tuple[int, int, int]] = set()
    for a in col1:
        ia = int(a)
        for b in col2:
            ib = int(b)
            if ib == ia:
                continue
            for c in col3:
                ic = int(c)
                if ic == ia or ic == ib:
                    continue
                uniq.add(tuple(sorted((ia, ib, ic))))
    return [f"{x}-{y}-{z}" for x, y, z in sorted(uniq)]


def _resolve_form12_from_race(race: dict[str, Any]) -> tuple[str, list[int], list[int], list[int], float, str]:
    """レースdictから3連複7頭12点フォーメーション情報(action, col1, col2, col3, ev, source_note)を返す。"""
    f12 = race.get("sanrenpuku_form12_bet") or {}
    if isinstance(f12, dict) and f12.get("type") == "sanrenpuku_form_12":
        c1 = [int(x) for x in (f12.get("col1") or [])]
        c2 = [int(x) for x in (f12.get("col2") or [])]
        c3 = [int(x) for x in (f12.get("col3") or [])]
        return (
            str(f12.get("action") or "SKIP"),
            c1,
            c2,
            c3,
            float(f12.get("expected_value") or 0.0),
            "json",
        )
    # 旧JSON互換：sanrenpuku_form12_bet 未格納時は L3基礎複勝上位7頭から構成（action == BUY のみ対象）
    horses = list(race.get("horses") or [])
    if len(horses) < 7:
        return "SKIP", [], [], [], 0.0, "fallback_missing"
    ranked = sorted(
        horses,
        key=lambda h: (
            -float(h.get("l3_base_place_prob") if h.get("l3_base_place_prob") is not None else 0.0),
            int(h.get("horse_num") or 99),
        ),
    )
    top7 = [int(h["horse_num"]) for h in ranked[:7]]
    ev_fallback = float((race.get("baseline_bet") or {}).get("expected_value") or 0.0)
    return str(race.get("action") or "SKIP"), [top7[0]], top7[1:4], top7[1:7], ev_fallback, "fallback_l3"


def build_ev_wide_orders(
    predictions_payload: dict[str, Any],
    target_date: Optional[str] = None,
    min_rank: Optional[str] = None,
    check_post_time: bool = True,
    now_jst: Optional[datetime] = None,
    max_per_race_yen: int = MAX_EV_WIDE_PER_RACE_YEN,
    exclude_combos_by_race: Optional[dict[str, set[str]]] = None,
    history_dir: Path = BET_HISTORY_DIR,
) -> tuple[str, list[RacePurchaseOrder], list[str]]:
    """predictions.json の optimal_bets から通常定量EV厳選（ワイド）注文を安全検証付きで生成する。"""
    _assert_production_json(predictions_payload, "predictions.json")
    resolved_date = target_date or str(predictions_payload.get("race_date") or "")
    rank_priority = {"S": 4, "A": 3, "B": 2, "C": 1}
    min_rank_score = rank_priority.get(min_rank or "C", 1)
    bought_keys = _load_already_bought_keys(resolved_date, history_dir)
    excl_map = exclude_combos_by_race or {}

    orders: list[RacePurchaseOrder] = []
    skipped: list[str] = []

    for r in predictions_payload.get("races", []):
        r_date = str(r["race_date"])
        if resolved_date and r_date != resolved_date:
            continue

        opt_bets = r.get("optimal_bets") or []
        qw_raw = [t for t in opt_bets if _is_quant_wide_ticket(t)]
        if not qw_raw:
            continue

        race_no = int(r["race_no"])
        venue = str(r["venue"])
        race_name = str(r["race_name"])
        start_time = str(r.get("start_time") or "")
        rank = str(r["rank"])
        confidence = float(r["confidence"])
        race_id = str(r.get("race_id") or f"{r_date}_{venue}_{race_no}")
        label = f"{r_date} {venue}{race_no}R {race_name}"

        if rank_priority.get(rank, 0) < min_rank_score:
            skipped.append(f"SKIP (EV厳選ワイド {label}): rank={rank} < min_rank={min_rank}")
            continue
        if check_post_time and not _is_before_post_deadline(r_date, start_time, now_jst=now_jst):
            skipped.append(f"SKIP (EV厳選ワイド {label}): 発走締切超過 ({start_time})")
            continue

        excluded_here = excl_map.get(race_id, set())
        ticket_stakes: dict[str, int] = {}
        combos: list[str] = []
        ev_weighted_sum = 0.0
        for t in qw_raw:
            norm_c = _parse_wide_combo(str(t.get("combination") or ""))
            if not norm_c:
                skipped.append(f"SKIP (EV厳選ワイド {label}): 不正な組番 {t.get('combination')}")
                continue
            stake_yen = int(t.get("stake_yen") or 0)
            if stake_yen <= 0 or stake_yen % 100 != 0:
                skipped.append(f"SKIP (EV厳選ワイド {label} {norm_c}): 不正金額 stake_yen={stake_yen}")
                continue
            if norm_c in excluded_here:
                skipped.append(f"SKIP (EV厳選ワイド {label} {norm_c}): メイン①ワイドと重複のため二重購入防止除外")
                continue
            if norm_c in ticket_stakes:
                skipped.append(f"SKIP (EV厳選ワイド {label} {norm_c}): 同一レース内で組番重複のため除外")
                continue
            dedup_key = f"race:{race_id}:quant_wide:{norm_c}"
            if dedup_key in bought_keys:
                skipped.append(f"SKIP (EV厳選ワイド {label} {norm_c}): 既に購入済み ({dedup_key})")
                continue
            ticket_stakes[norm_c] = stake_yen
            combos.append(norm_c)
            ev_weighted_sum += stake_yen * float(t.get("ev") or 0.0)

        if not combos:
            continue

        total_yen = sum(ticket_stakes.values())
        if total_yen > max_per_race_yen:
            raise SafetyAbortError(
                f"EV厳選ワイド 1レース上限超過: {label} ({total_yen:,}円 > {max_per_race_yen:,}円)"
            )
        unique_stakes = set(ticket_stakes.values())
        eff_unit = next(iter(unique_stakes)) if len(unique_stakes) == 1 else (total_yen // len(combos))
        avg_ev = ev_weighted_sum / max(total_yen, 1)
        orders.append(
            RacePurchaseOrder(
                race_date=r_date,
                race_no=race_no,
                venue=venue,
                race_name=race_name,
                start_time=start_time,
                rank=rank,
                confidence=confidence,
                action="BUY",
                box_numbers=[],
                bet_type="quant_wide",
                points=len(combos),
                unit_yen=eff_unit,
                total_yen=total_yen,
                expected_ev=avg_ev,
                race_id=race_id,
                combinations=combos,
                ticket_stakes=ticket_stakes,
                bet_label=f"★通常定量EV厳選（ワイド {len(combos)}点計{total_yen:,}円）",
            )
        )

    return resolved_date, orders, skipped


def build_race_orders(
    predictions_payload: dict[str, Any],
    target_date: Optional[str] = None,
    min_rank: Optional[str] = None,
    bet_filter: str = "all",
    buy_mode: str = DEFAULT_BUY_MODE,
    sanrenpuku_type: str = DEFAULT_SANRENPUKU_TYPE,
    check_post_time: bool = True,
    now_jst: Optional[datetime] = None,
    max_per_race_yen: Optional[int] = None,
    history_dir: Path = BET_HISTORY_DIR,
) -> tuple[str, list[RacePurchaseOrder], list[str]]:
    """predictions.json から購入モード別のBUY注文を生成する。

    - buy_mode:
      * "primary"  : 実戦推奨デフォルト（★通常定量EV厳選ワイド ＋ 3連複7頭12点F）
      * "main_only": 補助枠ワイド◎軸流し（死に票カット1〜3点）＋ 3連複（box5 / form12 / both）
      * "ev_only"  : 通常定量EV厳選（ワイド）のみ
      * "both"     : 補助枠＋通常定量EV厳選（ワイド）（重複組番は二重購入防止で自動除外）
    - sanrenpuku_type: "form12"（推奨） / "box5" / "both"
    """
    _assert_production_json(predictions_payload, "predictions.json")
    if bet_filter not in ("all", "wide", "box5", "form12", "ev_wide"):
        raise SafetyAbortError(
            f"--bet-filter は all / wide / box5 / form12 / ev_wide のいずれかを指定してください: {bet_filter}"
        )
    if buy_mode not in ("primary", "main_only", "ev_only", "both"):
        raise SafetyAbortError(
            f"--buy-mode は primary / main_only / ev_only / both のいずれかを指定してください: {buy_mode}"
        )
    if sanrenpuku_type not in ("box5", "form12", "both"):
        raise SafetyAbortError(
            f"--sanrenpuku-type は box5 / form12 / both のいずれかを指定してください: {sanrenpuku_type}"
        )

    resolved_date = target_date or str(predictions_payload.get("race_date") or "")

    # ev_only または bet_filter=ev_wide の場合は通常定量EV厳選（ワイド）のみ抽出
    if buy_mode == "ev_only" or bet_filter == "ev_wide":
        ev_cap = max_per_race_yen if max_per_race_yen is not None else MAX_EV_WIDE_PER_RACE_YEN
        return build_ev_wide_orders(
            predictions_payload=predictions_payload,
            target_date=resolved_date,
            min_rank=min_rank,
            check_post_time=check_post_time,
            now_jst=now_jst,
            max_per_race_yen=ev_cap,
            history_dir=history_dir,
        )

    # モードに応じた1レース上限デフォルト値
    if max_per_race_yen is not None:
        eff_max_per_race = max_per_race_yen
    else:
        eff_max_per_race = 0 if buy_mode == "primary" else 900  # wide_nagashi_3
        if sanrenpuku_type == "box5":
            eff_max_per_race += 1000
        elif sanrenpuku_type == "form12":
            eff_max_per_race += 1200
        else:
            eff_max_per_race += 2200
        if buy_mode in ("primary", "both"):
            eff_max_per_race += MAX_EV_WIDE_PER_RACE_YEN

    rank_priority = {"S": 4, "A": 3, "B": 2, "C": 1}
    min_rank_score = rank_priority.get(min_rank or "C", 1)
    bought_keys = _load_already_bought_keys(resolved_date, history_dir)

    orders: list[RacePurchaseOrder] = []
    skipped: list[str] = []
    main_wide_combos_by_race: dict[str, set[str]] = {}

    for r in predictions_payload.get("races", []):
        r_date = str(r["race_date"])
        if resolved_date and r_date != resolved_date:
            continue

        race_no = int(r["race_no"])
        venue = str(r["venue"])
        race_name = str(r["race_name"])
        start_time = str(r.get("start_time") or "")
        rank = str(r["rank"])
        confidence = float(r["confidence"])
        box_action = str(r.get("action") or "SKIP")
        wn3 = r.get("wide_nagashi3_bet") or {}
        wn3_action = str(wn3.get("action") or "SKIP")
        box_numbers = [int(x) for x in r.get("box_numbers", [])]
        race_id = str(r.get("race_id") or f"{r_date}_{venue}_{race_no}")
        label = f"{r_date} {venue}{race_no}R {race_name}"

        f12_action, f12_c1, f12_c2, f12_c3, f12_ev, f12_src = _resolve_form12_from_race(r)

        want_wide = (bet_filter == "wide" or (buy_mode != "primary" and bet_filter == "all")) and wn3_action == "BUY"
        want_box5 = (
            bet_filter in ("all", "box5")
            and sanrenpuku_type in ("box5", "both")
            and box_action == "BUY"
        )
        want_form12 = (
            (bet_filter == "form12" or (bet_filter == "all" and sanrenpuku_type in ("form12", "both")))
            and f12_action == "BUY"
        )

        if not want_wide and not want_box5 and not want_form12:
            if buy_mode != "primary":
                skipped.append(f"SKIP ({label}): wide={wn3_action}, box5={box_action}, form12={f12_action}")
            continue

        if rank_priority.get(rank, 0) < min_rank_score:
            skipped.append(f"SKIP ({label}): rank={rank} < min_rank={min_rank}")
            continue

        if check_post_time and not _is_before_post_deadline(r_date, start_time, now_jst=now_jst):
            skipped.append(f"SKIP ({label}): 発走締切超過 ({start_time})")
            continue

        race_orders_here: list[RacePurchaseOrder] = []

        # メイン①：ワイド ◎軸流し3点（通常300円×3点＝900円 / トリガミ回避配分時はtickets[]の金額・点数を使用）
        if want_wide:
            axis_raw = wn3.get("axis_horse_num")
            partners_raw = [int(x) for x in (wn3.get("partner_horse_nums") or [])]
            wn3_tickets_raw = wn3.get("tickets") or []
            unit_yen = int(wn3.get("unit_yen") or WIDE_NAGASHI3_UNIT_YEN)
            valid_axis = axis_raw is not None and 1 <= int(axis_raw) <= 18
            dedup_key = f"race:{race_id}:wide_nagashi_3"

            ticket_stakes: dict[str, int] = {}
            combos: list[str] = []
            ticket_err: Optional[str] = None
            if wn3_tickets_raw:
                parsed_partners: list[int] = []
                for t_raw in wn3_tickets_raw:
                    c_str = str(t_raw.get("combination") or "").strip()
                    s_yen = int(t_raw.get("stake_yen") or unit_yen)
                    parts = c_str.split("-")
                    if len(parts) != 2 or not all(pt.isdigit() for pt in parts):
                        ticket_err = f"不正な組番 {c_str}"
                        break
                    a_n, b_n = int(parts[0]), int(parts[1])
                    if not (1 <= a_n <= 18 and 1 <= b_n <= 18 and a_n != b_n):
                        ticket_err = f"不正な馬番 {c_str}"
                        break
                    if s_yen <= 0 or s_yen % 100 != 0:
                        ticket_err = f"不正金額 stake_yen={s_yen}"
                        break
                    norm_c = f"{min(a_n, b_n)}-{max(a_n, b_n)}"
                    if norm_c in ticket_stakes:
                        ticket_err = f"重複組番 {norm_c}"
                        break
                    ticket_stakes[norm_c] = s_yen
                    combos.append(norm_c)
                    if valid_axis:
                        ax_i = int(axis_raw)
                        if ax_i not in (a_n, b_n):
                            ticket_err = f"軸馬不一致 axis={ax_i}, combo={norm_c}"
                            break
                        parsed_partners.append(b_n if a_n == ax_i else a_n)
                if not ticket_err and (len(combos) < 1 or len(combos) > 3):
                    ticket_err = f"点数範囲外 points={len(combos)}"
                if not ticket_err and not partners_raw:
                    partners_raw = parsed_partners
                elif not ticket_err and parsed_partners:
                    partners_raw = parsed_partners

            valid_partners = (
                1 <= len(partners_raw) <= 3
                and len(set(partners_raw)) == len(partners_raw)
                and all(1 <= p <= 18 for p in partners_raw)
                and (not valid_axis or int(axis_raw) not in partners_raw)
            )
            if not (valid_axis and valid_partners):
                skipped.append(f"SKIP (ワイド◎軸流し {label}): 不正な馬番 axis={axis_raw}, partners={partners_raw}")
            elif ticket_err:
                skipped.append(f"SKIP (ワイド◎軸流し {label}): {ticket_err}")
            elif not ticket_stakes and (unit_yen <= 0 or unit_yen % 100 != 0):
                skipped.append(f"SKIP (ワイド◎軸流し {label}): 不正金額 unit_yen={unit_yen}")
            elif dedup_key in bought_keys:
                skipped.append(f"SKIP (ワイド◎軸流し {label}): 既に購入済み ({dedup_key})")
            else:
                axis_hn = int(axis_raw)
                if not ticket_stakes:
                    combos = [f"{min(axis_hn, p)}-{max(axis_hn, p)}" for p in partners_raw]
                    ticket_stakes = {c: unit_yen for c in combos}
                points = len(combos)
                total_yen = sum(ticket_stakes.values())
                unique_stakes = set(ticket_stakes.values())
                eff_unit = next(iter(unique_stakes)) if len(unique_stakes) == 1 else unit_yen
                bet_lbl = (
                    f"メイン① ワイド◎軸流し（傾斜配分 {points}点計{total_yen:,}円）"
                    if len(unique_stakes) > 1 or points != 3
                    else f"メイン① ワイド◎軸流し3点（{eff_unit}円×{points}点）"
                )
                ev_w = float(wn3.get("expected_value") or 0.0)
                main_wide_combos_by_race.setdefault(race_id, set()).update(combos)
                race_orders_here.append(
                    RacePurchaseOrder(
                        race_date=r_date,
                        race_no=race_no,
                        venue=venue,
                        race_name=race_name,
                        start_time=start_time,
                        rank=rank,
                        confidence=confidence,
                        action="BUY",
                        box_numbers=sorted(box_numbers),
                        bet_type="wide_nagashi_3",
                        points=points,
                        unit_yen=eff_unit,
                        total_yen=total_yen,
                        expected_ev=ev_w,
                        race_id=race_id,
                        axis_horse_num=axis_hn,
                        partner_horse_nums=partners_raw,
                        combinations=combos,
                        ticket_stakes=ticket_stakes,
                        bet_label=bet_lbl,
                    )
                )

        # メイン②：3連複 5頭BOX（100円×10点＝1,000円固定）
        if want_box5:
            dedup_key = f"race:{race_id}:sanrenpuku_box_5"
            if len(box_numbers) != 5 or len(set(box_numbers)) != 5 or any(n < 1 or n > 18 for n in box_numbers):
                skipped.append(f"SKIP (3連複BOX5 {label}): 不正な box_numbers={box_numbers}")
            elif dedup_key in bought_keys:
                skipped.append(f"SKIP (3連複BOX5 {label}): 既に購入済み ({dedup_key})")
            else:
                points = math.comb(len(box_numbers), 3)  # 5頭BOX = 10点
                total_yen = points * BOX5_UNIT_YEN
                ev_b = float((r.get("baseline_bet") or {}).get("expected_value") or 0.0)
                race_orders_here.append(
                    RacePurchaseOrder(
                        race_date=r_date,
                        race_no=race_no,
                        venue=venue,
                        race_name=race_name,
                        start_time=start_time,
                        rank=rank,
                        confidence=confidence,
                        action="BUY",
                        box_numbers=sorted(box_numbers),
                        bet_type="sanrenpuku_box_5",
                        points=points,
                        unit_yen=BOX5_UNIT_YEN,
                        total_yen=total_yen,
                        expected_ev=ev_b,
                        race_id=race_id,
                        bet_label=f"メイン② 3連複5頭BOX（{BOX5_UNIT_YEN}円×{points}点）",
                    )
                )

        # メイン②（新方式）：3連複 7頭12点フォーメーション（1位 / 2〜4位 / 2〜7位・1,200円）
        if want_form12:
            dedup_key = f"race:{race_id}:sanrenpuku_form_12"
            combos_f12 = _build_form12_combos_local(f12_c1, f12_c2, f12_c3)
            all_nums = set(f12_c1 + f12_c2 + f12_c3)
            if (
                len(combos_f12) != 12
                or any(n < 1 or n > 18 for n in all_nums)
                or len(f12_c1) != 1
                or len(f12_c2) != 3
                or len(f12_c3) != 6
            ):
                skipped.append(f"SKIP (3連複7頭12点F {label}): 不正構成 c1={f12_c1}, c2={f12_c2}, c3={f12_c3}")
            elif dedup_key in bought_keys:
                skipped.append(f"SKIP (3連複7頭12点F {label}): 既に購入済み ({dedup_key})")
            else:
                points = len(combos_f12)
                total_yen = points * FORM12_UNIT_YEN
                src_tag = " [旧JSON L3フォールバック]" if f12_src == "fallback_l3" else ""
                race_orders_here.append(
                    RacePurchaseOrder(
                        race_date=r_date,
                        race_no=race_no,
                        venue=venue,
                        race_name=race_name,
                        start_time=start_time,
                        rank=rank,
                        confidence=confidence,
                        action="BUY",
                        box_numbers=sorted(all_nums),
                        bet_type="sanrenpuku_form_12",
                        points=points,
                        unit_yen=FORM12_UNIT_YEN,
                        total_yen=total_yen,
                        expected_ev=f12_ev,
                        race_id=race_id,
                        combinations=combos_f12,
                        ticket_stakes={c: FORM12_UNIT_YEN for c in combos_f12},
                        formation_cols=[f12_c1, f12_c2, f12_c3],
                        bet_label=f"メイン② 新3連複7頭12点F（{FORM12_UNIT_YEN}円×{points}点）{src_tag}",
                    )
                )

        race_total_yen = sum(o.total_yen for o in race_orders_here)
        if race_total_yen > eff_max_per_race:
            raise SafetyAbortError(f"1レース上限超過: {label} ({race_total_yen:,}円 > {eff_max_per_race:,}円)")
        orders.extend(race_orders_here)

    # primary / both モード時は重複組番を自動除外して通常定量EV厳選（ワイド）を統合
    if buy_mode in ("primary", "both") and bet_filter == "all":
        _, ev_orders, ev_skipped = build_ev_wide_orders(
            predictions_payload=predictions_payload,
            target_date=resolved_date,
            min_rank=min_rank,
            check_post_time=check_post_time,
            now_jst=now_jst,
            max_per_race_yen=MAX_EV_WIDE_PER_RACE_YEN,
            exclude_combos_by_race=main_wide_combos_by_race,
            history_dir=history_dir,
        )
        skipped.extend(ev_skipped)
        by_race_sum: dict[str, int] = {}
        for o in orders:
            by_race_sum[o.race_id] = by_race_sum.get(o.race_id, 0) + o.total_yen
        for eo in ev_orders:
            new_sum = by_race_sum.get(eo.race_id, 0) + eo.total_yen
            if new_sum > eff_max_per_race:
                raise SafetyAbortError(
                    f"1レース上限超過(both): {eo.venue}{eo.race_no}R {eo.race_name} "
                    f"({new_sum:,}円 > {eff_max_per_race:,}円)"
                )
            by_race_sum[eo.race_id] = new_sum
            orders.append(eo)

    return resolved_date, orders, skipped


def build_upset_orders(
    predictions_payload: dict[str, Any],
    target_date: Optional[str] = None,
    min_ev: float = 1.50,
    check_post_time: bool = True,
    now_jst: Optional[datetime] = None,
    max_ticket_yen: int = MAX_UPSET_TICKET_YEN,
    history_dir: Path = BET_HISTORY_DIR,
) -> tuple[str, list[UpsetTicketOrder], list[str]]:
    """predictions.json の `upset_bets` から展開逆転穴馬のヒモ・抑え専用注文を安全検証付きで生成する。"""
    _assert_production_json(predictions_payload, "predictions.json")

    resolved_date = target_date or str(predictions_payload.get("race_date") or "")
    bought_keys = _load_already_bought_keys(resolved_date, history_dir)

    orders: list[UpsetTicketOrder] = []
    skipped: list[str] = []

    for r in predictions_payload.get("races", []):
        r_date = str(r["race_date"])
        if resolved_date and r_date != resolved_date:
            continue

        upset_bets = r.get("upset_bets") or []
        if not upset_bets:
            continue

        race_no = int(r["race_no"])
        venue = str(r["venue"])
        race_name = str(r["race_name"])
        start_time = str(r.get("start_time") or "")
        race_id = str(r.get("race_id") or f"{r_date}_{venue}_{race_no}")
        label = f"{r_date} {venue}{race_no}R {race_name}"

        if check_post_time and not _is_before_post_deadline(r_date, start_time, now_jst=now_jst):
            skipped.append(f"SKIP (穴馬ヒモ {label}): 発走締切超過 ({start_time})")
            continue

        for ub in upset_bets:
            bet_type = str(ub.get("bet_type") or "")
            combo = str(ub.get("combination") or "").strip()
            ev = float(ub.get("ev") or 0.0)
            stake_yen = int(ub.get("stake_yen") or 0)

            # 穴馬はワイド・3連複ヒモ専用（単勝大口等の誤混入を構造的に拒否）
            if bet_type not in {"wide", "sanrenpuku"} or not combo:
                skipped.append(f"SKIP (穴馬ヒモ {label}): 許可外券種/組番 ({bet_type}:{combo})")
                continue
            if ev < min_ev:
                skipped.append(f"SKIP (穴馬ヒモ {label} {combo}): EV {ev:.2f} < {min_ev:.2f}")
                continue
            if stake_yen <= 0 or stake_yen > max_ticket_yen or stake_yen % 100 != 0:
                skipped.append(f"SKIP (穴馬ヒモ {label} {combo}): 不正金額 {stake_yen}円 (上限{max_ticket_yen}円)")
                continue

            dedup_key = f"upset:{race_id}:{bet_type}:{combo}"
            if dedup_key in bought_keys:
                skipped.append(f"SKIP (穴馬ヒモ {label} {combo}): 既に購入済み")
                continue

            orders.append(
                UpsetTicketOrder(
                    race_date=r_date,
                    race_no=race_no,
                    venue=venue,
                    race_name=race_name,
                    start_time=start_time,
                    bet_type=bet_type,
                    combination=combo,
                    role=str(ub.get("role") or "upset_overlay"),
                    upset_horse_num=int(ub.get("upset_horse_num") or 0),
                    upset_horse_name=str(ub.get("upset_horse_name") or ""),
                    ev=ev,
                    stake_yen=stake_yen,
                    badges=[str(b) for b in (ub.get("badges") or [])],
                    reason=str(ub.get("reason") or ""),
                    race_id=race_id,
                )
            )

    return resolved_date, orders, skipped


WIN5_PRESET_ALIASES: dict[str, str] = {
    "compact": "light",
    "aggressive": "high",
}

WIN5_PRESET_REVERSE_ALIASES: dict[str, str] = {v: k for k, v in WIN5_PRESET_ALIASES.items()}


def optimize_win5_custom_points(
    legs: list[dict[str, Any]],
    max_points: int,
    max_per_leg: int = 6,
) -> dict[str, Any]:
    """win5.json の legs 候補（L4最終1着確率）から、任意の上限点数（1〜96点）の厳密大域最適解を算出する。"""
    if max_points < 1 or max_points > 96:
        raise SafetyAbortError(f"--win5-max-points は 1〜96 の範囲で指定してください: {max_points}")
    if len(legs) != 5:
        raise SafetyAbortError(f"WIN5対象レース数が5レース揃っていません ({len(legs)}R)。")

    cum_probs: list[list[float]] = []
    leg_sorted_nums: list[list[int]] = []
    max_ks: list[int] = []

    for leg in legs[:5]:
        cands = sorted(
            leg.get("candidates", []),
            key=lambda c: float(c.get("l4_final_win_prob", 0.0)),
            reverse=True,
        )
        limit = min(max_per_leg, len(cands))
        if limit == 0:
            raise SafetyAbortError(f"WIN5 Leg {leg.get('leg_index')} の候補馬データが不足しています。")
        running = 0.0
        c_list: list[float] = []
        for c in cands[:limit]:
            running += max(float(c.get("l4_final_win_prob", 0.0)), 1e-6)
            c_list.append(min(running, 1.0))
        cum_probs.append(c_list)
        leg_sorted_nums.append([int(c["horse_num"]) for c in cands])
        max_ks.append(limit)

    best_counts = [1] * len(cum_probs)
    best_hit_prob = -1.0
    best_points = 1

    for ks in product(*(range(1, m + 1) for m in max_ks)):
        pts = 1
        for k in ks:
            pts *= k
        if pts > max_points:
            continue
        hit_p = 1.0
        for leg_i, k in enumerate(ks):
            hit_p *= cum_probs[leg_i][k - 1]
        if hit_p > best_hit_prob + 1e-12 or (abs(hit_p - best_hit_prob) <= 1e-12 and pts < best_points):
            best_hit_prob = hit_p
            best_counts = list(ks)
            best_points = pts

    selections: list[list[int]] = []
    calc_points = 1
    for leg_i, k in enumerate(best_counts):
        sel = sorted(leg_sorted_nums[leg_i][:k])
        selections.append(sel)
        calc_points *= len(sel)

    return {
        "label": f"カスタム（最大{max_points}点）",
        "points": calc_points,
        "budget_yen": calc_points * 100,
        "counts_per_leg": best_counts,
        "selections": selections,
        "est_hit_prob": round(max(best_hit_prob, 0.0), 5),
    }


def build_win5_order(
    win5_payload: dict[str, Any],
    preset_key: str = "middle",
    max_points: Optional[int] = None,
    target_date: Optional[str] = None,
    history_dir: Path = BET_HISTORY_DIR,
) -> tuple[str, Optional[Win5PurchaseOrder], list[str]]:
    """win5.json から指定プリセットまたは任意上限点数の WIN5 注文オブジェクトを厳格検算付きで生成する。"""
    _assert_production_json(win5_payload, "win5.json")

    w5_date = str(win5_payload.get("target_date") or win5_payload.get("race_date") or "")
    skipped: list[str] = []
    if target_date and w5_date != target_date:
        skipped.append(f"SKIP (WIN5): 対象日不一致 (win5.json={w5_date}, 指定={target_date})")
        return target_date, None, skipped

    legs = win5_payload.get("legs", [])
    if not win5_payload.get("is_complete_win5", False):
        reason = str(win5_payload.get("incomplete_reason") or f"対象レース未充足 ({len(legs)}R)")
        skipped.append(f"SKIP (WIN5): 不完全なWIN5データ (is_complete_win5=False / {reason})")
        return w5_date, None, skipped
    if len(legs) != 5:
        skipped.append(f"SKIP (WIN5): 対象レース数が5未満 ({len(legs)}R)")
        return w5_date, None, skipped

    if max_points is not None:
        resolved_key = f"custom_{int(max_points)}"
        p = optimize_win5_custom_points(legs=legs, max_points=int(max_points))
    else:
        presets = win5_payload.get("presets", {})
        resolved_key = WIN5_PRESET_ALIASES.get(preset_key, preset_key)
        if resolved_key not in presets:
            rev = WIN5_PRESET_REVERSE_ALIASES.get(resolved_key)
            if rev and rev in presets:
                resolved_key = rev
            else:
                raise SafetyAbortError(
                    f"WIN5プリセット '{preset_key}' が見つかりません（候補: {list(presets.keys())}）"
                )
        p = presets[resolved_key]

    selections = [[int(x) for x in leg_sel] for leg_sel in p.get("selections", [])]
    if len(selections) != 5 or any(len(s) == 0 for s in selections):
        raise SafetyAbortError(f"WIN5 selections が不正です: {selections}")

    calc_points = 1
    for s in selections:
        calc_points *= len(s)
    declared_points = int(p.get("points", calc_points))
    if calc_points != declared_points:
        raise SafetyAbortError(f"WIN5点数不整合: 計算値={calc_points} vs JSON={declared_points}")

    budget_yen = calc_points * 100
    dedup_key = f"win5:{w5_date}:{resolved_key}"
    if dedup_key in _load_already_bought_keys(w5_date, history_dir):
        skipped.append(f"SKIP (WIN5 {w5_date}): 既に購入済み ({dedup_key})")
        return w5_date, None, skipped

    return (
        w5_date,
        Win5PurchaseOrder(
            target_date=w5_date,
            preset_key=resolved_key,
            preset_label=str(p.get("label", resolved_key)),
            legs=legs,
            selections=selections,
            points=calc_points,
            budget_yen=budget_yen,
            est_hit_prob=float(p.get("est_hit_prob", 0.0)),
        ),
        skipped,
    )


def validate_daily_budget(plan: ExecutionPlan, max_daily_budget_yen: int = MAX_DAILY_BUDGET_YEN) -> None:
    """1日の総投資予算上限をチェックし、超過時は安全ブレーカーを作動させる。"""
    if plan.total_budget_yen > max_daily_budget_yen:
        raise SafetyAbortError(
            f"安全ブレーカー発動：合計投資予定額 {plan.total_budget_yen:,}円 が"
            f"1日上限 {max_daily_budget_yen:,}円 を超えています。"
        )


# ==============================================================================
# 即PAT ブラウザ実行アダプター（Playwright 同期API・DRY_RUN安全停止付き）
# ==============================================================================
class SokuPatExecutor:
    """即PATブラウザ操作アダプター。

    DRY_RUN=True（デフォルト）では、会場→レース→券種・方式→馬番→金額→セット・
    確認画面遷移＆スクリーンショット保存を行ったうえで、
    **購入確定ボタンの直前で必ず停止** します。
    """

    def __init__(
        self,
        credentials: SokuPatCredentials,
        dry_run: bool = True,
        headless: bool = False,
        selectors: Optional[dict[str, Any]] = None,
        screenshot_dir: Path = DEFAULT_SCREENSHOT_DIR,
    ) -> None:
        self.credentials = credentials
        self.dry_run = dry_run
        self.headless = headless
        self.selectors: dict[str, Any] = selectors if selectors is not None else load_sokupat_selectors()
        self.screenshot_dir = Path(screenshot_dir)
        self.saved_screenshots: list[Path] = []
        self.dom_action_log: list[str] = []

    def _sel(self, key: str) -> Any:
        return self.selectors.get(key, SOKUPAT_CONFIG.get(key))

    def _click_selector(self, page: Any, selector: str, label: str, required: bool = True) -> bool:
        """セレクタに一致する先頭要素をクリックする（required=False の場合は未存在でも安全継続）。"""
        loc = page.locator(selector)
        cnt = loc.count()
        if cnt > 0:
            loc.first.click()
            self.dom_action_log.append(f"click:{label}:{selector}")
            return True
        if required:
            raise SafetyAbortError(
                f"即PAT画面要素が見つかりません [{label}]。config/sokupat_selectors.json を確認してください: "
                f"{selector}"
            )
        return False

    def _select_venue_and_race(self, page: Any, venue: str, race_no: int) -> None:
        """通常投票画面へ遷移し、会場→レース番号を選択する。"""
        entry_sel = str(self._sel("normal_bet_entry_btn") or "")
        if entry_sel:
            self._click_selector(page, entry_sel, "通常投票ボタン", required=False)

        venue_tpl = str(self._sel("venue_btn_template") or "")
        self._click_selector(page, venue_tpl.format(venue=venue), f"会場:{venue}")

        race_tpl = str(self._sel("race_btn_template") or "")
        self._click_selector(page, race_tpl.format(race_no=race_no), f"レース:{race_no}R")

    def _select_bet_type_and_method(self, page: Any, bet_type_key: str, method_key: str) -> None:
        """券種（wide / sanrenpuku）と方式（normal / box / formation）を選択する。"""
        bt_select = str(self._sel("bet_type_select") or "")
        bt_values = self._sel("bet_type_values") or {}
        bt_btns = self._sel("bet_type_btn_templates") or {}
        if bt_select and page.locator(bt_select).count() > 0 and bet_type_key in bt_values:
            page.locator(bt_select).first.select_option(str(bt_values[bet_type_key]))
            self.dom_action_log.append(f"select:bet_type:{bet_type_key}={bt_values[bet_type_key]}")
        elif bet_type_key in bt_btns:
            self._click_selector(page, str(bt_btns[bet_type_key]), f"券種:{bet_type_key}")
        else:
            raise SafetyAbortError(f"未対応の券種セレクタ設定です: {bet_type_key}")

        bm_select = str(self._sel("bet_method_select") or "")
        bm_values = self._sel("bet_method_values") or {}
        bm_btns = self._sel("bet_method_btn_templates") or {}
        if bm_select and page.locator(bm_select).count() > 0 and method_key in bm_values:
            page.locator(bm_select).first.select_option(str(bm_values[method_key]))
            self.dom_action_log.append(f"select:bet_method:{method_key}={bm_values[method_key]}")
        elif method_key in bm_btns:
            self._click_selector(page, str(bm_btns[method_key]), f"方式:{method_key}")
        else:
            raise SafetyAbortError(f"未対応の方式セレクタ設定です: {method_key}")

    def _select_horse_nums(self, page: Any, horse_nums: list[int], col_idx: Optional[int] = None) -> None:
        """指定馬番を選択する（col_idx指定時はフォーメーション列別テンプレートを使用）。"""
        if col_idx is not None:
            tpl = str(self._sel("formation_col_horse_template") or "")
            for hn in horse_nums:
                sel = tpl.format(col_idx=col_idx, horse_num=int(hn))
                self._click_selector(page, sel, f"列{col_idx}-馬番{hn}")
        else:
            tpl = str(self._sel("horse_checkbox_template") or "")
            for hn in horse_nums:
                sel = tpl.format(horse_num=int(hn))
                self._click_selector(page, sel, f"馬番{hn}")

    def _fill_amount_and_set(self, page: Any, unit_yen: int) -> None:
        """100円単位の枚数を金額欄へ入力し、「セット」ボタンをクリックする。"""
        if unit_yen < 100 or unit_yen % 100 != 0:
            raise SafetyAbortError(f"投票金額は100円単位の正数である必要があります: {unit_yen}")
        hundreds = str(unit_yen // 100)
        amt_sel = str(self._sel("amount_hundred_input") or "")
        if page.locator(amt_sel).count() == 0:
            raise SafetyAbortError(
                f"金額入力欄が見つかりません。config/sokupat_selectors.json を確認してください: {amt_sel}"
            )
        page.locator(amt_sel).first.fill(hundreds)
        self.dom_action_log.append(f"fill:amount_hundred:{hundreds}")
        self._click_selector(page, str(self._sel("set_btn") or ""), "セットボタン")

    def _save_screenshot(self, page: Any, label: str) -> Optional[Path]:
        """確認用スクリーンショットを screenshot_dir へ自動保存する（失敗時は警告のみで処理継続）。"""
        try:
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(JST).strftime("%Y%m%d_%H%M%S_%f")[:19]
            safe_label = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label)
            out_path = self.screenshot_dir / f"{ts}_{safe_label}.png"
            page.screenshot(path=str(out_path), full_page=True)
            self.saved_screenshots.append(out_path)
            print(f"  -> [SCREENSHOT] 確認用画面を保存しました: {out_path}")
            return out_path
        except Exception as exc:
            print(f"  -> [WARN] スクリーンショット保存スキップ: {exc}", file=sys.stderr)
            return None

    def execute_plan(self, plan: ExecutionPlan, history_dir: Path = BET_HISTORY_DIR) -> None:
        validate_daily_budget(plan)
        if not plan.race_orders and not plan.upset_orders and plan.win5_order is None:
            print("[INFO] 今回の購入対象（BUY）はありません。処理を終了します。")
            return

        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise SafetyAbortError(
                "ブラウザ自動操作には playwright が必要です。\n"
                "手元Windows PCで以下を実行してください：\n"
                "  pip install playwright && playwright install chromium\n"
                "（※ブラウザなしで注文確認だけ行う場合は `--simulate-only` を使用してください）"
            ) from exc

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=self.headless)
            context = browser.new_context(locale="ja-JP")
            page = context.new_page()
            try:
                self._login(page)
                for order in plan.race_orders:
                    self._place_main_race_order(page, order, history_dir=history_dir)
                for u_order in plan.upset_orders:
                    self._place_upset_ticket(page, u_order, history_dir=history_dir)
                if plan.win5_order is not None:
                    self._place_win5(page, plan.win5_order, history_dir=history_dir)
            finally:
                if self.dry_run:
                    print("[DRY_RUN] 画面確認のため10秒待機してからブラウザを閉じます...")
                    page.wait_for_timeout(10_000)
                browser.close()

    def _login(self, page: Any) -> None:
        """即PATログイン画面へ遷移し、環境変数から取得した認証情報を入力する。"""
        login_url = str(self._sel("login_url"))
        print(f"[STEP] 即PATログイン画面へアクセス: {login_url}")
        page.goto(login_url, wait_until="domcontentloaded", timeout=30_000)

        # Step 1: INET-ID 入力
        page.fill(str(self._sel("inet_id_input")), self.credentials.inet_id)
        page.click(str(self._sel("login_submit_btn")))
        page.wait_for_load_state("domcontentloaded")

        # Step 2: 加入者番号・暗証番号・P-ARS番号入力（ログには一切印字しない）
        page.fill(str(self._sel("subscriber_input")), self.credentials.subscriber_no)
        page.fill(str(self._sel("pin_input")), self.credentials.pin)
        page.fill(str(self._sel("pars_input")), self.credentials.pars_no)
        page.click(str(self._sel("auth_submit_btn")))
        page.wait_for_load_state("domcontentloaded")
        print("[STEP] ログイン認証ステップ送信完了")

    def _place_main_race_order(self, page: Any, order: RacePurchaseOrder, history_dir: Path) -> None:
        """通常レース投票のDOM遷移（会場→レース→券種・方式→馬番→金額→セット→スクショ→安全停止/確定）。"""
        if order.bet_type == "wide_nagashi_3":
            if order.ticket_stakes and len(set(order.ticket_stakes.values())) > 1:
                combo_desc = ", ".join(f"{c}:{order.ticket_stakes[c]}円" for c in order.combinations)
                desc = (
                    f"ワイド◎軸流し({order.points}点・傾斜配分) ◎{order.axis_horse_num}→{order.partner_horse_nums} "
                    f"({combo_desc}) | 計{order.total_yen:,}円"
                )
            else:
                desc = (
                    f"ワイド◎軸流し{order.points}点 ◎{order.axis_horse_num}→{order.partner_horse_nums} "
                    f"({', '.join(order.combinations)}) | {order.unit_yen}円×{order.points}点={order.total_yen:,}円"
                )
            dedup_key = f"race:{order.race_id}:wide_nagashi_3"
        elif order.bet_type == "sanrenpuku_form_12":
            cols = order.formation_cols
            col_txt = (
                f"◎{cols[0]} / 2列目{cols[1]} / 3列目{cols[2]}"
                if len(cols) == 3
                else f"7頭{order.box_numbers}"
            )
            desc = f"新3連複7頭12点F {col_txt} | {order.unit_yen}円×{order.points}点={order.total_yen:,}円"
            dedup_key = f"race:{order.race_id}:sanrenpuku_form_12"
        elif order.bet_type == "quant_wide":
            combo_desc = ", ".join(
                f"{c}:{order.ticket_stakes.get(c, order.unit_yen)}円" for c in order.combinations
            )
            desc = f"EV厳選ワイド({order.points}点) ({combo_desc}) | 計{order.total_yen:,}円"
            dedup_key = f"race:{order.race_id}:quant_wide:{','.join(order.combinations)}"
        else:
            desc = f"3連複5頭BOX {order.box_numbers} | {order.unit_yen}円×{order.points}点={order.total_yen:,}円"
            dedup_key = f"race:{order.race_id}:sanrenpuku_box_5"

        print(
            f"[ORDER] {order.venue}{order.race_no}R {order.race_name} ({order.start_time}) "
            f"| {desc} | EV={order.expected_ev:.2f}"
        )

        # 1) 会場選択 → レース選択
        self._select_venue_and_race(page, order.venue, order.race_no)

        # 2) 券種・方式選択 → 馬番選択 → 金額入力 → セット
        if order.bet_type in ("quant_wide", "wide_nagashi_3"):
            self._select_bet_type_and_method(page, "wide", "normal")
            for combo in order.combinations:
                parts = [int(p) for p in combo.split("-") if p.isdigit()]
                if len(parts) != 2:
                    raise SafetyAbortError(f"不正なワイド組番のため中断しました: {combo}")
                stake_yen = int(order.ticket_stakes.get(combo, order.unit_yen))
                self._select_horse_nums(page, parts)
                self._fill_amount_and_set(page, stake_yen)
        elif order.bet_type == "sanrenpuku_form_12":
            if len(order.formation_cols) != 3 or any(len(c) == 0 for c in order.formation_cols):
                raise SafetyAbortError(f"3連複フォーメーション列が不正です: {order.formation_cols}")
            self._select_bet_type_and_method(page, "sanrenpuku", "formation")
            for col_idx, col_horses in enumerate(order.formation_cols, start=1):
                self._select_horse_nums(page, col_horses, col_idx=col_idx)
            self._fill_amount_and_set(page, order.unit_yen)
        elif order.bet_type == "sanrenpuku_box_5":
            if len(order.box_numbers) != 5:
                raise SafetyAbortError(f"3連複BOX馬番が5頭ではありません: {order.box_numbers}")
            self._select_bet_type_and_method(page, "sanrenpuku", "box")
            self._select_horse_nums(page, order.box_numbers)
            self._fill_amount_and_set(page, order.unit_yen)
        else:
            raise SafetyAbortError(f"未対応のbet_typeです: {order.bet_type}")

        # 3) 投票確認画面へ遷移（存在すればクリック）＆確認用スクリーンショット保存
        vote_list_sel = str(self._sel("vote_list_btn") or "")
        if vote_list_sel:
            self._click_selector(page, vote_list_sel, "合計金額確認ボタン", required=False)
        self._save_screenshot(page, f"pre_confirm_{order.venue}{order.race_no}R_{order.bet_type}")

        if self.dry_run:
            print(
                f"  -> [DRY_RUN 停止] 購入確定ボタンの直前で安全停止しました "
                f"(合計 {order.total_yen:,}円 / 自動決済は未実行)"
            )
            return

        # 4) DRY_RUN = False かつ --execute 明示時のみ最終決済ボタンをクリック
        final_amt_sel = str(self._sel("final_amount_input") or "")
        if final_amt_sel and page.locator(final_amt_sel).count() > 0:
            page.fill(final_amt_sel, str(order.total_yen))
            self.dom_action_log.append(f"fill:final_amount:{order.total_yen}")
        page.click(str(self._sel("final_confirm_btn")))
        self.dom_action_log.append(f"click:final_confirm:{order.bet_type}")
        self._save_screenshot(page, f"executed_{order.venue}{order.race_no}R_{order.bet_type}")
        if order.bet_type == "quant_wide":
            for c in order.combinations:
                _save_bought_key(order.race_date, f"race:{order.race_id}:quant_wide:{c}", history_dir)
        else:
            _save_bought_key(order.race_date, dedup_key, history_dir)
        print(f"  -> [EXECUTED] 投票確定＆重複防止履歴へ記録しました: {dedup_key}")

    def _place_sanrenpuku_box5(self, page: Any, order: RacePurchaseOrder, history_dir: Path) -> None:
        """後方互換エイリアス。"""
        self._place_main_race_order(page, order, history_dir=history_dir)

    def _place_upset_ticket(self, page: Any, order: UpsetTicketOrder, history_dir: Path) -> None:
        """展開逆転穴馬のヒモ・抑え専用買い目（ワイド/3連複3列目）の入力＆安全停止フック。"""
        bt_jp = "ワイド抑え" if order.bet_type == "wide" else "3連複ヒモ"
        badge_txt = " / ".join(order.badges) if order.badges else "展開逆転穴"
        print(
            f"[UPSET] {order.venue}{order.race_no}R {order.race_name} ({order.start_time}) "
            f"| {bt_jp} {order.combination} (穴:#{order.upset_horse_num} {order.upset_horse_name}) "
            f"| {order.stake_yen:,}円 | EV={order.ev:.2f} | [{badge_txt}]"
        )
        self._save_screenshot(page, f"pre_confirm_upset_{order.venue}{order.race_no}R_{order.bet_type}")
        if self.dry_run:
            print(
                f"  -> [DRY_RUN 停止] 穴馬ヒモ/抑え購入確定ボタンの直前で安全停止しました "
                f"({order.stake_yen:,}円 / 自動決済は未実行)"
            )
            return

        final_amt_sel = str(self._sel("final_amount_input") or "")
        if final_amt_sel and page.locator(final_amt_sel).count() > 0:
            page.fill(final_amt_sel, str(order.stake_yen))
        page.click(str(self._sel("final_confirm_btn")))
        _save_bought_key(
            order.race_date,
            f"upset:{order.race_id}:{order.bet_type}:{order.combination}",
            history_dir,
        )
        print(f"  -> [EXECUTED] 穴馬ヒモ/抑え投票確定＆記録しました: {order.race_id} {order.combination}")

    def _place_win5(self, page: Any, order: Win5PurchaseOrder, history_dir: Path) -> None:
        """WIN5（5レース各馬番選択）の入力および最終確認停止/確定フック。"""
        print(
            f"[WIN5] {order.target_date} プリセット={order.preset_label} "
            f"| {order.points}点 {order.budget_yen:,}円 | 選択={order.selections}"
        )
        self._save_screenshot(page, f"pre_confirm_win5_{order.target_date}_{order.preset_key}")
        if self.dry_run:
            print(
                f"  -> [DRY_RUN 停止] WIN5購入確定ボタンの直前で安全停止しました "
                f"(合計 {order.budget_yen:,}円 / 自動決済は未実行)"
            )
            return

        final_amt_sel = str(self._sel("final_amount_input") or "")
        if final_amt_sel and page.locator(final_amt_sel).count() > 0:
            page.fill(final_amt_sel, str(order.budget_yen))
        page.click(str(self._sel("final_confirm_btn")))
        _save_bought_key(order.target_date, f"win5:{order.target_date}:{order.preset_key}", history_dir)
        print(f"  -> [EXECUTED] WIN5投票確定＆重複防止履歴へ記録しました: {order.target_date}")


# ==============================================================================
# CLI エントリーポイント
# ==============================================================================
def print_plan_summary(plan: ExecutionPlan) -> None:
    mode_tag = "DRY_RUN（確定直前停止・安全モード）" if plan.dry_run else "LIVE EXECUTE（自動決済有効）"
    buy_mode_jp = {
        "primary": "実戦主力（★EV厳選ワイド ＋ 3連複7頭12点F）",
        "main_only": "補助枠のみ（ワイド◎軸流し死に票カット ＋ 3連複）",
        "ev_only": "EV厳選のみ（通常定量EV厳選・ワイド）",
        "both": "全枠統合（補助枠＋EV厳選ワイド・重複組番は自動除外）",
    }.get(plan.buy_mode, plan.buy_mode)
    s3_jp = {
        "box5": "5頭BOX（L4 MC選出・10点）",
        "form12": "7頭12点フォーメーション（主力推奨）",
        "both": "5頭BOX＋7頭12点F",
    }.get(plan.sanrenpuku_type, plan.sanrenpuku_type)
    print("=" * 78)
    print(f"ジェミ予想3 専用 即PAT購入プラン | {mode_tag}")
    print(f"対象日: {plan.target_date} | モード: {plan.mode} | 購入モード: {buy_mode_jp}")
    print(f"3連複方式: {s3_jp} | 合計予定額: {plan.total_budget_yen:,}円")
    print("=" * 78)

    wide_orders = [o for o in plan.race_orders if o.bet_type == "wide_nagashi_3"]
    box5_orders = [o for o in plan.race_orders if o.bet_type == "sanrenpuku_box_5"]
    form12_orders = [o for o in plan.race_orders if o.bet_type == "sanrenpuku_form_12"]
    ev_wide_orders = [o for o in plan.race_orders if o.bet_type == "quant_wide"]

    if wide_orders:
        w_sum = sum(o.total_yen for o in wide_orders)
        print(
            f"\n[補助① ワイド ◎軸流し（死に票カット1〜3点・EV傾斜 / EV≧1.20）: "
            f"{len(wide_orders)}レース / 合計 {w_sum:,}円]"
        )
        for o in wide_orders:
            if o.ticket_stakes and len(set(o.ticket_stakes.values())) > 1:
                combos = ", ".join(f"{c}:{o.ticket_stakes[c]}円" for c in o.combinations)
            else:
                combos = ", ".join(o.combinations) if o.combinations else str(o.partner_horse_nums)
            print(
                f"  - {o.venue}{o.race_no:2d}R ({o.start_time or '--:--'}) {o.race_name:<16s} "
                f"| Rank {o.rank} | EV {o.expected_ev:5.2f} "
                f"| ◎{o.axis_horse_num}→{o.partner_horse_nums} ({combos}) -> {o.total_yen:,}円"
            )

    if box5_orders:
        b_sum = sum(o.total_yen for o in box5_orders)
        print(
            f"\n[補助② 3連複 5頭BOX（L4 MC選出・100円×10点＝1,000円 / EV≧1.10）: "
            f"{len(box5_orders)}レース / 合計 {b_sum:,}円]"
        )
        for o in box5_orders:
            print(
                f"  - {o.venue}{o.race_no:2d}R ({o.start_time or '--:--'}) {o.race_name:<16s} "
                f"| Rank {o.rank} | EV {o.expected_ev:5.2f} "
                f"| BOX5 {o.box_numbers} -> {o.total_yen:,}円"
            )

    if form12_orders:
        f_sum = sum(o.total_yen for o in form12_orders)
        print(
            f"\n[【主力②】3連複 7頭12点フォーメーション（100円×12点＝1,200円 / EV≧1.15）: "
            f"{len(form12_orders)}レース / 合計 {f_sum:,}円]"
        )
        for o in form12_orders:
            col_txt = (
                f"◎{o.formation_cols[0]} / 2列目{o.formation_cols[1]} / 3列目{o.formation_cols[2]}"
                if len(o.formation_cols) == 3
                else str(o.box_numbers)
            )
            print(
                f"  - {o.venue}{o.race_no:2d}R ({o.start_time or '--:--'}) {o.race_name:<16s} "
                f"| Rank {o.rank} | EV {o.expected_ev:5.2f} "
                f"| {col_txt} -> {o.total_yen:,}円"
            )

    if ev_wide_orders:
        ew_sum = sum(o.total_yen for o in ev_wide_orders)
        print(f"\n[【主力①】★通常定量EV厳選（ワイド / EV≧1.20）: {len(ev_wide_orders)}レース / 合計 {ew_sum:,}円]")
        for o in ev_wide_orders:
            combo_desc = ", ".join(
                f"{c}:{o.ticket_stakes.get(c, o.unit_yen)}円" for c in o.combinations
            )
            print(
                f"  - {o.venue}{o.race_no:2d}R ({o.start_time or '--:--'}) {o.race_name:<16s} "
                f"| Rank {o.rank} | EV {o.expected_ev:5.2f} "
                f"| {combo_desc} -> {o.total_yen:,}円"
            )

    if not plan.race_orders and not plan.upset_orders and plan.win5_order is None:
        print("\n[INFO] 選択モードの購入対象（BUY）は 0件 です。")

    if plan.upset_orders:
        upset_total = sum(u.stake_yen for u in plan.upset_orders)
        print(f"\n[展開逆転穴馬 ヒモ・抑え買い目: {len(plan.upset_orders)}点 / 合計 {upset_total:,}円]")
        for u in plan.upset_orders:
            bt_jp = "ワイド抑え" if u.bet_type == "wide" else "3連複ヒモ"
            b_txt = "・".join(u.badges) if u.badges else "展開逆転穴"
            print(
                f"  - {u.venue}{u.race_no:2d}R ({u.start_time or '--:--'}) {bt_jp} {u.combination:<10s} "
                f"| EV {u.ev:5.2f} | {u.stake_yen:3d}円 | [{b_txt}] 穴:#{u.upset_horse_num} {u.upset_horse_name}"
            )
            if u.reason:
                print(f"      根拠: {u.reason}")
    if plan.win5_order:
        w = plan.win5_order
        counts_str = " × ".join(str(len(s)) for s in w.selections)
        print(f"\n[WIN5 対象: {w.target_date} / {w.preset_label} | 配分: {counts_str}]")
        for idx, (leg, sel) in enumerate(zip(w.legs, w.selections), start=1):
            st = leg.get("start_time", "")
            print(f"  - Leg {idx}: {leg['venue']}{leg['race_no']}R {leg['race_name']} ({st}) -> 馬番 {sel}")
        print(f"  合計: {w.points}点 / {w.budget_yen:,}円（推定的中率 {w.est_hit_prob * 100:.2f}%）")

    if plan.skipped_reasons:
        print(f"\n[SKIP / 除外ログ: {len(plan.skipped_reasons)}件（先頭8件表示）]")
        for s in plan.skipped_reasons[:8]:
            print(f"  * {s}")
    print("=" * 78)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ジェミ予想3専用 即PAT自動購入スクリプト（デフォルト DRY_RUN=True）")
    parser.add_argument("--mode", choices=["races", "win5", "both"], default="races", help="購入対象モード")
    parser.add_argument(
        "--buy-mode",
        choices=["primary", "main_only", "ev_only", "both"],
        default=DEFAULT_BUY_MODE,
        help=(
            "通常レース購入モード "
            "(primary: 実戦主力EV厳選ワイド+7頭12点F[推奨] / main_only: 補助枠のみ / "
            "ev_only: EV厳選ワイドのみ / both: 補助枠+EV厳選ワイド)"
        ),
    )
    parser.add_argument(
        "--sanrenpuku-type",
        choices=["box5", "form12", "both"],
        default=DEFAULT_SANRENPUKU_TYPE,
        help="3連複の方式 (form12: 主力7頭12点F[推奨] / box5: 5頭BOX10点[L4 MC] / both: 両方)",
    )
    parser.add_argument("--date", default=None, help="対象開催日 YYYY-MM-DD（未指定時はJSONの最新race_date）")
    parser.add_argument(
        "--bet-filter",
        choices=["all", "wide", "box5", "form12", "ev_wide"],
        default="all",
        help=(
            "通常レース購入対象の絞り込み"
            "（all / wide / box5 / form12 / ev_wide）"
        ),
    )
    parser.add_argument(
        "--predictions-source", default=str(DEFAULT_PREDICTIONS_PATH), help="predictions.json のパスまたはURL"
    )
    parser.add_argument("--win5-source", default=str(DEFAULT_WIN5_PATH), help="win5.json のパスまたはURL")
    parser.add_argument(
        "--win5-preset",
        "--preset",
        dest="win5_preset",
        default="middle",
        help=(
            "WIN5プリセットキー "
            "(ultra_light / light / entry / middle / standard / semi_high / high。"
            "旧キー compact / aggressive も互換対応。デフォルト: middle)"
        ),
    )
    parser.add_argument(
        "--win5-max-points",
        type=int,
        default=None,
        help="WIN5の任意上限点数（1〜96点）。指定時はプリセットより優先して大域最適化フォーメーションを算出",
    )
    parser.add_argument("--min-rank", choices=["S", "A", "B", "C"], default=None, help="最低購入ランクフィルタ")
    parser.add_argument(
        "--include-upset-bets",
        action="store_true",
        help="研究・参考枠へ降格済みの展開逆転穴（upset_bets）を明示的に含める",
    )
    parser.add_argument(
        "--no-upset-bets",
        action="store_true",
        help="（互換フラグ）展開逆転穴馬のヒモ・抑え買い目を読み込まない（現在はデフォルトで除外）",
    )
    parser.add_argument(
        "--upset-min-ev",
        type=float,
        default=1.50,
        help="展開逆転穴馬ヒモ・抑え買い目の最低EV閾値（デフォルト: 1.50）",
    )
    parser.add_argument(
        "--selectors-file",
        default=str(DEFAULT_SELECTORS_PATH),
        help="即PAT外部DOMセレクタJSONファイルパス（デフォルト: config/sokupat_selectors.json）",
    )
    parser.add_argument(
        "--screenshot-dir",
        default=str(DEFAULT_SCREENSHOT_DIR),
        help="確認用スクリーンショット保存先フォルダ（デフォルト: logs/screenshots）",
    )
    parser.add_argument("--no-notify", action="store_true", help="Discord / LINE 通知を無効化する")
    parser.add_argument("--ignore-post-time", action="store_true", help="発走時刻チェックを無視（事前テスト確認用）")
    parser.add_argument("--simulate-only", action="store_true", help="ブラウザを起動せず注文計画・金額検算のみ出力")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="DRY_RUN=False と併用時のみ自動決済まで実行（安全二重ロック）",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv_file()
    args = parse_args(argv)
    effective_dry_run = True if (DRY_RUN or not args.execute) else False
    enable_notify = not args.no_notify

    try:
        race_orders: list[RacePurchaseOrder] = []
        upset_orders: list[UpsetTicketOrder] = []
        win5_order: Optional[Win5PurchaseOrder] = None
        skipped: list[str] = []
        target_date = args.date or ""

        if args.mode in ("races", "both"):
            preds = load_json_source(args.predictions_source)
            target_date, race_orders, sk = build_race_orders(
                predictions_payload=preds,
                target_date=args.date,
                min_rank=args.min_rank,
                bet_filter=args.bet_filter,
                buy_mode=args.buy_mode,
                sanrenpuku_type=args.sanrenpuku_type,
                check_post_time=not args.ignore_post_time,
            )
            skipped.extend(sk)
            # S-2: upset_overlay は研究・参考枠へ降格のためデフォルト除外（--include-upset-bets 明示時のみ有効）
            if (
                args.include_upset_bets
                and not args.no_upset_bets
                and args.buy_mode != "ev_only"
                and args.bet_filter != "ev_wide"
            ):
                _, upset_orders, sk_u = build_upset_orders(
                    predictions_payload=preds,
                    target_date=target_date,
                    min_ev=args.upset_min_ev,
                    check_post_time=not args.ignore_post_time,
                )
                skipped.extend(sk_u)

        if args.mode in ("win5", "both"):
            w5 = load_json_source(args.win5_source)
            w5_date, win5_order, sk_w5 = build_win5_order(
                win5_payload=w5,
                preset_key=args.win5_preset,
                max_points=args.win5_max_points,
                target_date=args.date,
            )
            if not target_date:
                target_date = w5_date
            skipped.extend(sk_w5)

        plan = ExecutionPlan(
            mode=args.mode,
            dry_run=effective_dry_run,
            target_date=target_date,
            buy_mode=args.buy_mode,
            sanrenpuku_type=args.sanrenpuku_type,
            race_orders=race_orders,
            upset_orders=upset_orders,
            win5_order=win5_order,
            skipped_reasons=skipped,
        )
        validate_daily_budget(plan)
        print_plan_summary(plan)

        total_orders = len(plan.race_orders) + len(plan.upset_orders) + (1 if plan.win5_order is not None else 0)
        if enable_notify and total_orders > 0 and not args.simulate_only:
            order_lines = [
                f"- {o.venue}{o.race_no}R {o.bet_type} ({o.total_yen:,}円)" for o in plan.race_orders
            ] + [
                f"- {u.venue}{u.race_no}R upset {u.combination} ({u.stake_yen:,}円)" for u in plan.upset_orders
            ]
            if plan.win5_order is not None:
                order_lines.append(
                    f"- WIN5 {plan.win5_order.preset_label} ({plan.win5_order.budget_yen:,}円)"
                )
            _send_notify_event(
                "buy_detected",
                target_date=target_date,
                orders_summary=order_lines,
                total_budget_yen=plan.total_budget_yen,
                dry_run=effective_dry_run,
            )

        if args.simulate_only:
            print("[SIMULATE_ONLY] ブラウザ非起動の検算チェックが正常完了しました。")
            return 0

        selectors = load_sokupat_selectors(Path(args.selectors_file))
        creds = load_credentials_from_env()
        executor = SokuPatExecutor(
            credentials=creds,
            dry_run=effective_dry_run,
            headless=HEADLESS_BROWSER,
            selectors=selectors,
            screenshot_dir=Path(args.screenshot_dir),
        )
        executor.execute_plan(plan)
        if enable_notify:
            _send_notify_event(
                "completed",
                target_date=target_date,
                total_budget_yen=plan.total_budget_yen,
                order_count=total_orders,
                screenshot_count=len(executor.saved_screenshots),
                dry_run=effective_dry_run,
            )
        return 0
    except SafetyAbortError as err:
        if enable_notify:
            _send_notify_event("error", title="安全停止", error_detail=str(err))
        raise
    except Exception as err:
        if enable_notify:
            _send_notify_event("error", title="実行エラー", error_detail=str(err))
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SafetyAbortError as err:
        print(f"[ABORT] {err}", file=sys.stderr)
        raise SystemExit(2)
