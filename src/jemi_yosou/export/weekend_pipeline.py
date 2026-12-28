"""週末ワンコマンド運用パイプライン＆発走前最新オッズ再取得・EV即時最新化エンジン。

主な機能：
1. `run_weekend_prediction`:
   - 土日（1日または複数開催日）の出馬表・過去5走・最新オッズを SQLite/netkeiba から取得
   - 対象開催日（min_date）より厳密に前（`< target_date`）の確定データのみで学習した
     Layer 3 モデル＋キャリブレータ＋Layer 4 経験バイアス＆1,000回MC試走を実行（未来リーク0）
   - Phase 4 バックテスト実証済み戦略（L3基礎3着内上位5頭 × L4 MC 同時EV判定＋ワイドEV＋3連複F EV）
     により `docs/predictions.json` と `docs/win5.json` を完全互換フォーマットで出力
   - 直前オッズ再取得リフレッシュを数秒で完了させるため、1,000回MC試走スナップショットをローカルキャッシュ保存

2. `refresh_live_odds_and_recompute`:
   - 発走直前に `force_refresh=True` で最新オッズ（単勝・馬連・ワイド・3連複）のみを再取得し、
     保存済みMC試走確率 × 最新オッズから EV・rank・confidence・action(BUY/SKIP)・推奨買い目・WIN5を即時更新する
"""

from __future__ import annotations

import copy
import json
import logging
import pickle
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from jemi_yosou.backtest.phase3_ablation import prepare_layer4_input_frame
from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.json_exporter import (
    compute_rank_and_confidence,
    export_compatible_json,
    utc_now_iso,
)
from jemi_yosou.features.layer1_intrinsic import OrthogonalFeatureBuilder
from jemi_yosou.features.layer2_visual import VisualFeatureStore
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.models.lgbm_trainer import Layer3Trainer
from jemi_yosou.scraper.cache_store import HttpCacheStore
from jemi_yosou.scraper.collector import NetkeibaCollector
from jemi_yosou.simulation.course_history import (
    CoursePaceHistoryAnalyzer,
    CoursePacePattern,
    HorseReversalEvidence,
    HorseReversalEvidenceExtractor,
)
from jemi_yosou.simulation.monte_carlo import (
    Layer4MonteCarloSimulator,
    MonteCarloParams,
    RaceSimulationResult,
    calibrate_mc_params_on_validation,
)
from jemi_yosou.simulation.pace_model import Layer4PositionExtractor
from jemi_yosou.simulation.track_profiles import EmpiricalTrackBiasTable
from jemi_yosou.strategy.bet_optimizer import (
    StrategyConfigParams,
    build_pair_ev_decision,
    build_sanrenpuku_box5_decision,
    build_sanrenpuku_form12_decision,
    build_sanrenpuku_formation_ev_decision,
    build_tansho_ev_decision,
    build_wide_nagashi3_decision,
    evaluate_wide_nagashi3_tickets,
    select_sanrenpuku_form12_groups,
)
from jemi_yosou.strategy.ev_calculator import evaluate_sanrenpuku_form12_ev
from jemi_yosou.strategy.upset_strategy import (
    build_upset_overlay_bets,
    extract_upset_candidates,
)
from jemi_yosou.strategy.win5_engine import (
    build_win5_payload,
    compute_market_fallback_win_probs,
)

logger = logging.getLogger(__name__)
JST = timezone(timedelta(hours=9))


def normalize_race_date(raw_date: str) -> str:
    """開催日文字列を 'YYYY-MM-DD' 形式へ厳密正規化する（'YYYYMMDD' や '/' 区切りにも対応）。"""
    s = str(raw_date or "").strip()
    if re.fullmatch(r"\d{8}", s):
        s = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    else:
        s = s.replace("/", "-")
    # ISO日付として実在することを検証
    date.fromisoformat(s)
    return s


def is_race_started_or_finished(
    race_date: str,
    start_time: Optional[str],
    is_finished: bool = False,
    now_jst: Optional[datetime] = None,
) -> tuple[bool, Optional[str]]:
    """対象レースが既に発走時刻を過ぎている（または確定済み・過去日）か判定する。

    True の場合、レース後の確定オッズによる「後出しBUY」や予想改ざんを防止するため、
    予想・オッズ・BUY判定の再計算および上書きを完全に禁止する。
    """
    if is_finished:
        return True, "確定済みレースのため予想ロック"

    now = (now_jst or datetime.now(JST)).astimezone(JST)
    norm_date = normalize_race_date(race_date)
    today_iso = now.date().isoformat()

    if norm_date < today_iso:
        return True, f"開催終了日({norm_date})のため予想ロック"

    if norm_date == today_iso:
        st = str(start_time or "").strip()
        m = re.match(r"^(\d{1,2}):(\d{2})$", st)
        if m:
            hh, mm = int(m.group(1)), int(m.group(2))
            y, mo, d = (int(x) for x in norm_date.split("-"))
            post_dt = datetime(y, mo, d, hh, mm, tzinfo=JST)
            if now >= post_dt:
                return True, f"発走時刻({hh:02d}:{mm:02d})経過済みのため予想ロック"
        elif (now.hour, now.minute) >= (16, 30):
            return True, "開催日全レース終了後のため予想ロック"

    return False, None


def _load_existing_output_docs(out_dir: Path) -> tuple[dict[str, dict[str, Any]], Optional[dict[str, Any]]]:
    """既存の docs/history/predictions_*.json および docs/predictions.json / win5.json を読み込む。

    発走前の有効予想（odds_status != 'LOCKED_POST_RACE'）を優先保持し、
    別開催日の更新や再実行によって発走前予想が消失・後出しSKIP化されるのを防ぐ。
    """
    existing_races: dict[str, dict[str, Any]] = {}
    existing_win5: Optional[dict[str, Any]] = None

    def _merge_pred_file(path: Path) -> None:
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("is_production_prediction", True) is False:
                return
            for r in payload.get("races", []):
                rid = str(r.get("race_id") or "")
                if not rid:
                    continue
                prev = existing_races.get(rid)
                prev_ok = prev is not None and str(prev.get("odds_status") or "") != "LOCKED_POST_RACE"
                new_ok = str(r.get("odds_status") or "") != "LOCKED_POST_RACE"
                if prev_ok and not new_ok:
                    continue
                existing_races[rid] = r
        except Exception as exc:
            logger.warning("既存予想ファイル %s の読み込みに失敗しました（スキップ）: %s", path.name, exc)

    history_dir = out_dir / "history"
    if history_dir.exists():
        for arch in sorted(history_dir.glob("predictions_*.json")):
            _merge_pred_file(arch)
    _merge_pred_file(out_dir / "predictions.json")

    win5_path = out_dir / "win5.json"
    if win5_path.exists():
        try:
            w5 = json.loads(win5_path.read_text(encoding="utf-8"))
            if w5.get("is_production_prediction", True) is not False:
                existing_win5 = w5
        except Exception as exc:
            logger.warning("既存 win5.json の読み込みに失敗しました（スキップ）: %s", exc)

    return existing_races, existing_win5


def _freeze_new_post_race_as_skip(race_obj: dict[str, Any], lock_reason: str) -> dict[str, Any]:
    """既存予想が存在しない発走済みレースが新規入力された場合、後出しBUYを100%禁止してSKIP固定する。"""
    locked = copy.deepcopy(race_obj)
    reason_msg = f"{lock_reason}（発走後の後出しBUY防止）"
    locked["action"] = "SKIP"
    locked["main_action"] = "SKIP"
    locked["skip_reason"] = reason_msg
    locked["odds_status"] = "LOCKED_POST_RACE"
    locked["is_locked_after_post"] = True
    locked["locked_reason"] = lock_reason
    locked["optimal_bets"] = []
    locked["upset_bets"] = []

    wn3 = dict(locked.get("wide_nagashi3_bet") or {})
    wn3["action"] = "SKIP"
    wn3["skip_reason"] = reason_msg
    wn3["expected_value"] = 0.0
    locked["wide_nagashi3_bet"] = wn3

    bl = dict(locked.get("baseline_bet") or {})
    bl["action"] = "SKIP"
    bl["skip_reason"] = reason_msg
    bl["expected_value"] = 0.0
    bl["tickets"] = []
    locked["baseline_bet"] = bl

    if locked.get("sanrenpuku_form12_bet"):
        f12 = dict(locked["sanrenpuku_form12_bet"])
        f12["action"] = "SKIP"
        f12["skip_reason"] = reason_msg
        f12["expected_value"] = 0.0
        f12["tickets"] = []
        locked["sanrenpuku_form12_bet"] = f12
    return locked


@dataclass
class SimulationSnapshot:
    """直前オッズ更新だけで数秒再計算するための 1,000回MC試走キャッシュ。"""

    dates: list[str]
    created_at: str
    race_meta: dict[str, dict[str, Any]]
    l3_probs_by_race: dict[str, dict[int, tuple[float, float]]]  # horse_num -> (l3_win, l3_place)
    horse_info_by_race: dict[str, dict[int, dict[str, Any]]]
    sim_results: dict[str, RaceSimulationResult]
    visual_notes_by_race: dict[str, dict[int, dict[str, Any]]]
    course_patterns: dict[str, CoursePacePattern] = field(default_factory=dict)
    reversal_evidence_by_race: dict[str, dict[int, HorseReversalEvidence]] = field(default_factory=dict)
    l2_match_by_race: dict[str, dict[int, dict[str, Any]]] = field(default_factory=dict)
    obstacle_win5_race_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    all_win5_db_races_by_date: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    l3_bundle_path: Optional[str] = None
    mc_params: Optional[dict[str, Any]] = None
    bias_table: Optional[EmpiricalTrackBiasTable] = None
    raceday_reinfer_meta: dict[str, dict[str, Any]] = field(default_factory=dict)


OBSTACLE_SKIP_REASON = "障害レース（平地AIモデル対象外・通常買い目SKIP／WIN5のみオッズ基準フォールバック適用）"
OBSTACLE_FALLBACK_LABEL = "障害戦・オッズ基準フォールバック"
_SCRATCH_STATUS_TOKENS = ("取消", "除外", "中止", "SCRATCH", "CANCEL", "EXCLUD")


def _build_obstacle_win5_race_object(
    meta: dict[str, Any],
    hinfo_map: dict[int, dict[str, Any]],
    tansho_odds: dict[str, float],
    now_iso: str,
    locked: bool = False,
    lock_reason: Optional[str] = None,
    allow_post_race_overwrite: bool = False,
) -> dict[str, Any]:
    """障害戦WIN5対象レース用の市場勝率フォールバック予測オブジェクトを生成する（通常馬券は強制SKIP）。"""
    rid = str(meta["race_id"])
    r_date_norm = normalize_race_date(str(meta["race_date"]))
    r_start_time = str(meta.get("start_time") or "")

    active_horse_nums: list[int] = []
    merged_odds: dict[int, float] = {}
    for hn in sorted(int(k) for k in hinfo_map.keys()):
        hi = hinfo_map[hn]
        f_status = str(hi.get("finish_status") or "").strip().upper()
        if f_status and any(tok in f_status for tok in _SCRATCH_STATUS_TOKENS):
            continue
        active_horse_nums.append(hn)
        raw_o = tansho_odds.get(str(hn))
        if raw_o is None:
            raw_o = hi.get("win_odds") or hi.get("tansho_odds") or 0.0
        try:
            merged_odds[hn] = float(raw_o or 0.0)
        except (TypeError, ValueError):
            merged_odds[hn] = 0.0

    win_probs = compute_market_fallback_win_probs(active_horse_nums, merged_odds)
    has_any_odds = any(merged_odds.get(hn, 0.0) > 1.0 for hn in active_horse_nums)

    horses_json: list[dict[str, Any]] = []
    for hn in active_horse_nums:
        hi = hinfo_map[hn]
        wp = float(win_probs.get(hn, 0.0))
        pp = min(wp * 2.5, 0.95)
        w_odds = float(merged_odds.get(hn, 0.0))
        horses_json.append(
            {
                "frame_num": hi.get("frame_num"),
                "horse_num": hn,
                "horse_id": str(hi.get("horse_id") or ""),
                "horse_name": str(hi.get("horse_name") or ""),
                "sex_age": f"{hi.get('sex') or ''}{hi.get('age') or ''}",
                "weight_carried": hi.get("weight_carried"),
                "jockey_name": hi.get("jockey_name") or "",
                "trainer_name": hi.get("trainer_name") or "",
                "horse_weight": hi.get("horse_weight"),
                "weight_diff": hi.get("weight_diff"),
                "l3_base_win_prob": round(wp, 5),
                "l3_base_place_prob": round(pp, 5),
                "l4_final_win_prob": round(wp, 5),
                "l4_final_place_prob": round(pp, 5),
                "win_odds": round(w_odds, 1) if w_odds > 0 else 0.0,
                "win_ev": round(wp * w_odds, 4) if w_odds > 0 else 0.0,
                "running_style": "",
                "early_speed_index": 0.0,
                "traffic_risk": 0.0,
                "draw_bias": 0.0,
                "in_box5": False,
                "upset_flag": False,
                "upset_badges": [],
                "upset_reasons": [],
                "visual_note_decay": {"active": False, "weight": 0.0, "summary": None},
            }
        )

    is_locked_flag = bool(locked and not allow_post_race_overwrite)
    odds_status = (
        "LOCKED_POST_RACE" if is_locked_flag else ("AVAILABLE" if has_any_odds else "PENDING_ODDS")
    )
    skip_msg = OBSTACLE_SKIP_REASON
    return {
        "race_date": r_date_norm,
        "race_no": int(meta["race_num"]),
        "venue": str(meta["venue_name"]),
        "race_name": str(meta["race_name"]),
        "start_time": r_start_time,
        "rank": "C",
        "confidence": 5.0,
        "action": "SKIP",
        "box_numbers": [],
        "main_action": "SKIP",
        "odds_status": odds_status,
        "is_locked_after_post": is_locked_flag,
        "locked_reason": lock_reason if is_locked_flag else None,
        "race_odds_updated_at": now_iso if has_any_odds else None,
        "prob_source": "market_fallback_obstacle",
        "prob_source_label": OBSTACLE_FALLBACK_LABEL,
        "wide_nagashi3_bet": {
            "type": "wide_nagashi_3",
            "label": "ワイド ◎軸流し3点（障害戦対象外）",
            "action": "SKIP",
            "points": 0,
            "cost_yen": 0,
            "expected_value": 0.0,
            "hit_prob": 0.0,
            "skip_reason": skip_msg,
            "tickets": [],
        },
        "race_id": rid,
        "race_num": int(meta["race_num"]),
        "venue_code": str(meta.get("venue_code") or ""),
        "surface": "obstacle",
        "distance": meta.get("distance"),
        "grade_class": str(meta.get("grade_class") or ""),
        "track_condition": meta.get("track_condition"),
        "field_size": len(active_horse_nums),
        "is_win5_leg": True,
        "skip_reason": skip_msg,
        "baseline_bet": {
            "type": "sanrenpuku_box_5",
            "action": "SKIP",
            "cost_yen": 0,
            "expected_value": 0.0,
            "hit_prob": 0.0,
            "skip_reason": skip_msg,
            "tickets": [],
        },
        "sanrenpuku_form12_bet": {
            "type": "sanrenpuku_form_12",
            "label": "3連複 7頭12点フォーメーション（障害戦対象外）",
            "action": "SKIP",
            "col1": [],
            "col2": [],
            "col3": [],
            "col1_names": [],
            "col2_names": [],
            "col3_names": [],
            "points": 0,
            "unit_yen": 100,
            "cost_yen": 0,
            "expected_value": 0.0,
            "hit_prob": 0.0,
            "skip_reason": skip_msg,
            "tickets": [],
        },
        "optimal_bets": [],
        "simulation_summary": {},
        "course_pace_history": {},
        "upset_candidates": [],
        "upset_bets": [],
        "horses": horses_json,
    }


def _compute_missing_win5_legs(
    win5_date: str,
    win5_races: list[dict[str, Any]],
    all_win5_db_races_by_date: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """DB上の本来のWIN5対象レースと予測済みWIN5レースを比較し、欠落レース一覧と理由を返す。"""
    if not win5_date:
        return []
    present_ids = {str(r.get("race_id") or "") for r in win5_races}
    db_legs = all_win5_db_races_by_date.get(win5_date, [])
    missing: list[dict[str, Any]] = []
    for m in db_legs:
        m_rid = str(m.get("race_id") or "")
        if not m_rid or m_rid in present_ids:
            continue
        status_txt = str(m.get("race_status") or "").upper()
        surface = str(m.get("surface") or "")
        if status_txt == "CANCELED":
            reason = "競走中止・取消のため除外"
        elif surface == "obstacle":
            reason = "障害レース（平地AIモデル対象外）"
        else:
            reason = "予測データ未生成のため欠落"
        missing.append(
            {
                "race_id": m_rid,
                "race_date": win5_date,
                "race_no": int(m.get("race_num") or 0),
                "venue": str(m.get("venue_name") or ""),
                "race_name": str(m.get("race_name") or ""),
                "surface": surface,
                "reason": reason,
            }
        )
    return missing


def _backfill_start_time_from_http_cache(repo: DatabaseRepository, race_ids: list[str]) -> dict[str, str]:
    """races.start_time が未格納のキャッシュ済みレースから、ネットワーク送信ゼロで発走時刻を復元する。"""
    cache = HttpCacheStore(repo)
    found: dict[str, str] = {}
    for rid in race_ids:
        for url in (
            f"https://race.netkeiba.com/race/shutuba.html?race_id={rid}",
            f"https://race.netkeiba.com/race/result.html?race_id={rid}",
        ):
            cached = cache.get(url, ttl_seconds=None)
            if cached is None:
                continue
            html = cached.decode_text()
            m = re.search(r"(\d{1,2}:\d{2})\s*発走", html)
            if m:
                found[rid] = m.group(1)
                with repo.transaction() as conn:
                    conn.execute("UPDATE races SET start_time = ? WHERE race_id = ?;", (found[rid], rid))
                break
    return found


def _load_latest_odds_for_races(
    repo: DatabaseRepository,
    race_ids: list[str],
) -> dict[str, dict[str, dict[str, float]]]:
    """指定レース群の最新オッズ（単勝・馬連・ワイド・3連複）をSQLiteから取得する。"""
    if not race_ids:
        return {}
    placeholders = ",".join("?" for _ in race_ids)
    odds_map: dict[str, dict[str, dict[str, float]]] = {}

    with repo.connect() as conn:
        # まず odds_snapshots の最新スナップショット（直前更新分が優先）を読む
        for r in conn.execute(
            f"""
            SELECT race_id, bet_type, combination, odds
            FROM odds_snapshots
            WHERE race_id IN ({placeholders})
            ORDER BY fetched_at DESC, id DESC;
            """,
            race_ids,
        ).fetchall():
            bt_dict = odds_map.setdefault(r["race_id"], {}).setdefault(r["bet_type"], {})
            combo = str(r["combination"])
            if combo not in bt_dict:
                bt_dict[combo] = float(r["odds"])

        # 単勝オッズが odds_snapshots にない場合は race_entries.win_odds で補完
        for r in conn.execute(
            f"""
            SELECT race_id, horse_num, win_odds
            FROM race_entries
            WHERE race_id IN ({placeholders}) AND win_odds IS NOT NULL;
            """,
            race_ids,
        ).fetchall():
            t_dict = odds_map.setdefault(r["race_id"], {}).setdefault("tansho", {})
            key = str(int(r["horse_num"]))
            if key not in t_dict:
                t_dict[key] = float(r["win_odds"])

    return odds_map


def _compose_outputs_from_snapshot(
    snapshot: SimulationSnapshot,
    odds_map: dict[str, dict[str, dict[str, float]]],
    box_ev_threshold: float = 1.10,
    form12_ev_threshold: float = 1.15,
    wide_nagashi3_ev_threshold: float = 1.20,
    wide_nagashi3_unit_yen: int = 300,
    wide_ev_threshold: float = 1.20,
    formation_ev_threshold: float = 1.60,
    tansho_ev_threshold: float = 1.30,
    upset_ev_threshold: float = 1.50,
    existing_races_by_id: Optional[dict[str, dict[str, Any]]] = None,
    existing_win5_doc: Optional[dict[str, Any]] = None,
    now_jst: Optional[datetime] = None,
    allow_post_race_overwrite: bool = False,
    min_runners: int = 8,
    model_version: str = "3.2.0",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """MC試走スナップショットと最新オッズから互換 predictions.json / win5.json ペイロードを組み立てる。"""
    races_out: list[dict[str, Any]] = []
    win5_by_date: dict[str, list[dict[str, Any]]] = {}
    existing_map = existing_races_by_id or {}
    now_ref = (now_jst or datetime.now(JST)).astimezone(JST)
    now_iso = utc_now_iso()

    course_patterns_map: dict[str, CoursePacePattern] = getattr(snapshot, "course_patterns", {}) or {}
    evidence_by_race: dict[str, dict[int, HorseReversalEvidence]] = (
        getattr(snapshot, "reversal_evidence_by_race", {}) or {}
    )
    l2_match_by_race: dict[str, dict[int, dict[str, Any]]] = getattr(snapshot, "l2_match_by_race", {}) or {}

    ordered_rids = sorted(
        snapshot.sim_results.keys(),
        key=lambda rid: (
            str(snapshot.race_meta[rid]["race_date"]),
            str(snapshot.race_meta[rid].get("venue_code", "")),
            int(snapshot.race_meta[rid]["race_num"]),
        ),
    )

    for rid in ordered_rids:
        meta = snapshot.race_meta[rid]
        r_date_norm = normalize_race_date(str(meta["race_date"]))
        r_start_time = str(meta.get("start_time") or "")
        is_fin_meta = bool(meta.get("is_finished", 0))

        locked, lock_reason = is_race_started_or_finished(
            race_date=r_date_norm,
            start_time=r_start_time,
            is_finished=is_fin_meta,
            now_jst=now_ref,
        )

        # 【最重要ロック】すでに発走時刻を過ぎたレース／確定済みレースは、
        # 既存の predictions.json に発走前予想が存在すれば1項目も再計算せずそのまま凍結保持する。
        if locked and not allow_post_race_overwrite and rid in existing_map:
            frozen = copy.deepcopy(existing_map[rid])
            frozen["race_date"] = normalize_race_date(str(frozen.get("race_date") or r_date_norm))
            frozen["is_locked_after_post"] = True
            frozen["locked_reason"] = frozen.get("locked_reason") or lock_reason
            if not frozen.get("odds_status"):
                frozen["odds_status"] = "LOCKED_POST_RACE"
            races_out.append(frozen)
            if frozen.get("is_win5_leg"):
                win5_by_date.setdefault(str(frozen["race_date"]), []).append(frozen)
            continue

        sim = snapshot.sim_results[rid]
        l3_map = snapshot.l3_probs_by_race.get(rid, {})
        hinfo_map = snapshot.horse_info_by_race.get(rid, {})
        vis_map = snapshot.visual_notes_by_race.get(rid, {})
        r_odds = odds_map.get(rid, {})

        tansho_odds = r_odds.get("tansho", {})
        umaren_odds = r_odds.get("umaren", {})
        wide_odds = r_odds.get("wide", {})
        sanrenpuku_odds = r_odds.get("sanrenpuku", {})

        # ==================================================================
        # 実戦ポートフォリオ構成（S-2再編）：
        #   【主力①】通常定量EV厳選（ワイド：EV≧1.20）
        #   【主力②】3連複 7頭12点フォーメーション（L3基礎上位7頭 × L4 MC EV≧1.15 / 1,200円）
        #   【補助①】ワイド ◎軸流し（死に票カット EV≧1.10・1〜3点可変・ハーフケリー傾斜配分）
        #   【補助②】3連複 5頭BOX（L4 MC選出 × L4 MC 同時EV≧1.10 / 100円×10点＝1,000円）
        # ==================================================================
        l3_place_override = {hn: vals[1] for hn, vals in l3_map.items()}
        dec_wn3 = build_wide_nagashi3_decision(
            sim=sim,
            wide_odds=wide_odds,
            ev_threshold=wide_nagashi3_ev_threshold,
            unit_yen=wide_nagashi3_unit_yen,
            min_runners=min_runners,
            place_probs_override=l3_place_override if l3_place_override else None,
            strategy_name="wide_nagashi3_ev",
            min_ticket_ev=1.10,
            use_kelly_tilt=True,
        )
        axis_hn, partner_hns, preview_wn3_tickets, wn3_pev, wn3_hprob = evaluate_wide_nagashi3_tickets(
            sim=sim,
            wide_odds=wide_odds,
            unit_yen=wide_nagashi3_unit_yen,
            place_probs_override=l3_place_override if l3_place_override else None,
            avoid_torigami=False,
            min_ticket_ev=None,
            use_kelly_tilt=False,
        )
        axis_name = str((hinfo_map.get(axis_hn) or {}).get("horse_name") or "") if axis_hn is not None else ""
        partner_names = [str((hinfo_map.get(pn) or {}).get("horse_name") or "") for pn in partner_hns]

        # ② 3連複5頭BOX（L4 MC最終複勝上位5頭選出へ統一 × L4 MC同時EV判定）
        dec_box = build_sanrenpuku_box5_decision(
            sim=sim,
            sanrenpuku_odds=sanrenpuku_odds,
            ev_threshold=box_ev_threshold,
            min_runners=min_runners,
            place_probs_override=None,
            strategy_name="sanrenpuku_box5_ev",
        )
        # ②b 【主力②】3連複7頭12点フォーメーション（L3基礎複勝上位7頭・1位 / 2〜4位 / 2〜7位・1,200円）
        dec_form12 = build_sanrenpuku_form12_decision(
            sim=sim,
            sanrenpuku_odds=sanrenpuku_odds,
            ev_threshold=form12_ev_threshold,
            min_runners=min_runners,
            place_probs_override=l3_place_override if l3_place_override else None,
            strategy_name="sanrenpuku_form12_ev",
        )
        f12_col1, f12_col2, f12_col3 = select_sanrenpuku_form12_groups(
            sim=sim,
            place_probs_override=l3_place_override if l3_place_override else None,
        )
        preview_f12_tickets, f12_pev, f12_hprob = (
            evaluate_sanrenpuku_form12_ev(
                sim=sim,
                col1=f12_col1,
                col2=f12_col2,
                col3=f12_col3,
                sanrenpuku_odds=sanrenpuku_odds,
                unit_yen=100,
            )
            if f12_col1
            else ([], 0.0, 0.0)
        )
        # 補助EV厳選（ワイドEV・3連複F・単勝）
        dec_wide = build_pair_ev_decision(
            sim=sim,
            bet_type="wide",
            pair_odds=wide_odds,
            params=StrategyConfigParams(ev_threshold=wide_ev_threshold, min_runners=min_runners),
        )
        dec_form = build_sanrenpuku_formation_ev_decision(
            sim=sim,
            sanrenpuku_odds=sanrenpuku_odds,
            params=StrategyConfigParams(ev_threshold=formation_ev_threshold, min_runners=min_runners),
        )
        dec_tan = build_tansho_ev_decision(
            sim=sim,
            tansho_odds=tansho_odds,
            params=StrategyConfigParams(ev_threshold=tansho_ev_threshold, min_runners=min_runners),
        )

        # buy_sokupat_jemi2.py 互換のため action は3連複5頭BOX基準を維持しつつ、
        # 2本立て総合判定 main_action（ワイド◎軸流し3点 OR 3連複5頭BOX のいずれかがBUYならBUY）を併記
        action = dec_box.action
        main_action = "BUY" if (dec_wn3.action == "BUY" or dec_box.action == "BUY") else "SKIP"
        skip_reason = None if main_action == "BUY" else dec_box.skip_reason
        rank, confidence = compute_rank_and_confidence(
            box_ev=dec_box.expected_ev,
            box_hit_prob=max(dec_box.hit_prob, dec_wn3.hit_prob),
            best_wide_ev=max(dec_wn3.expected_ev, dec_wide.expected_ev),
            action=main_action,
        )

        optimal_bets: list[dict[str, Any]] = []
        for strat_key, d in (
            ("quant_wide", dec_wide),
            ("quant_formation", dec_form),
            ("quant_tansho", dec_tan),
        ):
            if d.action == "BUY":
                for t in d.tickets:
                    td = t.to_dict()
                    td["source_strategies"] = [strat_key]
                    td["is_quant_bet"] = True
                    td["is_upset_bet"] = False
                    optimal_bets.append(td)

        # 馬連参考もEV高値があれば追記
        dec_uma = build_pair_ev_decision(
            sim=sim,
            bet_type="umaren",
            pair_odds=umaren_odds,
            params=StrategyConfigParams(ev_threshold=1.60, min_runners=min_runners),
        )
        if dec_uma.action == "BUY":
            for t in dec_uma.tickets[:2]:
                td = t.to_dict()
                td["source_strategies"] = ["quant_umaren"]
                td["is_quant_bet"] = True
                td["is_upset_bet"] = False
                optimal_bets.append(td)

        # --- 過去同条件展開照合 ＋ 展開逆転穴馬抽出 ＋ ヒモ・抑え専用 EV 買い目生成 ---
        course_pattern = course_patterns_map.get(rid) or CoursePacePattern(
            venue_code=str(meta.get("venue_code") or ""),
            venue_name=str(meta.get("venue_name") or ""),
            surface=str(meta.get("surface") or "unknown"),
            distance=meta.get("distance"),
            track_condition=meta.get("track_condition"),
            sample_races=0,
            pattern_code="BALANCED",
            pattern_label="標準（過去同条件データなし）",
            front_top3_rate=0.50,
            closer_top3_rate=0.50,
            upset_closer_rate=0.15,
            attrition_index=0.50,
            summary_text="過去同条件サンプルなし（標準展開前提）",
        )
        upset_cands = extract_upset_candidates(
            sim=sim,
            course_pattern=course_pattern,
            horse_info_map=hinfo_map,
            tansho_odds=tansho_odds,
            evidence_by_hnum=evidence_by_race.get(rid, {}),
            l2_match_by_hnum=l2_match_by_race.get(rid, {}),
            max_candidates=2,
        )
        upset_overlay_bets = build_upset_overlay_bets(
            sim=sim,
            upset_candidates=upset_cands,
            box5_numbers=dec_box.box_numbers,
            wide_odds=wide_odds,
            sanrenpuku_odds=sanrenpuku_odds,
            ev_threshold=upset_ev_threshold,
        )
        upset_cand_by_hnum = {c.horse_num: c for c in upset_cands}
        upset_bets_dicts: list[dict[str, Any]] = []
        for b in upset_overlay_bets:
            bd = b.to_dict()
            bd["source_strategies"] = ["upset_overlay"]
            bd["is_quant_bet"] = False
            bd["is_upset_bet"] = True
            upset_bets_dicts.append(bd)

        # optimal_bets にも重複組番を除き穴馬ヒモ・抑え買い目を統合
        # （重複時は定量EVの stake_yen・is_quant_bet・source_strategies を絶対に上書き消失させない）
        opt_index_by_key = {(b["bet_type"], b["combination"]): i for i, b in enumerate(optimal_bets)}
        for ub in upset_bets_dicts:
            key = (ub["bet_type"], ub["combination"])
            if key in opt_index_by_key:
                existing = optimal_bets[opt_index_by_key[key]]
                srcs = list(existing.get("source_strategies") or [])
                if "upset_overlay" not in srcs:
                    srcs.append("upset_overlay")
                existing["source_strategies"] = srcs
                existing["is_quant_bet"] = True
                existing["is_upset_bet"] = True
                existing["role"] = ub["role"]
                existing["badges"] = ub["badges"]
                existing["reason"] = ub["reason"]
                existing["upset_stake_yen"] = ub["stake_yen"]
            else:
                optimal_bets.append(dict(ub))

        # 全頭出馬表データ構築
        horses_json: list[dict[str, Any]] = []
        for idx in range(len(sim.horse_nums)):
            hn = int(sim.horse_nums[idx])
            hi = hinfo_map.get(hn, {})
            l3_w, l3_p = l3_map.get(hn, (0.0, 0.0))
            l4_w = float(sim.final_win_probs[idx])
            l4_p = float(sim.final_place_probs[idx])
            w_odds = float(tansho_odds.get(str(hn), hi.get("win_odds") or 0.0))
            u_cand = upset_cand_by_hnum.get(hn)
            horses_json.append(
                {
                    "frame_num": hi.get("frame_num"),
                    "horse_num": hn,
                    "horse_id": str(sim.horse_ids[idx]),
                    "horse_name": str(hi.get("horse_name") or ""),
                    "sex_age": f"{hi.get('sex') or ''}{hi.get('age') or ''}",
                    "weight_carried": hi.get("weight_carried"),
                    "jockey_name": hi.get("jockey_name") or "",
                    "trainer_name": hi.get("trainer_name") or "",
                    "horse_weight": hi.get("horse_weight"),
                    "weight_diff": hi.get("weight_diff"),
                    "l3_base_win_prob": round(l3_w, 5),
                    "l3_base_place_prob": round(l3_p, 5),
                    "l4_final_win_prob": round(l4_w, 5),
                    "l4_final_place_prob": round(l4_p, 5),
                    "win_odds": round(w_odds, 1) if w_odds > 0 else 0.0,
                    "win_ev": round(l4_w * w_odds, 4) if w_odds > 0 else 0.0,
                    "running_style": sim.running_styles[idx],
                    "early_speed_index": round(float(sim.early_speed_indices[idx]), 4),
                    "traffic_risk": round(float(sim.traffic_risks[idx]), 4),
                    "draw_bias": round(float(sim.draw_biases[idx]), 4),
                    "in_box5": hn in dec_box.box_numbers,
                    "upset_flag": u_cand is not None,
                    "upset_badges": list(u_cand.badges) if u_cand else [],
                    "upset_reasons": list(u_cand.reasons) if u_cand else [],
                    "visual_note_decay": vis_map.get(hn, {"active": False, "weight": 0.0, "summary": None}),
                }
            )
        horses_json.sort(key=lambda x: x["horse_num"])

        active_wn3_tickets = dec_wn3.tickets or preview_wn3_tickets
        active_wn3_cost = (
            sum(t.stake_yen for t in active_wn3_tickets) if active_wn3_tickets else 0
        )
        dead_ticket_cut = bool(active_wn3_tickets) and len(active_wn3_tickets) < 3
        torigami_guarded = bool(active_wn3_tickets) and (
            len({t.stake_yen for t in active_wn3_tickets}) > 1 or len(active_wn3_tickets) != 3
        )
        wn3_label = (
            f"ワイド ◎軸流し（死に票カット/EV傾斜・{len(active_wn3_tickets)}点計{active_wn3_cost:,}円）"
            if torigami_guarded
            else f"ワイド ◎軸流し3点（EV傾斜配分・計{active_wn3_cost:,}円）"
        )
        wide_nagashi3_obj = {
            "type": "wide_nagashi_3",
            "label": wn3_label,
            "action": dec_wn3.action,
            "axis_horse_num": axis_hn,
            "axis_horse_name": axis_name,
            "partner_horse_nums": partner_hns,
            "partner_horse_names": partner_names,
            "points": len(active_wn3_tickets),
            "unit_yen": wide_nagashi3_unit_yen,
            "cost_yen": active_wn3_cost,
            "torigami_guarded": torigami_guarded,
            "dead_ticket_cut": dead_ticket_cut,
            "min_ticket_ev": 1.10,
            "allocation_mode": "half_kelly_ev_tilt",
            "expected_value": round(dec_wn3.expected_ev or wn3_pev, 4),
            "hit_prob": round(dec_wn3.hit_prob or wn3_hprob, 5),
            "ev_threshold": wide_nagashi3_ev_threshold,
            "skip_reason": dec_wn3.skip_reason,
            "tickets": [t.to_dict() for t in active_wn3_tickets],
        }

        # 実オッズ取得状況を明示分類（AVAILABLE / PARTIAL / PENDING_ODDS）
        # M-1厳格化と整合：全票のオッズが揃ったときのみ AVAILABLE
        has_all_wide_odds = bool(preview_wn3_tickets) and all(t.odds > 0.0 for t in preview_wn3_tickets)
        box5_combos = (
            {f"{a}-{b}-{c}" for a, b, c in combinations(sorted(dec_box.box_numbers), 3)}
            if len(dec_box.box_numbers) >= 3
            else set()
        )
        has_all_box5_odds = bool(box5_combos) and all(float(sanrenpuku_odds.get(c, 0.0)) > 0.0 for c in box5_combos)
        has_any_odds = (
            any(t.odds > 0.0 for t in preview_wn3_tickets)
            or any(float(sanrenpuku_odds.get(c, 0.0)) > 0.0 for c in box5_combos)
            or any(float(v) > 0.0 for v in tansho_odds.values())
        )
        if has_all_wide_odds and has_all_box5_odds:
            odds_status = "AVAILABLE"
        elif has_any_odds:
            odds_status = "PARTIAL"
        else:
            odds_status = "PENDING_ODDS"

        race_obj = {
            # --- buy_sokupat_jemi2.py 必須互換キー ---
            "race_date": r_date_norm,
            "race_no": int(meta["race_num"]),
            "venue": str(meta["venue_name"]),
            "race_name": str(meta["race_name"]),
            "start_time": r_start_time,
            "rank": rank,
            "confidence": confidence,
            "action": action,
            "box_numbers": dec_box.box_numbers,
            # --- 標準メイン2本立て判定＆ワイド◎軸流し3点（900円） ---
            "main_action": main_action,
            "odds_status": odds_status,
            "is_locked_after_post": False,
            "locked_reason": None,
            "race_odds_updated_at": now_iso if odds_status != "PENDING_ODDS" else None,
            "wide_nagashi3_bet": wide_nagashi3_obj,
            # --- 拡張フィールド ---
            "race_id": rid,
            "race_num": int(meta["race_num"]),
            "venue_code": str(meta.get("venue_code") or ""),
            "surface": str(meta.get("surface") or "unknown"),
            "distance": meta.get("distance"),
            "grade_class": str(meta.get("grade_class") or ""),
            "track_condition": meta.get("track_condition"),
            "field_size": int(len(sim.horse_nums)),
            "is_win5_leg": bool(meta.get("is_win5_leg", 0)),
            "skip_reason": skip_reason,
            "baseline_bet": {
                "type": "sanrenpuku_box_5",
                "action": dec_box.action,
                "cost_yen": 1000,
                "expected_value": round(dec_box.expected_ev, 4),
                "hit_prob": round(dec_box.hit_prob, 5),
                "ev_threshold": box_ev_threshold,
                "skip_reason": dec_box.skip_reason,
                "tickets": [t.to_dict() for t in dec_box.tickets],
            },
            "sanrenpuku_form12_bet": {
                "type": "sanrenpuku_form_12",
                "label": "3連複 7頭12点フォーメーション（1位 / 2〜4位 / 2〜7位・1,200円）",
                "action": dec_form12.action,
                "col1": f12_col1,
                "col2": f12_col2,
                "col3": f12_col3,
                "col1_names": [str((hinfo_map.get(n) or {}).get("horse_name") or "") for n in f12_col1],
                "col2_names": [str((hinfo_map.get(n) or {}).get("horse_name") or "") for n in f12_col2],
                "col3_names": [str((hinfo_map.get(n) or {}).get("horse_name") or "") for n in f12_col3],
                "points": len(dec_form12.tickets or preview_f12_tickets),
                "unit_yen": 100,
                "cost_yen": len(dec_form12.tickets or preview_f12_tickets) * 100,
                "expected_value": round(dec_form12.expected_ev or f12_pev, 4),
                "hit_prob": round(dec_form12.hit_prob or f12_hprob, 5),
                "ev_threshold": form12_ev_threshold,
                "skip_reason": dec_form12.skip_reason,
                "tickets": [t.to_dict() for t in (dec_form12.tickets or preview_f12_tickets)],
            },
            "optimal_bets": optimal_bets,
            "simulation_summary": sim.pace_summary,
            "course_pace_history": course_pattern.to_dict(),
            "upset_candidates": [c.to_dict() for c in upset_cands],
            "upset_bets": upset_bets_dicts,
            "horses": horses_json,
        }
        # 既存予想が存在しない発走済みレースが新規に入った場合も、後出しBUYを構造的に完全禁止する
        if locked and not allow_post_race_overwrite:
            race_obj = _freeze_new_post_race_as_skip(race_obj, lock_reason or "発走済みのため予想ロック")

        races_out.append(race_obj)
        if race_obj["is_win5_leg"]:
            win5_by_date.setdefault(race_obj["race_date"], []).append(race_obj)

    # 障害戦WIN5対象レースは平地AIモデルに通さず、市場勝率フォールバック（通常買い目は強制SKIP）として組み込む
    obstacle_meta_map: dict[str, dict[str, Any]] = getattr(snapshot, "obstacle_win5_race_meta", {}) or {}
    ordered_obstacle_rids = sorted(
        obstacle_meta_map.keys(),
        key=lambda rid: (
            str(obstacle_meta_map[rid]["race_date"]),
            str(obstacle_meta_map[rid].get("venue_code", "")),
            int(obstacle_meta_map[rid]["race_num"]),
        ),
    )
    for rid in ordered_obstacle_rids:
        meta = obstacle_meta_map[rid]
        r_date_norm = normalize_race_date(str(meta["race_date"]))
        r_start_time = str(meta.get("start_time") or "")
        is_fin_meta = bool(meta.get("is_finished", 0))
        locked, lock_reason = is_race_started_or_finished(
            race_date=r_date_norm,
            start_time=r_start_time,
            is_finished=is_fin_meta,
            now_jst=now_ref,
        )
        if locked and not allow_post_race_overwrite and rid in existing_map:
            frozen = copy.deepcopy(existing_map[rid])
            frozen["race_date"] = normalize_race_date(str(frozen.get("race_date") or r_date_norm))
            frozen["is_locked_after_post"] = True
            frozen["locked_reason"] = frozen.get("locked_reason") or lock_reason
            frozen["action"] = "SKIP"
            frozen["main_action"] = "SKIP"
            frozen["optimal_bets"] = []
            frozen["upset_bets"] = []
            races_out.append(frozen)
            if frozen.get("is_win5_leg"):
                win5_by_date.setdefault(str(frozen["race_date"]), []).append(frozen)
            continue

        obs_obj = _build_obstacle_win5_race_object(
            meta=meta,
            hinfo_map=snapshot.horse_info_by_race.get(rid, {}),
            tansho_odds=odds_map.get(rid, {}).get("tansho", {}),
            now_iso=now_iso,
            locked=locked,
            lock_reason=lock_reason,
            allow_post_race_overwrite=allow_post_race_overwrite,
        )
        races_out.append(obs_obj)
        if obs_obj["is_win5_leg"]:
            win5_by_date.setdefault(obs_obj["race_date"], []).append(obs_obj)

    # 既存 predictions.json / history に含まれる直近連続開催日（土日・3日間開催）は
    # 勝手に削除せず凍結保持する（3日以上前の過去週レースは画面上から自動除外しつつ history に永続保存）
    norm_snap_dates = sorted({normalize_race_date(d) for d in snapshot.dates})
    emitted_rids = {str(r["race_id"]) for r in races_out}
    if norm_snap_dates and existing_map and not allow_post_race_overwrite:
        min_d = date.fromisoformat(norm_snap_dates[0])
        max_d = date.fromisoformat(norm_snap_dates[-1])
        keep_from = (min_d - timedelta(days=2)).isoformat()
        keep_to = (max_d + timedelta(days=2)).isoformat()
        for ex_rid, ex_r in existing_map.items():
            if ex_rid in emitted_rids:
                continue
            try:
                ex_date = normalize_race_date(str(ex_r.get("race_date") or ""))
            except ValueError:
                continue
            if keep_from <= ex_date <= keep_to:
                preserved = copy.deepcopy(ex_r)
                preserved["race_date"] = ex_date
                ex_locked, ex_reason = is_race_started_or_finished(
                    race_date=ex_date,
                    start_time=str(preserved.get("start_time") or ""),
                    is_finished=False,
                    now_jst=now_ref,
                )
                if ex_locked:
                    preserved["is_locked_after_post"] = True
                    preserved["locked_reason"] = preserved.get("locked_reason") or ex_reason
                races_out.append(preserved)
                if preserved.get("is_win5_leg"):
                    win5_by_date.setdefault(ex_date, []).append(preserved)

    races_out.sort(key=lambda r: (str(r["race_date"]), str(r.get("venue_code") or ""), int(r["race_no"])))
    available_dates = sorted({str(r["race_date"]) for r in races_out} | set(norm_snap_dates))
    primary_date = available_dates[-1] if available_dates else ""

    # WIN5 対象開催日（日曜等、5レース揃う日を優先）
    win5_date = primary_date
    for d in reversed(available_dates):
        if len(win5_by_date.get(d, [])) >= 5:
            win5_date = d
            break

    # WIN5 発走済みロック：対象日の第1レース発走時刻を既に過ぎている場合、既存 win5.json を凍結維持
    win5_races = win5_by_date.get(win5_date, [])
    all_win5_db_map: dict[str, list[dict[str, Any]]] = getattr(snapshot, "all_win5_db_races_by_date", {}) or {}
    missing_legs = _compute_missing_win5_legs(
        win5_date=win5_date,
        win5_races=win5_races,
        all_win5_db_races_by_date=all_win5_db_map,
    )
    win5_leg1_time = min((str(r.get("start_time") or "") for r in win5_races if r.get("start_time")), default="")
    win5_locked, _ = (
        is_race_started_or_finished(
            race_date=win5_date,
            start_time=win5_leg1_time,
            is_finished=False,
            now_jst=now_ref,
        )
        if win5_date
        else (False, None)
    )
    if (
        win5_locked
        and not allow_post_race_overwrite
        and existing_win5_doc is not None
        and normalize_race_date(str(existing_win5_doc.get("target_date") or "")) == win5_date
    ):
        win5_payload = copy.deepcopy(existing_win5_doc)
    else:
        win5_payload = build_win5_payload(
            target_date=win5_date,
            win5_race_objects=win5_races,
            missing_legs=missing_legs,
        )

    win5_payload["schema_version"] = "3.2"
    win5_payload["model_version"] = model_version

    predictions_payload = {
        "schema_version": "3.2",
        "model_version": model_version,
        "prediction_mode": "PRODUCTION",
        "is_production_prediction": True,
        "race_date": primary_date,
        "available_dates": available_dates,
        "generated_at": now_iso,
        "odds_updated_at": now_iso,
        "ev_policy": {
            "main_strategy": "dual_wide_nagashi3_and_box5",
            "wide_nagashi3_ev_threshold": wide_nagashi3_ev_threshold,
            "wide_nagashi3_unit_yen": wide_nagashi3_unit_yen,
            "wide_nagashi3_cost_yen": wide_nagashi3_unit_yen * 3,
            "sanrenpuku_box5_ev_threshold": box_ev_threshold,
            "sanrenpuku_form12_ev_threshold": form12_ev_threshold,
            "wide_ev_threshold": wide_ev_threshold,
            "sanrenpuku_formation_ev_threshold": formation_ev_threshold,
            "tansho_ev_threshold": tansho_ev_threshold,
            "upset_ev_threshold": upset_ev_threshold,
        },
        "win5_summary": {
            "target_date": win5_payload["target_date"],
            "is_complete_win5": win5_payload["is_complete_win5"],
            "status": win5_payload.get("status", "COMPLETE" if win5_payload["is_complete_win5"] else "INCOMPLETE_WIN5"),
            "incomplete_reason": win5_payload.get("incomplete_reason"),
            "missing_legs": win5_payload.get("missing_legs", []),
            "default_preset": win5_payload["default_preset"],
            "preset_order": win5_payload["preset_order"],
            "presets": win5_payload["presets"],
        },
        "races": races_out,
    }

    return predictions_payload, win5_payload


def run_weekend_prediction(
    settings: Settings,
    dates: list[str],
    min_race_num: int = 9,
    max_race_num: int = 12,
    fetch_missing: bool = True,
    refresh_odds: bool = False,
    box_ev_threshold: float = 1.10,
    form12_ev_threshold: float = 1.15,
    wide_nagashi3_ev_threshold: float = 1.20,
    wide_nagashi3_unit_yen: int = 300,
    wide_ev_threshold: float = 1.20,
    upset_ev_threshold: float = 1.50,
    wait_until_ready: bool = False,
    retry_max_minutes: float = 75.0,
    retry_interval_seconds: float = 600.0,
    output_dir: Optional[Path] = None,
    repo: Optional[DatabaseRepository] = None,
    now_jst: Optional[datetime] = None,
    allow_post_race_overwrite: bool = False,
) -> dict[str, Any]:
    """指定開催日（複数可）の全レースをリークゼロ予測・1,000回MC試走し、互換JSONを出力する。"""
    db = repo or DatabaseRepository(settings.db_file)
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    collector = NetkeibaCollector(settings, repo=db)
    now_ref = (now_jst or datetime.now(JST)).astimezone(JST)

    target_dates = sorted({normalize_race_date(d) for d in dates if str(d).strip()})
    if not target_dates:
        raise ValueError("予測対象の開催日を1日以上指定してください。")

    out_dir = output_dir or settings.docs_dir_path
    existing_races_by_id, existing_win5_doc = _load_existing_output_docs(out_dir)

    # 1. 未取得レース・枠順未確定レースがあれば netkeiba から安全収集（wait_until_ready時は断続リトライ）
    if fetch_missing:
        for d_str in target_dates:
            if wait_until_ready:
                outcome = collector.collect_date_with_retry(
                    race_date=d_str,
                    min_race_num=min_race_num,
                    max_race_num=max_race_num,
                    include_past5=True,
                    include_odds=True,
                    only_finished=False,
                    require_confirmed_frames=True,
                    max_wait_minutes=retry_max_minutes,
                    retry_interval_seconds=retry_interval_seconds,
                )
                if not outcome.succeeded:
                    logger.warning(
                        "断続リトライ上限到達 (%s, 試行%d回): %s — 取得済みレースで続行を試みます",
                        d_str,
                        outcome.attempts,
                        outcome.last_reason,
                    )
            else:
                existing_ids = db.get_race_ids_by_date(d_str)
                if not existing_ids:
                    collector.collect_date(
                        race_date=d_str,
                        min_race_num=min_race_num,
                        max_race_num=max_race_num,
                        include_past5=True,
                        include_odds=True,
                        only_finished=False,
                    )

    # 2. 対象レース一覧をDBから抽出（平地レース＋WIN5対象の障害レース）
    placeholders_d = ",".join("?" for _ in target_dates)
    with db.connect() as conn:
        race_rows = conn.execute(
            f"""
            SELECT * FROM races
            WHERE race_date IN ({placeholders_d})
              AND race_num >= ? AND race_num <= ?
              AND (surface != 'obstacle' OR is_win5_leg = 1)
            ORDER BY race_date ASC, venue_code ASC, race_num ASC;
            """,
            [*target_dates, min_race_num, max_race_num],
        ).fetchall()
        win5_db_rows = conn.execute(
            f"""
            SELECT race_id, race_date, venue_code, venue_name, race_num, race_name,
                   surface, distance, start_time, race_status, is_finished
            FROM races
            WHERE race_date IN ({placeholders_d})
              AND is_win5_leg = 1
            ORDER BY race_date ASC, start_time ASC, race_num ASC;
            """,
            target_dates,
        ).fetchall()

    if not race_rows:
        raise RuntimeError(f"対象開催日 {target_dates} のレースが見つかりません。")

    all_win5_db_races_by_date: dict[str, list[dict[str, Any]]] = {}
    for wr in win5_db_rows:
        wd = dict(wr)
        w_date_norm = normalize_race_date(str(wd["race_date"]))
        wd["race_date"] = w_date_norm
        all_win5_db_races_by_date.setdefault(w_date_norm, []).append(wd)

    target_race_ids = [str(r["race_id"]) for r in race_rows]
    # start_time が未格納の既存キャッシュレースから発走時刻をネットワーク送信ゼロで補完
    missing_st = [str(r["race_id"]) for r in race_rows if not r["start_time"]]
    if missing_st:
        backfilled = _backfill_start_time_from_http_cache(db, missing_st)
    else:
        backfilled = {}

    race_meta: dict[str, dict[str, Any]] = {}
    for r in race_rows:
        d = dict(r)
        if not d.get("start_time") and d["race_id"] in backfilled:
            d["start_time"] = backfilled[d["race_id"]]
        race_meta[str(d["race_id"])] = d

    flat_race_ids = [rid for rid in target_race_ids if str(race_meta[rid].get("surface") or "") != "obstacle"]
    obstacle_win5_race_meta = {
        rid: race_meta[rid]
        for rid in target_race_ids
        if str(race_meta[rid].get("surface") or "") == "obstacle" and bool(race_meta[rid].get("is_win5_leg", 0))
    }

    # 3. --refresh-odds 指定時は「未発走レースのみ」最新オッズを force_refresh=True で再取得
    #    （発走済み・確定済みレースの確定オッズ上書きによる後出しBUYを構造的に完全禁止）
    if refresh_odds:
        for rid in target_race_ids:
            rm = race_meta[rid]
            locked, lock_reason = is_race_started_or_finished(
                race_date=str(rm["race_date"]),
                start_time=str(rm.get("start_time") or ""),
                is_finished=bool(rm.get("is_finished", 0)),
                now_jst=now_ref,
            )
            if locked and not allow_post_race_overwrite:
                logger.info("発走済みロックによりオッズ再取得スキップ %s: %s", rid, lock_reason)
                continue
            try:
                collector.collect_race_odds(
                    race_id=rid,
                    bet_types=("tansho", "fukusho", "umaren", "wide", "sanrenpuku"),
                    is_final=False,
                    force_refresh=True,
                )
            except Exception as exc:
                logger.warning("オッズ再取得スキップ %s: %s", rid, exc)

    # 4. リークゼロ特徴量構築（予測日 <= max(target_dates) まで時系列再生、学習は必ず < min(target_dates) のみ！）
    min_target_date = min(target_dates)
    max_target_date = max(target_dates)

    builder = OrthogonalFeatureBuilder(settings, repo=db)
    all_df, feature_cols = builder.build_dataset(
        start_date=None,
        end_date=max_target_date,
        only_finished=False,  # 開催前出馬表(UPCOMING)も含めて特徴量生成可能
        exclude_obstacle=True,
    )

    # 厳格な時系列分離：学習は必ず min_target_date より前の確定レースのみ
    train_df = all_df[all_df["race_date"] < min_target_date].copy()
    # 学習期間から未確定行があれば除外
    with db.connect() as conn:
        fin_ids = {
            str(r["race_id"])
            for r in conn.execute(
                "SELECT race_id FROM races WHERE is_finished = 1 AND race_date < ?;",
                (min_target_date,),
            ).fetchall()
        }
    train_df = train_df[train_df["race_id"].isin(fin_ids)].copy()
    pred_df = all_df[all_df["race_id"].isin(set(flat_race_ids))].copy()

    if train_df.empty or (pred_df.empty and not obstacle_win5_race_meta):
        raise RuntimeError(f"学習データ({len(train_df)}行)または予測対象データ({len(pred_df)}行)が不足しています。")

    # 5. Layer 3 学習（過去確定データのみ）＆ 推論
    trainer = Layer3Trainer(settings, random_seed=settings.simulation.random_seed)
    bundle = trainer.fit_temporal(train_df, feature_cols=feature_cols)
    pred_l3 = bundle.predict_base_probabilities(pred_df, guard=guard)

    # 6. Layer 4 経験バイアス＆MCパラメータ校正（過去確定データのみ）＆ 1,000回MC試走
    with db.connect() as conn:
        bias_df = pd.read_sql_query(
            """
            SELECT r.venue_code, r.surface, e.frame_num, e.finish_pos
            FROM race_entries e
            JOIN races r ON e.race_id = r.race_id
            WHERE r.is_finished = 1 AND r.race_date < ?;
            """,
            conn,
            params=[min_target_date],
        )
    bias_table = EmpiricalTrackBiasTable(prior_strength=80.0).fit(bias_df)

    pos_extractor = Layer4PositionExtractor(db)
    pos_extractor.load_all()

    cal_s, cal_e = bundle.cal_date_range
    val_mc_df = train_df[(train_df["race_date"] >= cal_s) & (train_df["race_date"] <= cal_e)].copy()
    val_l3 = bundle.predict_base_probabilities(val_mc_df, guard=guard)
    val_l4_in, val_meta, _ = prepare_layer4_input_frame(val_l3, db, pos_extractor)

    base_sim = Layer4MonteCarloSimulator(
        guard=guard,
        track_bias_table=bias_table,
        n_trials=settings.simulation.n_trials,
        random_seed=settings.simulation.random_seed,
    )
    best_mc_params, _ = calibrate_mc_params_on_validation(base_sim, val_l4_in, val_mc_df, val_meta)

    pred_l4_in, pred_meta, _ = prepare_layer4_input_frame(pred_l3, db, pos_extractor)

    # 6.5 過去同条件展開パターン照合・展開逆転証拠・L2映像メモ狙い目条件一致をリークゼロ抽出
    placeholders_r = ",".join("?" for _ in target_race_ids)
    horse_info_by_race: dict[str, dict[int, dict[str, Any]]] = {}
    with db.connect() as conn:
        for r in conn.execute(
            f"SELECT * FROM race_entries WHERE race_id IN ({placeholders_r});",
            target_race_ids,
        ).fetchall():
            horse_info_by_race.setdefault(str(r["race_id"]), {})[int(r["horse_num"])] = dict(r)

    visual_store = VisualFeatureStore(settings.visual_features_file, settings.layer2_visual)
    history_analyzer = CoursePaceHistoryAnalyzer(db)
    evidence_extractor = HorseReversalEvidenceExtractor(db)

    course_patterns: dict[str, CoursePacePattern] = {}
    course_attrition_map: dict[str, float] = {}
    reversal_evidence_by_race: dict[str, dict[int, HorseReversalEvidence]] = {}
    l2_match_by_race: dict[str, dict[int, dict[str, Any]]] = {}

    # 各レースの先行馬比率から暫定想定ペースヒントを作成（L2狙い目条件タグの展開一致判定に使用）
    pace_hint_by_race: dict[str, str] = {}
    for rid, rgrp in pred_l4_in.groupby("race_id", sort=False):
        rid_str = str(rid)
        rm = race_meta[rid_str]
        cp = history_analyzer.analyze_course_pattern(
            target_race_date=str(rm["race_date"]),
            venue_code=str(rm.get("venue_code") or ""),
            venue_name=str(rm.get("venue_name") or ""),
            surface=str(rm.get("surface") or "unknown"),
            distance=rm.get("distance"),
            track_condition=rm.get("track_condition"),
        )
        course_patterns[rid_str] = cp
        course_attrition_map[rid_str] = cp.attrition_index

        early_vals = rgrp["l4_early_speed_index"].astype(float)
        front_ratio = float((early_vals <= 0.35).mean()) if len(early_vals) else 0.0
        if front_ratio >= 0.36 or cp.pattern_code == "HIGH_PACE_ATTRITION":
            pace_hint_by_race[rid_str] = "HIGH"
        elif front_ratio <= 0.20 or cp.pattern_code == "SLOW_PACE_FRONT":
            pace_hint_by_race[rid_str] = "SLOW"
        else:
            pace_hint_by_race[rid_str] = "AVERAGE"

    fast3f_flags: list[float] = []
    l2_match_boosts: list[float] = []
    for row in pred_l4_in[["race_id", "horse_id", "l4_horse_num"]].itertuples(index=False):
        rid_str = str(row.race_id)
        hid_str = str(row.horse_id)
        hn = int(row.l4_horse_num)
        rm = race_meta[rid_str]

        evid = evidence_extractor.extract_for_horse(
            horse_id=hid_str,
            target_race_date=str(rm["race_date"]),
            venue_name=str(rm.get("venue_name") or ""),
            surface=str(rm.get("surface") or "unknown"),
            distance=rm.get("distance"),
        )
        reversal_evidence_by_race.setdefault(rid_str, {})[hn] = evid

        l2_match = visual_store.evaluate_condition_match(
            horse_id=hid_str,
            target_race_date=str(rm["race_date"]),
            venue_name=str(rm.get("venue_name") or ""),
            surface=str(rm.get("surface") or "unknown"),
            distance=rm.get("distance"),
            track_condition=rm.get("track_condition"),
            expected_pace=pace_hint_by_race.get(rid_str),
        )
        l2_match_by_race.setdefault(rid_str, {})[hn] = l2_match

        fast3f_flags.append(1.0 if evid.same_cond_fast3f_count >= 1 else 0.0)
        l2_match_boosts.append(float(l2_match.get("match_boost_score", 0.0)))

    pred_l4_in = pred_l4_in.copy()
    pred_l4_in["l4_same_cond_fast3f_flag"] = fast3f_flags
    pred_l4_in["l4_l2_cond_match_boost"] = l2_match_boosts

    final_sim = Layer4MonteCarloSimulator(
        guard=guard,
        track_bias_table=bias_table,
        params=best_mc_params,
        n_trials=settings.simulation.n_trials,
        random_seed=settings.simulation.random_seed,
    )
    _, sim_results = final_sim.simulate_batch(
        pred_l4_in,
        pred_meta,
        course_attrition_map=course_attrition_map,
    )

    # 7. L3基礎確率・Layer 2映像メモ要約を馬番キーへ整理してスナップショット化
    l3_probs_by_race: dict[str, dict[int, tuple[float, float]]] = {}
    visual_notes_by_race: dict[str, dict[int, dict[str, Any]]] = {}

    hid_to_hnum: dict[tuple[str, str], int] = {
        (rid, str(info["horse_id"])): hn for rid, hmap in horse_info_by_race.items() for hn, info in hmap.items()
    }
    for row in pred_l3[["race_id", "horse_id", "race_date", "l3_base_win_prob", "l3_base_place_prob"]].itertuples(
        index=False
    ):
        rid = str(row.race_id)
        hid = str(row.horse_id)
        hn = hid_to_hnum.get((rid, hid))
        if hn is None:
            continue
        l3_probs_by_race.setdefault(rid, {})[hn] = (float(row.l3_base_win_prob), float(row.l3_base_place_prob))
        visual_notes_by_race.setdefault(rid, {})[hn] = visual_store.get_active_note_summary(hid, str(row.race_date))

    l3_bundle_path = settings.models_dir_path / "latest_l3_bundle.pkl"
    bundle.save(l3_bundle_path)

    snapshot = SimulationSnapshot(
        dates=target_dates,
        created_at=utc_now_iso(),
        race_meta=race_meta,
        l3_probs_by_race=l3_probs_by_race,
        horse_info_by_race=horse_info_by_race,
        sim_results=sim_results,
        visual_notes_by_race=visual_notes_by_race,
        course_patterns=course_patterns,
        reversal_evidence_by_race=reversal_evidence_by_race,
        l2_match_by_race=l2_match_by_race,
        obstacle_win5_race_meta=obstacle_win5_race_meta,
        all_win5_db_races_by_date=all_win5_db_races_by_date,
        l3_bundle_path=str(l3_bundle_path),
        mc_params=best_mc_params.to_dict(),
        bias_table=bias_table,
    )
    snap_path = settings.models_dir_path / "latest_sim_snapshot.pkl"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    with snap_path.open("wb") as f:
        pickle.dump(snapshot, f)

    # 8. 最新オッズ読込 → 互換JSON出力（発走済みレースは既存凍結／後出しBUY完全禁止）
    odds_map = _load_latest_odds_for_races(db, target_race_ids)
    preds_payload, win5_payload = _compose_outputs_from_snapshot(
        snapshot=snapshot,
        odds_map=odds_map,
        box_ev_threshold=box_ev_threshold,
        form12_ev_threshold=form12_ev_threshold,
        wide_nagashi3_ev_threshold=wide_nagashi3_ev_threshold,
        wide_nagashi3_unit_yen=wide_nagashi3_unit_yen,
        wide_ev_threshold=wide_ev_threshold,
        upset_ev_threshold=upset_ev_threshold,
        existing_races_by_id=existing_races_by_id,
        existing_win5_doc=existing_win5_doc,
        now_jst=now_ref,
        allow_post_race_overwrite=allow_post_race_overwrite,
        min_runners=settings.strategy.min_valid_runners,
        model_version=settings.project_version,
    )

    pred_path, win5_path = export_compatible_json(preds_payload, win5_payload, output_dir=out_dir)
    from jemi_yosou.export.performance_exporter import export_performance_history

    export_performance_history(docs_dir=out_dir, repo=db, model_version=settings.project_version)

    box5_buy_count = sum(1 for r in preds_payload["races"] if r["action"] == "BUY")
    wn3_buy_count = sum(1 for r in preds_payload["races"] if (r.get("wide_nagashi3_bet") or {}).get("action") == "BUY")
    main_buy_count = sum(1 for r in preds_payload["races"] if r.get("main_action") == "BUY")
    locked_count = sum(1 for r in preds_payload["races"] if r.get("is_locked_after_post"))
    pending_odds_count = sum(1 for r in preds_payload["races"] if r.get("odds_status") == "PENDING_ODDS")
    upset_cand_count = sum(len(r.get("upset_candidates", [])) for r in preds_payload["races"])
    upset_bet_count = sum(len(r.get("upset_bets", [])) for r in preds_payload["races"])
    return {
        "dates": preds_payload["available_dates"],
        "total_races": len(preds_payload["races"]),
        "buy_races": main_buy_count,
        "skip_races": len(preds_payload["races"]) - main_buy_count,
        "wide_nagashi3_buy_races": wn3_buy_count,
        "box5_buy_races": box5_buy_count,
        "locked_races": locked_count,
        "pending_odds_races": pending_odds_count,
        "upset_candidates_count": upset_cand_count,
        "upset_bets_count": upset_bet_count,
        "win5_target_date": win5_payload["target_date"],
        "win5_legs": len(win5_payload["legs"]),
        "predictions_path": str(pred_path),
        "win5_path": str(win5_path),
        "snapshot_path": str(snap_path),
    }


def _reinfer_mutable_races_on_raceday(
    settings: Settings,
    db: DatabaseRepository,
    snapshot: SimulationSnapshot,
    mutable_race_ids: list[str],
    skip_network: bool = False,
    collector: Optional[NetkeibaCollector] = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """未発走レースのみ当日馬体重・最新馬場状態を再取得し、変更があるレースだけL3/L4軽量再推論する。

    - 発走済み・確定済みレース（mutable_race_ids 外）は一切参照・更新しない。
    - 馬体重未発表・取得エラー・L3バンドル未存在時は例外を送出せず既存スナップショット値を保持する。
    """
    from jemi_yosou.models.lgbm_trainer import Layer3ModelBundle

    flat_mutable = [rid for rid in mutable_race_ids if rid in snapshot.sim_results and rid in snapshot.race_meta]
    if not flat_mutable:
        return [], []

    update_logs: list[dict[str, Any]] = []
    # 1. 出馬表から当日馬体重・最新馬場状態を安全再取得（失敗しても継続）
    if not skip_network:
        col = collector or NetkeibaCollector(settings, repo=db)
        for rid in flat_mutable:
            rm = snapshot.race_meta[rid]
            res = col.refresh_race_shutuba_conditions(
                race_id=rid,
                race_date=str(rm["race_date"]),
                force_refresh=True,
            )
            update_logs.append(res)

    # 2. スナップショット値とSQLite最新値を比較し、実際に差分がある未発走レースのみ抽出
    changed_rids: list[str] = []
    fresh_race_rows: dict[str, dict[str, Any]] = {}
    fresh_entries_by_race: dict[str, dict[int, dict[str, Any]]] = {}
    ph = ",".join("?" for _ in flat_mutable)
    with db.connect() as conn:
        for row in conn.execute(
            f"SELECT * FROM races WHERE race_id IN ({ph});",
            flat_mutable,
        ).fetchall():
            fresh_race_rows[str(row["race_id"])] = dict(row)
        for row in conn.execute(
            f"SELECT * FROM race_entries WHERE race_id IN ({ph});",
            flat_mutable,
        ).fetchall():
            fresh_entries_by_race.setdefault(str(row["race_id"]), {})[int(row["horse_num"])] = dict(row)

    for rid in flat_mutable:
        db_race = fresh_race_rows.get(rid)
        if db_race is None or int(db_race.get("is_finished") or 0) == 1:
            continue
        snap_race = snapshot.race_meta[rid]
        old_tc = str(snap_race.get("track_condition") or "").strip()
        new_tc = str(db_race.get("track_condition") or "").strip()
        tc_changed = bool(new_tc and new_tc != old_tc)

        weight_changed = False
        scratch_changed = False
        snap_hinfo = snapshot.horse_info_by_race.get(rid, {})
        for hn, db_ent in fresh_entries_by_race.get(rid, {}).items():
            snap_ent = snap_hinfo.get(hn)
            if snap_ent is None:
                continue
            new_hw = db_ent.get("horse_weight")
            if new_hw is not None and (
                new_hw != snap_ent.get("horse_weight")
                or (db_ent.get("weight_diff") is not None and db_ent.get("weight_diff") != snap_ent.get("weight_diff"))
            ):
                weight_changed = True
            new_fs = str(db_ent.get("finish_status") or "").strip()
            old_fs = str(snap_ent.get("finish_status") or "").strip()
            if new_fs in {"取消", "除外"} and new_fs != old_fs:
                scratch_changed = True

        if tc_changed or weight_changed or scratch_changed:
            changed_rids.append(rid)

    if not changed_rids:
        logger.info("当日馬体重・馬場状態に再推論対象の変更なし（既存予想を維持）。")
        return [], update_logs

    # 3. 保存済み L3 バンドルで変更レースのみ軽量再推論（再学習なし）
    bundle_path_raw = getattr(snapshot, "l3_bundle_path", None)
    bundle_path = Path(bundle_path_raw) if bundle_path_raw else (settings.models_dir_path / "latest_l3_bundle.pkl")
    if not bundle_path.exists():
        logger.warning(
            "L3学習済みバンドルが見つからないため当日軽量再推論をスキップし既存予想を維持します: %s",
            bundle_path,
        )
        return [], update_logs

    try:
        guard = FeatureRegistryGuard(settings.feature_registry_file)
        bundle = Layer3ModelBundle.load(bundle_path)
        changed_set = set(changed_rids)
        max_changed_date = max(str(snapshot.race_meta[rid]["race_date"]) for rid in changed_rids)

        builder = OrthogonalFeatureBuilder(settings, repo=db)
        all_df, _ = builder.build_dataset(
            start_date=None,
            end_date=max_changed_date,
            only_finished=False,
            exclude_obstacle=True,
        )
        pred_df = all_df[all_df["race_id"].isin(changed_set)].copy()
        if pred_df.empty:
            logger.warning("当日軽量再推論の特徴量行が空のため既存予想を維持します: %s", changed_rids)
            return [], update_logs

        pred_l3 = bundle.predict_base_probabilities(pred_df, guard=guard)
        pos_extractor = Layer4PositionExtractor(db)
        pos_extractor.load_all()
        pred_l4_in, pred_meta, _ = prepare_layer4_input_frame(pred_l3, db, pos_extractor)

        visual_store = VisualFeatureStore(settings.visual_features_file, settings.layer2_visual)
        history_analyzer = CoursePaceHistoryAnalyzer(db)
        course_attrition_map: dict[str, float] = {}
        pace_hint_by_race: dict[str, str] = {}
        new_course_patterns: dict[str, CoursePacePattern] = {}
        new_l2_match: dict[str, dict[int, dict[str, Any]]] = {}

        for rid_val, rgrp in pred_l4_in.groupby("race_id", sort=False):
            rid_str = str(rid_val)
            db_r = fresh_race_rows[rid_str]
            rm_updated = dict(snapshot.race_meta[rid_str])
            if db_r.get("track_condition"):
                rm_updated["track_condition"] = db_r["track_condition"]
            if db_r.get("weather"):
                rm_updated["weather"] = db_r["weather"]

            cp = history_analyzer.analyze_course_pattern(
                target_race_date=str(rm_updated["race_date"]),
                venue_code=str(rm_updated.get("venue_code") or ""),
                venue_name=str(rm_updated.get("venue_name") or ""),
                surface=str(rm_updated.get("surface") or "unknown"),
                distance=rm_updated.get("distance"),
                track_condition=rm_updated.get("track_condition"),
            )
            new_course_patterns[rid_str] = cp
            course_attrition_map[rid_str] = cp.attrition_index

            early_vals = rgrp["l4_early_speed_index"].astype(float)
            front_ratio = float((early_vals <= 0.35).mean()) if len(early_vals) else 0.0
            if front_ratio >= 0.36 or cp.pattern_code == "HIGH_PACE_ATTRITION":
                pace_hint_by_race[rid_str] = "HIGH"
            elif front_ratio <= 0.20 or cp.pattern_code == "SLOW_PACE_FRONT":
                pace_hint_by_race[rid_str] = "SLOW"
            else:
                pace_hint_by_race[rid_str] = "AVERAGE"

        fast3f_flags: list[float] = []
        l2_match_boosts: list[float] = []
        existing_evid_map = getattr(snapshot, "reversal_evidence_by_race", {}) or {}
        for row in pred_l4_in[["race_id", "horse_id", "l4_horse_num"]].itertuples(index=False):
            rid_str = str(row.race_id)
            hid_str = str(row.horse_id)
            hn = int(row.l4_horse_num)
            db_r = fresh_race_rows[rid_str]
            evid = existing_evid_map.get(rid_str, {}).get(hn)
            fast3f_flags.append(1.0 if (evid is not None and evid.same_cond_fast3f_count >= 1) else 0.0)
            l2_match = visual_store.evaluate_condition_match(
                horse_id=hid_str,
                target_race_date=str(db_r["race_date"]),
                venue_name=str(db_r.get("venue_name") or ""),
                surface=str(db_r.get("surface") or "unknown"),
                distance=db_r.get("distance"),
                track_condition=db_r.get("track_condition") or snapshot.race_meta[rid_str].get("track_condition"),
                expected_pace=pace_hint_by_race.get(rid_str),
            )
            new_l2_match.setdefault(rid_str, {})[hn] = l2_match
            l2_match_boosts.append(float(l2_match.get("match_boost_score", 0.0)))

        pred_l4_in = pred_l4_in.copy()
        pred_l4_in["l4_same_cond_fast3f_flag"] = fast3f_flags
        pred_l4_in["l4_l2_cond_match_boost"] = l2_match_boosts

        bias_table = getattr(snapshot, "bias_table", None) or EmpiricalTrackBiasTable(prior_strength=80.0)
        mc_params_dict = getattr(snapshot, "mc_params", None)
        mc_params = MonteCarloParams(**mc_params_dict) if isinstance(mc_params_dict, dict) else MonteCarloParams()

        sim_engine = Layer4MonteCarloSimulator(
            guard=guard,
            track_bias_table=bias_table,
            params=mc_params,
            n_trials=settings.simulation.n_trials,
            random_seed=settings.simulation.random_seed,
        )
        _, new_sim_results = sim_engine.simulate_batch(
            pred_l4_in,
            pred_meta,
            course_attrition_map=course_attrition_map,
        )

        # 更新成功したレースのみスナップショットへ安全反映
        reinferred_rids: list[str] = []
        now_iso = utc_now_iso()
        hid_to_hnum_new = {
            (rid, str(info["horse_id"])): hn
            for rid in new_sim_results.keys()
            for hn, info in fresh_entries_by_race.get(rid, {}).items()
        }
        new_l3_probs: dict[str, dict[int, tuple[float, float]]] = {}
        for row in pred_l3[["race_id", "horse_id", "l3_base_win_prob", "l3_base_place_prob"]].itertuples(index=False):
            rid_str = str(row.race_id)
            hn = hid_to_hnum_new.get((rid_str, str(row.horse_id)))
            if hn is not None:
                new_l3_probs.setdefault(rid_str, {})[hn] = (
                    float(row.l3_base_win_prob),
                    float(row.l3_base_place_prob),
                )

        if not hasattr(snapshot, "raceday_reinfer_meta") or snapshot.raceday_reinfer_meta is None:
            snapshot.raceday_reinfer_meta = {}

        for rid in changed_rids:
            if rid not in new_sim_results:
                continue
            snapshot.sim_results[rid] = new_sim_results[rid]
            if rid in new_l3_probs:
                snapshot.l3_probs_by_race[rid] = new_l3_probs[rid]
            if rid in fresh_race_rows:
                if fresh_race_rows[rid].get("track_condition"):
                    snapshot.race_meta[rid]["track_condition"] = fresh_race_rows[rid]["track_condition"]
                if fresh_race_rows[rid].get("weather"):
                    snapshot.race_meta[rid]["weather"] = fresh_race_rows[rid]["weather"]
            if rid in fresh_entries_by_race:
                h_map = snapshot.horse_info_by_race.setdefault(rid, {})
                for hn, db_ent in fresh_entries_by_race[rid].items():
                    if hn not in h_map:
                        h_map[hn] = dict(db_ent)
                    else:
                        if db_ent.get("horse_weight") is not None:
                            h_map[hn]["horse_weight"] = db_ent["horse_weight"]
                        if db_ent.get("weight_diff") is not None:
                            h_map[hn]["weight_diff"] = db_ent["weight_diff"]
                        if str(db_ent.get("finish_status") or "") in {"取消", "除外"}:
                            h_map[hn]["finish_status"] = db_ent["finish_status"]
            if rid in new_course_patterns:
                snapshot.course_patterns[rid] = new_course_patterns[rid]
            if rid in new_l2_match:
                snapshot.l2_match_by_race[rid] = new_l2_match[rid]
            snapshot.raceday_reinfer_meta[rid] = {
                "reinferred_at": now_iso,
                "track_condition": snapshot.race_meta[rid].get("track_condition"),
                "weights_present": sum(
                    1
                    for info in snapshot.horse_info_by_race.get(rid, {}).values()
                    if info.get("horse_weight") is not None
                ),
            }
            reinferred_rids.append(rid)

        logger.info("当日軽量再推論完了: %dR (%s)", len(reinferred_rids), ", ".join(reinferred_rids))
        return reinferred_rids, update_logs
    except Exception as exc:
        logger.warning("当日軽量再推論中にエラーが発生したため既存予想をそのまま維持します: %s", exc)
        return [], update_logs


def refresh_live_odds_and_recompute(
    settings: Settings,
    box_ev_threshold: float = 1.10,
    form12_ev_threshold: float = 1.15,
    wide_nagashi3_ev_threshold: float = 1.20,
    wide_nagashi3_unit_yen: int = 300,
    wide_ev_threshold: float = 1.20,
    upset_ev_threshold: float = 1.50,
    retry_max_minutes: float = 0.0,
    retry_interval_seconds: float = 300.0,
    output_dir: Optional[Path] = None,
    skip_network: bool = False,
    reinfer_raceday: bool = False,
    repo: Optional[DatabaseRepository] = None,
    now_jst: Optional[datetime] = None,
    allow_post_race_overwrite: bool = False,
) -> dict[str, Any]:
    """発走前の未発走レースのみ最新オッズ（＋任意で当日馬体重・馬場状態の軽量再推論）を反映する。

    すでに発走時刻を過ぎたレース／確定済みレースはオッズ取得・再推論・上書きを完全にスキップし、
    既存の predictions.json の発走前予想をそのまま凍結維持する。
    """
    from jemi_yosou.scraper.retry_runner import run_intermittent_retry

    db = repo or DatabaseRepository(settings.db_file)
    now_ref = (now_jst or datetime.now(JST)).astimezone(JST)
    out_dir = output_dir or settings.docs_dir_path
    existing_races_by_id, existing_win5_doc = _load_existing_output_docs(out_dir)

    snap_path = settings.models_dir_path / "latest_sim_snapshot.pkl"
    if not snap_path.exists():
        raise FileNotFoundError(
            f"MC試走スナップショットが見つかりません: {snap_path}\n"
            "先に `jemi predict --date YYYY-MM-DD` を実行してください。"
        )

    with snap_path.open("rb") as f:
        snapshot: SimulationSnapshot = pickle.load(f)

    obstacle_meta_map: dict[str, dict[str, Any]] = getattr(snapshot, "obstacle_win5_race_meta", {}) or {}
    race_ids = list(dict.fromkeys(list(snapshot.sim_results.keys()) + list(obstacle_meta_map.keys())))

    # SQLite上の最新 is_finished / start_time も確認して発走済みロック対象を厳密判定
    if race_ids:
        ph = ",".join("?" for _ in race_ids)
        with db.connect() as conn:
            for row in conn.execute(
                f"SELECT race_id, is_finished, start_time FROM races WHERE race_id IN ({ph});",
                race_ids,
            ).fetchall():
                rid_db = str(row["race_id"])
                if rid_db in snapshot.race_meta:
                    snapshot.race_meta[rid_db]["is_finished"] = int(row["is_finished"] or 0)
                    if row["start_time"]:
                        snapshot.race_meta[rid_db]["start_time"] = str(row["start_time"])
                if rid_db in obstacle_meta_map:
                    obstacle_meta_map[rid_db]["is_finished"] = int(row["is_finished"] or 0)
                    if row["start_time"]:
                        obstacle_meta_map[rid_db]["start_time"] = str(row["start_time"])

    mutable_race_ids: list[str] = []
    locked_race_ids: list[str] = []
    for rid in race_ids:
        rm = snapshot.race_meta.get(rid) or obstacle_meta_map[rid]
        locked, lock_reason = is_race_started_or_finished(
            race_date=str(rm["race_date"]),
            start_time=str(rm.get("start_time") or ""),
            is_finished=bool(rm.get("is_finished", 0)),
            now_jst=now_ref,
        )
        if locked and not allow_post_race_overwrite:
            locked_race_ids.append(rid)
            logger.info("発走済みロックにより refresh-odds 対象外: %s (%s)", rid, lock_reason)
        else:
            mutable_race_ids.append(rid)

    network_reqs = 0
    collector: Optional[NetkeibaCollector] = None
    if not skip_network and mutable_race_ids:
        collector = NetkeibaCollector(settings, repo=db)
        pending_ids = list(mutable_race_ids)

        def _fetch_pending(_attempt: int) -> tuple[bool, list[str], str]:
            nonlocal pending_ids
            still_failed: list[str] = []
            for rid in pending_ids:
                try:
                    collector.collect_race_odds(
                        race_id=rid,
                        bet_types=("tansho", "fukusho", "umaren", "wide", "sanrenpuku"),
                        is_final=False,
                        force_refresh=True,
                    )
                except Exception as exc:
                    logger.warning("最新オッズ再取得スキップ %s: %s", rid, exc)
                    still_failed.append(rid)
            pending_ids = still_failed
            if not still_failed:
                return True, [], "全未発走レースの最新オッズ取得完了"
            return False, still_failed, f"未取得オッズ残 {len(still_failed)}R"

        run_intermittent_retry(
            attempt_fn=_fetch_pending,
            max_wait_minutes=retry_max_minutes,
            retry_interval_seconds=retry_interval_seconds,
            max_attempts=1 if retry_max_minutes <= 0 else None,
        )

    reinferred_rids: list[str] = []
    raceday_updates: list[dict[str, Any]] = []
    if reinfer_raceday and mutable_race_ids:
        reinferred_rids, raceday_updates = _reinfer_mutable_races_on_raceday(
            settings=settings,
            db=db,
            snapshot=snapshot,
            mutable_race_ids=mutable_race_ids,
            skip_network=skip_network,
            collector=collector,
        )
        if reinferred_rids:
            with snap_path.open("wb") as f:
                pickle.dump(snapshot, f)

    if collector is not None:
        network_reqs = collector.client.stats.network_requests

    odds_map = _load_latest_odds_for_races(db, race_ids)
    preds_payload, win5_payload = _compose_outputs_from_snapshot(
        snapshot=snapshot,
        odds_map=odds_map,
        box_ev_threshold=box_ev_threshold,
        form12_ev_threshold=form12_ev_threshold,
        wide_nagashi3_ev_threshold=wide_nagashi3_ev_threshold,
        wide_nagashi3_unit_yen=wide_nagashi3_unit_yen,
        wide_ev_threshold=wide_ev_threshold,
        upset_ev_threshold=upset_ev_threshold,
        existing_races_by_id=existing_races_by_id,
        existing_win5_doc=existing_win5_doc,
        now_jst=now_ref,
        allow_post_race_overwrite=allow_post_race_overwrite,
        min_runners=settings.strategy.min_valid_runners,
        model_version=settings.project_version,
    )
    pred_path, win5_path = export_compatible_json(preds_payload, win5_payload, output_dir=out_dir)
    from jemi_yosou.export.performance_exporter import export_performance_history

    export_performance_history(docs_dir=out_dir, repo=db, model_version=settings.project_version)

    box5_buy_count = sum(1 for r in preds_payload["races"] if r["action"] == "BUY")
    wn3_buy_count = sum(1 for r in preds_payload["races"] if (r.get("wide_nagashi3_bet") or {}).get("action") == "BUY")
    main_buy_count = sum(1 for r in preds_payload["races"] if r.get("main_action") == "BUY")
    locked_count = sum(1 for r in preds_payload["races"] if r.get("is_locked_after_post"))
    pending_odds_count = sum(1 for r in preds_payload["races"] if r.get("odds_status") == "PENDING_ODDS")
    upset_bet_count = sum(len(r.get("upset_bets", [])) for r in preds_payload["races"])
    return {
        "dates": preds_payload["available_dates"],
        "total_races": len(preds_payload["races"]),
        "buy_races": main_buy_count,
        "skip_races": len(preds_payload["races"]) - main_buy_count,
        "wide_nagashi3_buy_races": wn3_buy_count,
        "box5_buy_races": box5_buy_count,
        "locked_races": locked_count,
        "refreshed_races": len(mutable_race_ids),
        "reinferred_races": len(reinferred_rids),
        "raceday_updates": raceday_updates,
        "pending_odds_races": pending_odds_count,
        "upset_bets_count": upset_bet_count,
        "network_requests": network_reqs,
        "predictions_path": str(pred_path),
        "win5_path": str(win5_path),
    }
