"""buy_sokupat_jemi2.py 完全互換の predictions.json / win5.json 生成＆スキーマ検証モジュール。

【必須互換キー保証】
- predictions.json:
  * トップレベル: race_date, available_dates, generated_at, races[]
  * 各レース: race_date, race_no, venue, race_name, start_time, rank, confidence, action, box_numbers
- win5.json:
  * トップレベル: target_date, race_date, generated_at, legs[], presets{}
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class CompatibleRacePrediction(BaseModel):
    """buy_sokupat_jemi2.py が参照する必須互換キー＋次世代ダッシュボード拡張フィールド。"""

    # --- 既存自動購入ツール必須互換キー ---
    race_date: str
    race_no: int = Field(ge=1, le=12)
    venue: str
    race_name: str
    start_time: str = ""
    rank: str
    confidence: float = Field(ge=0.0, le=100.0)
    action: str
    box_numbers: list[int]

    # --- 次世代UI＆監査向け拡張フィールド ---
    race_id: str
    race_num: int = Field(ge=1, le=12)
    venue_code: str = ""
    surface: str = "unknown"
    distance: Optional[int] = None
    grade_class: str = ""
    track_condition: Optional[str] = None
    field_size: int = 0
    is_win5_leg: bool = False
    skip_reason: Optional[str] = None
    main_action: str = "SKIP"
    odds_status: str = "AVAILABLE"
    is_locked_after_post: bool = False
    locked_reason: Optional[str] = None
    race_odds_updated_at: Optional[str] = None
    prob_source: Optional[str] = None
    prob_source_label: Optional[str] = None
    wide_nagashi3_bet: dict[str, Any] = Field(default_factory=dict)
    baseline_bet: dict[str, Any] = Field(default_factory=dict)
    sanrenpuku_form12_bet: dict[str, Any] = Field(default_factory=dict)
    optimal_bets: list[dict[str, Any]] = Field(default_factory=list)
    simulation_summary: dict[str, Any] = Field(default_factory=dict)
    course_pace_history: dict[str, Any] = Field(default_factory=dict)
    upset_candidates: list[dict[str, Any]] = Field(default_factory=list)
    upset_bets: list[dict[str, Any]] = Field(default_factory=list)
    horses: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("action")
    @classmethod
    def _validate_action(cls, v: str) -> str:
        if v not in {"BUY", "SKIP"}:
            raise ValueError(f"action は 'BUY' または 'SKIP' のみ許可されます: {v}")
        return v

    @field_validator("rank")
    @classmethod
    def _validate_rank(cls, v: str) -> str:
        if v not in {"S", "A", "B", "C"}:
            raise ValueError(f"rank は 'S'/'A'/'B'/'C' のみ許可されます: {v}")
        return v


class CompatiblePredictionsDocument(BaseModel):
    schema_version: str = "3.2"
    model_version: str = "3.2.0"
    prediction_mode: str = "PRODUCTION"
    is_production_prediction: bool = True
    race_date: str
    available_dates: list[str]
    generated_at: str
    odds_updated_at: str
    ev_policy: dict[str, Any] = Field(default_factory=dict)
    win5_summary: dict[str, Any] = Field(default_factory=dict)
    races: list[CompatibleRacePrediction]


class CompatibleWin5Document(BaseModel):
    schema_version: str = "3.2"
    model_version: str = "3.2.0"
    prediction_mode: str = "PRODUCTION"
    is_production_prediction: bool = True
    target_date: str
    race_date: str
    generated_at: str
    is_complete_win5: bool
    status: str = "COMPLETE"
    incomplete_reason: Optional[str] = None
    missing_legs: list[dict[str, Any]] = Field(default_factory=list)
    default_preset: str = "middle"
    preset_order: list[str] = Field(default_factory=list)
    legs: list[dict[str, Any]]
    presets: dict[str, dict[str, Any]]


def compute_rank_and_confidence(
    box_ev: float,
    box_hit_prob: float,
    best_wide_ev: float,
    action: str,
) -> tuple[str, float]:
    """期待値（EV）と1,000回MC的中確率から予想ランク（S/A/B/C）と信頼度スコア（0〜100）を算出する。"""
    effective_ev = max(box_ev, best_wide_ev)
    # 期待値優位(最大65pt) + 的中確率安定性(最大35pt)
    ev_pts = min(max((effective_ev - 0.60) / 1.60, 0.0), 1.0) * 65.0
    hit_pts = min(max(box_hit_prob / 0.35, 0.0), 1.0) * 35.0
    conf = round(float(min(max(ev_pts + hit_pts, 5.0), 99.0)), 1)

    if action == "BUY" and box_ev >= 2.20:
        rank = "S"
    elif action == "BUY" and (box_ev >= 1.60 or best_wide_ev >= 1.40):
        rank = "A"
    elif action == "BUY" or effective_ev >= 1.15:
        rank = "B"
    else:
        rank = "C"
    return rank, conf


def _is_meaningful_pre_race_prediction(race: dict[str, Any]) -> bool:
    """発走後スキップ凍結（LOCKED_POST_RACE）ではない有効な発走前予想かどうか判定する。"""
    return str(race.get("odds_status") or "") != "LOCKED_POST_RACE"


def _save_daily_archives(
    pred_dump: dict[str, Any],
    win5_dump: dict[str, Any],
    output_dir: Path,
) -> None:
    """開催日ごとの予想アーカイブを docs/history/ へ非破壊保存する（土日・3日間開催の上書き消失防止）。"""
    history_dir = output_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    races_by_date: dict[str, list[dict[str, Any]]] = {}
    for r in pred_dump.get("races", []):
        rd = str(r.get("race_date") or "").strip()
        if rd:
            races_by_date.setdefault(rd, []).append(r)

    for rd, new_races in races_by_date.items():
        arch_path = history_dir / f"predictions_{rd}.json"
        merged_by_id: dict[str, dict[str, Any]] = {}
        if arch_path.exists():
            try:
                prev = json.loads(arch_path.read_text(encoding="utf-8"))
                if prev.get("is_production_prediction", True) is not False:
                    for pr in prev.get("races", []):
                        prid = str(pr.get("race_id") or "")
                        if prid:
                            merged_by_id[prid] = pr
            except Exception:
                pass

        for nr in new_races:
            nrid = str(nr.get("race_id") or "")
            if not nrid:
                continue
            prev_r = merged_by_id.get(nrid)
            # 既存アーカイブに発走前の有効予想があるのに、今回が LOCKED_POST_RACE なら絶対に上書きしない
            if (
                prev_r is not None
                and _is_meaningful_pre_race_prediction(prev_r)
                and not _is_meaningful_pre_race_prediction(nr)
            ):
                continue
            merged_by_id[nrid] = nr

        ordered = sorted(
            merged_by_id.values(),
            key=lambda x: (str(x.get("venue_code") or ""), int(x.get("race_no") or 0), str(x.get("race_id") or "")),
        )
        arch_doc = {
            **pred_dump,
            "race_date": rd,
            "available_dates": [rd],
            "races": ordered,
        }
        arch_path.write_text(json.dumps(arch_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # WIN5 アーカイブ（5レース完備の開催日ごとに保存し、土日両WIN5開催でも前日分を保持）
    w5_date = str(win5_dump.get("target_date") or win5_dump.get("race_date") or "").strip()
    if w5_date and win5_dump.get("is_complete_win5") and len(win5_dump.get("legs") or []) == 5:
        w5_arch_path = history_dir / f"win5_{w5_date}.json"
        w5_arch_path.write_text(json.dumps(win5_dump, ensure_ascii=False, indent=2), encoding="utf-8")


def export_compatible_json(
    predictions_payload: dict[str, Any],
    win5_payload: dict[str, Any],
    output_dir: Path,
    save_daily_archives: bool = True,
) -> tuple[Path, Path]:
    """Pydanticスキーマ検証を通過したうえで docs/predictions.json と docs/win5.json を安全に出力する。"""
    # 出力前に厳格スキーマバリデーションを実行（欠落・型崩れを100%防止）
    validated_pred = CompatiblePredictionsDocument(**predictions_payload)
    validated_win5 = CompatibleWin5Document(**win5_payload)

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.json"
    win5_path = output_dir / "win5.json"

    pred_dump = validated_pred.model_dump()
    win5_dump = validated_win5.model_dump()

    pred_path.write_text(
        json.dumps(pred_dump, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    win5_path.write_text(
        json.dumps(win5_dump, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if save_daily_archives and pred_dump.get("is_production_prediction", True):
        _save_daily_archives(pred_dump, win5_dump, output_dir)
    return pred_path, win5_path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
