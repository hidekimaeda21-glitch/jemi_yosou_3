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
    wide_nagashi3_bet: dict[str, Any] = Field(default_factory=dict)
    baseline_bet: dict[str, Any] = Field(default_factory=dict)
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
    schema_version: str = "3.0"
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
    schema_version: str = "3.0"
    prediction_mode: str = "PRODUCTION"
    is_production_prediction: bool = True
    target_date: str
    race_date: str
    generated_at: str
    is_complete_win5: bool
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


def export_compatible_json(
    predictions_payload: dict[str, Any],
    win5_payload: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Pydanticスキーマ検証を通過したうえで docs/predictions.json と docs/win5.json を安全に出力する。"""
    # 出力前に厳格スキーマバリデーションを実行（欠落・型崩れを100%防止）
    validated_pred = CompatiblePredictionsDocument(**predictions_payload)
    validated_win5 = CompatibleWin5Document(**win5_payload)

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.json"
    win5_path = output_dir / "win5.json"

    pred_path.write_text(
        json.dumps(validated_pred.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    win5_path.write_text(
        json.dumps(validated_win5.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return pred_path, win5_path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
