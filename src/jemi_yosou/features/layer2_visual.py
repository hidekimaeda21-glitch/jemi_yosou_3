"""Layer 2：人間による映像定性DB（data/horse_features.json）ローダー＆タイムディケイ計算。

厳守ルール：
- タイムディケイ：
  * 0〜60日：100%（weight = 1.0）
  * 61〜90日：50%（weight = 0.5）
  * 91日以降：0%（weight = 0.0）
- 未来リーク完全遮断：
  * 対象レース開催日（race_date）当日のレース後メモや未来日付のメモ（note_date >= race_date）は
    一切参照しない（weight = 0.0 として除外）。
- 1回だけ独立特徴量ベクトルとして Layer 3 へ投入し、Layer 4 での再評価は禁止。
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from jemi_yosou.config import Layer2VisualConfig


class VisualTargetConditions(BaseModel):
    """L2映像メモの狙い目条件タグ（未指定項目はワイルドカード一致）。"""

    venues: list[str] = Field(default_factory=list)  # 例: ["東京", "中山"]
    surfaces: list[str] = Field(default_factory=list)  # 例: ["turf"] / ["dirt"]
    distance_min: Optional[int] = None
    distance_max: Optional[int] = None
    track_conditions: list[str] = Field(default_factory=list)  # 例: ["良", "稍重"]
    expected_pace: Optional[str] = None  # "HIGH" / "SLOW" / "ANY" / None
    tags: list[str] = Field(default_factory=list)

    def has_any_constraint(self) -> bool:
        return bool(
            self.venues
            or self.surfaces
            or self.distance_min is not None
            or self.distance_max is not None
            or self.track_conditions
            or (self.expected_pace and self.expected_pace.upper() != "ANY")
        )


class VisualNoteEntry(BaseModel):
    horse_id: str
    horse_name: str = ""
    note_date: str  # YYYY-MM-DD（当該映像の対象レース開催日）
    race_id: Optional[str] = None
    trouble_score: float = Field(default=0.0, ge=0.0, le=3.0)  # 前走不利（詰まり・接触・出遅れ）
    wide_loss_score: float = Field(default=0.0, ge=0.0, le=3.0)  # 外回しロス
    spare_energy_score: float = Field(default=0.0, ge=0.0, le=3.0)  # 余力残し・仕掛け遅れ
    bias_against_score: float = Field(default=0.0, ge=0.0, le=3.0)  # 不利馬場バイアス逆行好走
    negative_flag_score: float = Field(default=0.0, ge=0.0, le=3.0)  # 映像上の明確な減点（掛かり等）
    memo: str = ""
    target_conditions: VisualTargetConditions = Field(default_factory=VisualTargetConditions)


def compute_time_decay_weight(
    note_date: str,
    target_race_date: str,
    config: Optional[Layer2VisualConfig] = None,
) -> float:
    """映像メモ日付と対象レース開催日の日数差からタイムディケイ係数を算出する。

    未来リーク防止のため、note_date >= target_race_date（当日以降）は 0.0 を返す。
    """
    cfg = config or Layer2VisualConfig()
    d_note = date.fromisoformat(note_date)
    d_target = date.fromisoformat(target_race_date)
    delta_days = (d_target - d_note).days

    if delta_days <= 0:
        # 対象レース当日または未来のメモはリーク防止のため完全除外
        return 0.0
    if delta_days <= cfg.full_weight_days:
        return cfg.full_weight
    if delta_days <= cfg.half_weight_days:
        return cfg.half_weight
    return cfg.expired_weight


class VisualFeatureStore:
    """data/horse_features.json を読み込み、馬×対象レース日単位の Layer 2 特徴量を生成する。"""

    def __init__(
        self,
        json_path: Path,
        config: Optional[Layer2VisualConfig] = None,
    ) -> None:
        self.json_path = Path(json_path)
        self.config = config or Layer2VisualConfig()
        self._entries_by_horse: dict[str, list[VisualNoteEntry]] = {}
        self.reload()

    def reload(self) -> None:
        self._entries_by_horse.clear()
        if not self.json_path.exists():
            return
        raw = json.loads(self.json_path.read_text(encoding="utf-8"))
        raw_entries = raw.get("entries", []) if isinstance(raw, dict) else []
        for item in raw_entries:
            entry = VisualNoteEntry(**item)
            self._entries_by_horse.setdefault(entry.horse_id, []).append(entry)

    def build_features_for_horse(
        self,
        horse_id: str,
        target_race_date: str,
    ) -> dict[str, float]:
        """対象馬・対象レース日における Layer 2 独立特徴量辞書を返す。

        複数メモが有効期限内にある場合は直近（最大ディケイ重み→最新日付）を優先しつつ
        各カテゴリの最大ディケイ適用値を採用して過大な累積加算を防止する。
        """
        notes = self._entries_by_horse.get(horse_id, [])
        trouble = 0.0
        wide_loss = 0.0
        spare_energy = 0.0
        bias_against = 0.0
        negative_flag = 0.0
        has_active = 0.0

        for n in notes:
            w = compute_time_decay_weight(n.note_date, target_race_date, self.config)
            if w <= 0.0:
                continue
            has_active = 1.0
            trouble = max(trouble, n.trouble_score * w)
            wide_loss = max(wide_loss, n.wide_loss_score * w)
            spare_energy = max(spare_energy, n.spare_energy_score * w)
            bias_against = max(bias_against, n.bias_against_score * w)
            negative_flag = max(negative_flag, n.negative_flag_score * w)

        return {
            "l2_vis_trouble_score": round(trouble, 4),
            "l2_vis_wide_loss_score": round(wide_loss, 4),
            "l2_vis_spare_energy_score": round(spare_energy, 4),
            "l2_vis_bias_against_score": round(bias_against, 4),
            "l2_vis_negative_flag_score": round(negative_flag, 4),
            "l2_vis_has_active_note": has_active,
        }

    def get_active_note_summary(
        self,
        horse_id: str,
        target_race_date: str,
    ) -> dict[str, Any]:
        """UI表示および predictions.json 向けの有効映像メモ要約を返す。"""
        notes = self._entries_by_horse.get(horse_id, [])
        active: list[tuple[float, VisualNoteEntry]] = []
        for n in notes:
            w = compute_time_decay_weight(n.note_date, target_race_date, self.config)
            if w > 0.0:
                active.append((w, n))
        if not active:
            return {"active": False, "weight": 0.0, "summary": None, "target_conditions": None}
        active.sort(key=lambda x: (x[1].note_date, x[0]), reverse=True)
        w, latest = active[0]
        return {
            "active": True,
            "weight": w,
            "note_date": latest.note_date,
            "summary": latest.memo or "映像定性メモあり",
            "trouble_score": latest.trouble_score,
            "wide_loss_score": latest.wide_loss_score,
            "spare_energy_score": latest.spare_energy_score,
            "target_conditions": latest.target_conditions.model_dump(),
        }

    def evaluate_condition_match(
        self,
        horse_id: str,
        target_race_date: str,
        venue_name: str,
        surface: str,
        distance: Optional[int],
        track_condition: Optional[str],
        expected_pace: Optional[str] = None,
    ) -> dict[str, Any]:
        """登録済み映像メモの狙い目条件と今回レース条件の一致度を判定する（ディケイ＆リーク防止厳守）。"""
        notes = self._entries_by_horse.get(horse_id, [])
        best_result: dict[str, Any] = {
            "matched": False,
            "match_boost_score": 0.0,
            "matched_reasons": [],
            "tags": [],
            "memo": None,
            "has_positive_visual_flag": False,
            "decay_weight": 0.0,
        }

        pace_upper = (expected_pace or "").upper()
        for n in notes:
            w = compute_time_decay_weight(n.note_date, target_race_date, self.config)
            if w <= 0.0:
                continue

            pos_signal = max(n.trouble_score, n.wide_loss_score, n.spare_energy_score, n.bias_against_score)
            has_pos = pos_signal >= 1.0 and n.negative_flag_score < 2.0
            if has_pos and w >= best_result["decay_weight"]:
                best_result["has_positive_visual_flag"] = True
                best_result["decay_weight"] = max(best_result["decay_weight"], w)
                if not best_result["memo"]:
                    best_result["memo"] = n.memo or "前走映像で不利・余力あり"

            cond = n.target_conditions
            if not cond.has_any_constraint() and not cond.tags:
                if pos_signal >= 1.5 and n.negative_flag_score < 1.5:
                    score = round(min(0.6 * w, 0.8), 4)
                    if score > best_result["match_boost_score"]:
                        best_result = {
                            "matched": True,
                            "match_boost_score": score,
                            "matched_reasons": [f"L2映像メモ高評価({n.memo or '不利/余力残し'})"],
                            "tags": list(cond.tags),
                            "memo": n.memo or "L2映像メモ特注",
                            "has_positive_visual_flag": True,
                            "decay_weight": w,
                        }
                continue

            matched_parts: list[str] = []
            ok = True
            if cond.venues:
                if venue_name in cond.venues:
                    matched_parts.append(f"競馬場一致({venue_name})")
                else:
                    ok = False
            if ok and cond.surfaces:
                if surface in cond.surfaces:
                    matched_parts.append(f"コース一致({'芝' if surface == 'turf' else 'ダート'})")
                else:
                    ok = False
            if ok and cond.distance_min is not None:
                if distance is not None and distance >= cond.distance_min:
                    matched_parts.append(f"距離>={cond.distance_min}m")
                else:
                    ok = False
            if ok and cond.distance_max is not None:
                if distance is not None and distance <= cond.distance_max:
                    matched_parts.append(f"距離<={cond.distance_max}m")
                else:
                    ok = False
            if ok and cond.track_conditions:
                if track_condition and track_condition in cond.track_conditions:
                    matched_parts.append(f"馬場一致({track_condition})")
                else:
                    ok = False
            if ok and cond.expected_pace and cond.expected_pace.upper() != "ANY":
                want = cond.expected_pace.upper()
                if want in pace_upper:
                    matched_parts.append(f"展開一致({want})")
                else:
                    ok = False

            if ok and (matched_parts or cond.tags):
                if n.negative_flag_score >= 2.0:
                    continue
                score = round(min(1.0 * w, 1.0), 4)
                if score > best_result["match_boost_score"]:
                    best_result = {
                        "matched": True,
                        "match_boost_score": score,
                        "matched_reasons": matched_parts or [f"L2タグ({','.join(cond.tags)})"],
                        "tags": list(cond.tags),
                        "memo": n.memo or "狙い目条件一致",
                        "has_positive_visual_flag": True,
                        "decay_weight": w,
                    }

        return best_result
