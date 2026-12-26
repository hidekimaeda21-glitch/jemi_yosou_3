"""WIN5専用エンジン（Layer 4最終1着確率特化・予算別プリセット大域最適化）。

5レースの選択頭数 (k1, k2, k3, k4, k5) に対して、
  総点数 k1 * k2 * k3 * k4 * k5 <= max_points
の制約下で 5レース完全的中確率 prod_j(sum_{i=1..kj} P_final_win(j, i)) を
厳密大域最適化するフォーメーションを自動算出する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from typing import Any, Optional


@dataclass(frozen=True)
class Win5PresetSpec:
    key: str
    label: str
    short_label: str
    max_points: int
    unit_yen: int = 100


DEFAULT_WIN5_PRESET_KEY: str = "middle"

DEFAULT_WIN5_PRESETS: tuple[Win5PresetSpec, ...] = (
    Win5PresetSpec("ultra_light", "超省エネ (最大8点)", "超省エネ", 8, 100),
    Win5PresetSpec("light", "省エネ (最大16点)", "省エネ", 16, 100),
    Win5PresetSpec("entry", "ライト (最大24点)", "ライト", 24, 100),
    Win5PresetSpec("middle", "ミドル (最大32点)", "ミドル", 32, 100),
    Win5PresetSpec("standard", "標準 (最大48点)", "標準", 48, 100),
    Win5PresetSpec("semi_high", "準勝負 (最大64点)", "準勝負", 64, 100),
    Win5PresetSpec("high", "勝負 (最大96点)", "勝負", 96, 100),
)

# 旧3段階キーとの後方互換エイリアス（compact -> light, aggressive -> high）
WIN5_PRESET_ALIASES: dict[str, str] = {
    "compact": "light",
    "aggressive": "high",
}


def resolve_win5_preset_key(preset_key: str) -> str:
    """旧プリセットキー（compact / aggressive）を含めて正規キーへ解決する。"""
    key = preset_key.strip()
    return WIN5_PRESET_ALIASES.get(key, key)


def compute_market_fallback_win_probs(
    horse_nums: list[int],
    tansho_odds: dict[int, float],
) -> dict[int, float]:
    """単勝オッズから控除率（オーバーラウンド）を除去・正規化した市場勝率を返す。

    障害レースなど平地AIモデル対象外のWIN5対象レースにおけるフォールバック勝率算出専用。
    """
    if not horse_nums:
        return {}

    valid_raws: dict[int, float] = {}
    missing_nums: list[int] = []
    for hn in horse_nums:
        raw_val = tansho_odds.get(hn)
        if raw_val is None:
            raw_val = tansho_odds.get(str(hn))  # type: ignore[arg-type]
        try:
            odds = float(raw_val or 0.0)
        except (TypeError, ValueError):
            odds = 0.0
        if odds > 1.0:
            valid_raws[int(hn)] = 1.0 / odds
        else:
            missing_nums.append(int(hn))

    if not valid_raws:
        uniform = 1.0 / len(horse_nums)
        return {int(hn): uniform for hn in horse_nums}

    raw_probs: dict[int, float] = dict(valid_raws)
    if missing_nums:
        known_sum = sum(valid_raws.values())
        tail_cap = max(min(valid_raws.values()) * 0.5, 0.001)
        if known_sum < 1.0:
            fill_p = max(min((1.0 - known_sum) / len(missing_nums), tail_cap), 0.001)
        else:
            fill_p = tail_cap
        for hn in missing_nums:
            raw_probs[hn] = fill_p

    total = sum(raw_probs.values())
    if total <= 0.0:
        uniform = 1.0 / len(horse_nums)
        return {int(hn): uniform for hn in horse_nums}
    return {int(hn): raw_probs[int(hn)] / total for hn in horse_nums}


def _optimize_leg_counts(
    leg_sorted_probs: list[list[float]],
    max_points: int,
    max_per_leg: int = 6,
    expected_legs: int = 5,
) -> tuple[list[int], float]:
    """制約 prod(k_j) <= max_points の下で5レース完全的中確率を最大化する頭数配分を厳密算出する。"""
    n_legs = len(leg_sorted_probs)
    if n_legs == 0 or (expected_legs > 0 and n_legs != expected_legs):
        return [], 0.0

    clamped_max_points = max(1, int(max_points))

    # 各レースの累積1着確率テーブル cum[leg][k-1] = 上位k頭の1着確率和
    cum_probs: list[list[float]] = []
    max_ks: list[int] = []
    for probs in leg_sorted_probs:
        limit = min(max_per_leg, len(probs))
        if limit == 0:
            return [], 0.0
        c = []
        running = 0.0
        for p in probs[:limit]:
            running += max(float(p), 1e-6)
            c.append(min(running, 1.0))
        cum_probs.append(c)
        max_ks.append(limit)

    best_counts = [1] * n_legs
    best_hit_prob = -1.0
    best_points = 1

    # 6^5 = 7,776 通り以下なので 1ms 未満で厳密大域最適解が求まる
    for ks in product(*(range(1, m + 1) for m in max_ks)):
        pts = 1
        for k in ks:
            pts *= k
        if pts > clamped_max_points:
            continue
        hit_p = 1.0
        for leg_i, k in enumerate(ks):
            hit_p *= cum_probs[leg_i][k - 1]
        # 的中確率最大（同率なら点数が少ない方が効率的）
        if hit_p > best_hit_prob + 1e-12 or (abs(hit_p - best_hit_prob) <= 1e-12 and pts < best_points):
            best_hit_prob = hit_p
            best_counts = list(ks)
            best_points = pts

    return best_counts, max(best_hit_prob, 0.0)


def optimize_win5_for_max_points(
    legs: list[dict[str, Any]],
    max_points: int,
    max_per_leg: int = 6,
    unit_yen: int = 100,
    label: Optional[str] = None,
    short_label: Optional[str] = None,
    expected_legs: int = 5,
) -> dict[str, Any]:
    """win5.json の legs 配列から、任意の上限点数（1〜96点）の厳密大域最適フォーメーションを算出する。"""
    clamped = max(1, min(int(max_points), 96))
    if expected_legs > 0 and len(legs) != expected_legs:
        return {
            "label": label or f"カスタム（最大{clamped}点）",
            "short_label": short_label or "カスタム",
            "max_points": clamped,
            "budget_yen": 0,
            "points": 0,
            "counts_per_leg": [],
            "selections": [],
            "est_hit_prob": 0.0,
        }

    leg_sorted_probs: list[list[float]] = []
    leg_sorted_nums: list[list[int]] = []

    for leg in legs[:5]:
        cands = sorted(
            leg.get("candidates", []),
            key=lambda c: float(c.get("l4_final_win_prob", 0.0)),
            reverse=True,
        )
        leg_sorted_probs.append([float(c.get("l4_final_win_prob", 0.0)) for c in cands])
        leg_sorted_nums.append([int(c["horse_num"]) for c in cands])

    counts, est_hit_prob = _optimize_leg_counts(
        leg_sorted_probs=leg_sorted_probs,
        max_points=clamped,
        max_per_leg=max_per_leg,
        expected_legs=expected_legs,
    )
    selections: list[list[int]] = []
    points = 1 if counts else 0
    for leg_i, k in enumerate(counts):
        sel = sorted(leg_sorted_nums[leg_i][:k])
        selections.append(sel)
        points *= len(sel)

    return {
        "label": label or f"カスタム（最大{clamped}点）",
        "short_label": short_label or "カスタム",
        "max_points": clamped,
        "budget_yen": int(points * unit_yen),
        "points": int(points),
        "counts_per_leg": counts,
        "selections": selections,
        "est_hit_prob": round(float(est_hit_prob), 5),
    }


def _format_incomplete_reason(leg_count: int, missing_legs: list[dict[str, Any]]) -> str:
    """5レース未充足時の分かりやすい日本語理由メッセージを生成する。"""
    if missing_legs:
        parts: list[str] = []
        for m in missing_legs:
            venue = str(m.get("venue") or "")
            race_no = m.get("race_no")
            rno_txt = f"{race_no}R " if race_no else ""
            rname = str(m.get("race_name") or m.get("race_id") or "不明レース")
            reason = str(m.get("reason") or "対象外")
            parts.append(f"{venue}{rno_txt}{rname}（{reason}）")
        return f"WIN5対象5レース未充足（{leg_count}/5レース）のため買い目生成を安全停止しました。欠落: " + " / ".join(
            parts
        )
    shortfall = max(0, 5 - leg_count)
    return (
        f"WIN5対象5レースのうち{leg_count}レースのみのため買い目生成を安全停止しました（不足{shortfall}レース）。"
    )


def build_win5_payload(
    target_date: str,
    win5_race_objects: list[dict[str, Any]],
    preset_specs: Optional[tuple[Win5PresetSpec, ...]] = None,
    prediction_mode: str = "PRODUCTION",
    is_production: bool = True,
    missing_legs: Optional[list[dict[str, Any]]] = None,
    incomplete_reason: Optional[str] = None,
) -> dict[str, Any]:
    """WIN5対象5レースの予測結果から buy_sokupat_jemi2/3 完全互換の win5.json ペイロードを生成する。"""
    specs = preset_specs or DEFAULT_WIN5_PRESETS

    # 発走時刻昇順（同時刻なら race_no -> venue_code 昇順）で5レースを整列
    ordered = sorted(
        win5_race_objects,
        key=lambda r: (str(r.get("start_time") or "99:99"), int(r.get("race_no", 0)), str(r.get("race_id", ""))),
    )

    legs: list[dict[str, Any]] = []
    for idx, r in enumerate(ordered[:5], start=1):
        horses = sorted(
            r.get("horses", []),
            key=lambda h: float(h.get("l4_final_win_prob", 0.0)),
            reverse=True,
        )
        candidates = [
            {
                "horse_num": int(h["horse_num"]),
                "frame_num": h.get("frame_num"),
                "horse_name": h.get("horse_name", ""),
                "jockey_name": h.get("jockey_name", ""),
                "l4_final_win_prob": round(float(h.get("l4_final_win_prob", 0.0)), 5),
                "l3_base_win_prob": round(float(h.get("l3_base_win_prob", 0.0)), 5),
                "win_odds": float(h.get("win_odds") or 0.0),
                "win_ev": round(float(h.get("win_ev") or 0.0), 4),
                "running_style": h.get("running_style", "SASHI"),
            }
            for h in horses[:8]
        ]

        prob_source = str(r.get("prob_source") or "flat_l4_model")
        is_obstacle_fallback = bool(
            prob_source == "market_fallback_obstacle" or str(r.get("surface") or "") == "obstacle"
        )
        prob_source_label = str(
            r.get("prob_source_label")
            or ("障害戦・オッズ基準フォールバック" if is_obstacle_fallback else "")
        )

        legs.append(
            {
                "leg_index": idx,
                "race_id": str(r["race_id"]),
                "race_date": str(r["race_date"]),
                "race_no": int(r["race_no"]),
                "race_num": int(r["race_no"]),
                "venue": str(r["venue"]),
                "race_name": str(r["race_name"]),
                "start_time": str(r.get("start_time") or ""),
                "surface": str(r.get("surface") or ""),
                "distance": r.get("distance"),
                "prob_source": prob_source,
                "prob_source_label": prob_source_label,
                "is_obstacle_fallback": is_obstacle_fallback,
                "candidates": candidates,
            }
        )

    missing_list = list(missing_legs or [])
    is_complete = len(legs) == 5 and all(len(leg.get("candidates") or []) > 0 for leg in legs)

    presets: dict[str, Any] = {}
    if is_complete:
        status = "COMPLETE"
        reason: Optional[str] = None
        for spec in specs:
            presets[spec.key] = optimize_win5_for_max_points(
                legs=legs,
                max_points=spec.max_points,
                unit_yen=spec.unit_yen,
                label=spec.label,
                short_label=spec.short_label,
                expected_legs=5,
            )
        default_key = DEFAULT_WIN5_PRESET_KEY if DEFAULT_WIN5_PRESET_KEY in presets else next(iter(presets), "")
    else:
        status = "INCOMPLETE_WIN5"
        reason = incomplete_reason or _format_incomplete_reason(len(legs), missing_list)
        default_key = ""

    return {
        "schema_version": "3.0",
        "prediction_mode": prediction_mode,
        "is_production_prediction": is_production,
        "target_date": target_date,
        "race_date": target_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "is_complete_win5": is_complete,
        "status": status,
        "incomplete_reason": reason,
        "missing_legs": missing_list,
        "default_preset": default_key,
        "preset_order": [spec.key for spec in specs],
        "legs": legs,
        "presets": presets,
    }
