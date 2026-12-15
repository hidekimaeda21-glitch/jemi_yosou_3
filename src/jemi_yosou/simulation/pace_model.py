"""Layer 4専用：過去通過順位からの先行力・脚質抽出および展開ペース生成モデル。

絶対ルール：
- ここで算出される脚質（l4_running_style）および先行力（l4_early_speed_index）は
  Layer 4（1,000回MC試走）の専用変数であり、Layer 1〜3へは一切投入しない。
- 未来リーク防止のため、必ず対象レース開催日より厳密に前（`run_date < race_date`）の
  過去走通過順位のみから算出する。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from jemi_yosou.db.repository import DatabaseRepository


@dataclass(frozen=True)
class RunnerPositionProfile:
    horse_id: str
    early_speed_index: float  # 0.0(極端な逃げ) 〜 1.0(最後方追込)
    running_style: str  # NIGE / SENKO / SASHI / OIKOMI
    sample_runs: int


def parse_early_position_ratio(corner_positions: Optional[str], field_size: Optional[int]) -> Optional[float]:
    """通過順位文字列（例: '3-3-2-2'）の序盤（1〜2角）から相対位置 [0.0, 1.0] を算出する。"""
    if not corner_positions:
        return None
    parts = [int(p) for p in str(corner_positions).split("-") if p.strip().isdigit()]
    if not parts:
        return None
    # 1角・2角（コーナー2つ以下なら先頭）の平均通過順位
    early_pos = float(np.mean(parts[:2])) if len(parts) >= 2 else float(parts[0])
    fs = float(field_size) if (field_size and field_size >= 2) else max(14.0, early_pos + 2.0)
    ratio = (early_pos - 1.0) / max(fs - 1.0, 1.0)
    return float(np.clip(ratio, 0.0, 1.0))


def classify_running_style(early_speed_index: float) -> str:
    """相対先行位置 [0, 1] から4脚質を分類する。"""
    if early_speed_index <= 0.18:
        return "NIGE"
    if early_speed_index <= 0.40:
        return "SENKO"
    if early_speed_index <= 0.68:
        return "SASHI"
    return "OIKOMI"


class Layer4PositionExtractor:
    """SQLite（race_entries + horse_past_runs）からリークゼロで各馬のL4先行力・脚質を抽出する。"""

    def __init__(self, repo: DatabaseRepository) -> None:
        self.repo = repo
        # horse_id -> list[(run_date, early_ratio)]
        self._history_by_horse: dict[str, list[tuple[str, float]]] = {}
        self._loaded = False

    def load_all(self) -> None:
        """全馬の通過順位履歴をロードする（参照時は必ず run_date < target_race_date でフィルタ）。"""
        merged: dict[str, dict[str, float]] = defaultdict(dict)
        with self.repo.connect() as conn:
            # 1) 補完過去走（shutuba_past.html 由来）
            for r in conn.execute(
                """
                SELECT horse_id, run_date, corner_positions, field_size
                FROM horse_past_runs
                WHERE corner_positions IS NOT NULL;
                """
            ).fetchall():
                ratio = parse_early_position_ratio(r["corner_positions"], r["field_size"])
                if ratio is not None:
                    merged[r["horse_id"]][r["run_date"]] = ratio

            # 2) DB内確定レース（race_entries）
            for r in conn.execute(
                """
                SELECT e.horse_id, r.race_date AS run_date, e.corner_positions, r.field_size
                FROM race_entries e
                JOIN races r ON e.race_id = r.race_id
                WHERE r.is_finished = 1 AND e.corner_positions IS NOT NULL;
                """
            ).fetchall():
                ratio = parse_early_position_ratio(r["corner_positions"], r["field_size"])
                if ratio is not None:
                    merged[r["horse_id"]][r["run_date"]] = ratio

        self._history_by_horse = {
            hid: sorted(by_date.items(), key=lambda x: x[0], reverse=True) for hid, by_date in merged.items()
        }
        self._loaded = True

    def get_profile(self, horse_id: str, target_race_date: str) -> RunnerPositionProfile:
        """厳密に target_race_date より前（<）の直近5走から先行力・脚質を算出する。"""
        if not self._loaded:
            self.load_all()
        hist = self._history_by_horse.get(horse_id, [])
        valid = [ratio for d, ratio in hist if d < target_race_date][:5]
        if not valid:
            return RunnerPositionProfile(
                horse_id=horse_id, early_speed_index=0.50, running_style="SASHI", sample_runs=0
            )

        # 直近走ほど重みを高く（0.35, 0.25, 0.18, 0.12, 0.10）
        weights = np.array([0.35, 0.25, 0.18, 0.12, 0.10][: len(valid)], dtype=float)
        weights /= weights.sum()
        idx_val = float(np.dot(valid, weights))
        return RunnerPositionProfile(
            horse_id=horse_id,
            early_speed_index=round(idx_val, 4),
            running_style=classify_running_style(idx_val),
            sample_runs=len(valid),
        )


def sample_pace_regimes(
    early_speed_indices: np.ndarray,
    n_trials: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """出走メンバーの先行力分布から、n_trials 回の連続ペース指数 Z_pace を確率生成する。

    - Z_pace > +0.65: HIGH（ハイペース）
    - -0.65 <= Z_pace <= +0.65: MIDDLE（ミドルペース）
    - Z_pace < -0.65: SLOW（スローペース）
    """
    n_horses = max(len(early_speed_indices), 1)
    n_nige = int(np.sum(early_speed_indices <= 0.18))
    n_senko = int(np.sum((early_speed_indices > 0.18) & (early_speed_indices <= 0.40)))

    # 逃げ馬が2頭以上 or 先行馬比率が高いほどハイペース寄り、逃げ馬0〜1頭＆先行少なければスロー寄り
    front_ratio = (n_nige * 1.5 + n_senko * 0.7) / n_horses
    # 標準 front_ratio ≈ 0.32 を 0.0 中心へマッピング
    pace_mean = float(np.clip((front_ratio - 0.32) * 3.5 + (n_nige - 1.2) * 0.25, -1.3, 1.3))
    pace_std = 0.75

    z_pace = rng.normal(loc=pace_mean, scale=pace_std, size=n_trials)
    p_slow = float(np.mean(z_pace < -0.65))
    p_high = float(np.mean(z_pace > 0.65))
    p_mid = float(max(0.0, 1.0 - p_slow - p_high))

    if p_high >= 0.42:
        expected_label = "HIGH"
    elif p_slow >= 0.42:
        expected_label = "SLOW"
    elif pace_mean > 0.20:
        expected_label = "MIDDLE_HIGH"
    elif pace_mean < -0.20:
        expected_label = "MIDDLE_SLOW"
    else:
        expected_label = "MIDDLE"

    summary = {
        "n_trials": n_trials,
        "n_nige": n_nige,
        "n_senko": n_senko,
        "pace_mean_index": round(pace_mean, 4),
        "expected_pace": expected_label,
        "pace_distribution": {
            "SLOW": round(p_slow, 4),
            "MIDDLE": round(p_mid, 4),
            "HIGH": round(p_high, 4),
        },
    }
    return z_pace, summary
