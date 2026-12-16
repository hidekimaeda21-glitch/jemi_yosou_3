"""JRA全10競馬場のコースプロファイル＆リークゼロ経験的枠順バイアス推定器（Layer 4専用）。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CourseProfile:
    venue_code: str
    venue_name: str
    straight_length_m: float
    compactness: float  # 0.0(超大箱) 〜 1.0(極小回り)
    has_steep_hill: bool
    turf_inner_draw_adv: float  # 芝での内枠有利度（正=内有利）
    dirt_outer_draw_adv: float  # ダートでの外枠有利度（正=外有利・砂被り回避）
    front_bias_base: float  # 小回り前残り基礎傾向（正=前有利、負=差し有利）


# JRA全10競馬場の物理コース特性マスタ
JRA_COURSE_PROFILES: dict[str, CourseProfile] = {
    "01": CourseProfile("01", "札幌", 266.0, 0.85, False, 0.65, 0.35, 0.35),
    "02": CourseProfile("02", "函館", 262.0, 0.90, False, 0.70, 0.30, 0.40),
    "03": CourseProfile("03", "福島", 292.0, 0.85, False, 0.65, 0.35, 0.35),
    "04": CourseProfile("04", "新潟", 500.0, 0.25, False, 0.20, 0.45, -0.25),
    "05": CourseProfile("05", "東京", 525.0, 0.10, False, 0.25, 0.40, -0.35),
    "06": CourseProfile("06", "中山", 310.0, 0.80, True, 0.75, 0.35, 0.35),
    "07": CourseProfile("07", "中京", 412.0, 0.40, True, 0.40, 0.30, -0.05),
    "08": CourseProfile("08", "京都", 380.0, 0.45, False, 0.50, 0.35, 0.05),
    "09": CourseProfile("09", "阪神", 420.0, 0.35, True, 0.45, 0.40, -0.10),
    "10": CourseProfile("10", "小倉", 293.0, 0.90, False, 0.70, 0.30, 0.40),
}

DEFAULT_COURSE_PROFILE = CourseProfile("00", "標準", 360.0, 0.50, False, 0.45, 0.35, 0.05)


def get_course_profile(venue_code: str) -> CourseProfile:
    return JRA_COURSE_PROFILES.get(str(venue_code).zfill(2), DEFAULT_COURSE_PROFILE)


def frame_group(frame_num: Optional[int]) -> str:
    """枠番を内(1-3)・中(4-5)・外(6-8)の3群へ集約する。"""
    if frame_num is None:
        return "mid"
    if frame_num <= 3:
        return "inner"
    if frame_num <= 5:
        return "mid"
    return "outer"


class EmpiricalTrackBiasTable:
    """学習期間（テスト日より厳密に前）の確定レースのみからコース×馬場×枠群の経験バイアスを推定する。

    出力はベイズ平滑化された対数オッズ偏差（平均0付近）であり、Layer 4 MC試走の枠順成分に使用する。
    """

    def __init__(self, prior_strength: float = 80.0) -> None:
        self.prior_strength = prior_strength
        self._bias: dict[tuple[str, str, str], float] = {}
        self._global_place_rate: float = 0.23

    def fit(self, train_entries_df: pd.DataFrame) -> "EmpiricalTrackBiasTable":
        """train_entries_df は必ずテスト期間より前の確定データのみを渡すこと。"""
        self._bias.clear()
        if train_entries_df.empty:
            return self

        valid = train_entries_df.dropna(subset=["frame_num", "finish_pos", "venue_code", "surface"]).copy()
        if valid.empty:
            return self

        valid["is_place"] = (valid["finish_pos"] <= 3).astype(int)
        valid["fg"] = valid["frame_num"].astype(int).map(frame_group)
        self._global_place_rate = float(valid["is_place"].mean())

        # (venue_code, surface) ごとの平均複勝率と各枠群の複勝率を比較
        by_vs: dict[tuple[str, str], tuple[int, int]] = defaultdict(lambda: (0, 0))
        by_vs_fg: dict[tuple[str, str, str], tuple[int, int]] = defaultdict(lambda: (0, 0))

        for row in valid.itertuples(index=False):
            v = str(row.venue_code).zfill(2)
            s = str(row.surface)
            fg = str(row.fg)
            hit = int(row.is_place)
            h0, n0 = by_vs[(v, s)]
            by_vs[(v, s)] = (h0 + hit, n0 + 1)
            h1, n1 = by_vs_fg[(v, s, fg)]
            by_vs_fg[(v, s, fg)] = (h1 + hit, n1 + 1)

        for (v, s, fg), (hits, trials) in by_vs_fg.items():
            base_h, base_n = by_vs[(v, s)]
            base_rate = (base_h + 20.0 * self._global_place_rate) / (base_n + 20.0)
            smoothed = (hits + self.prior_strength * base_rate) / (trials + self.prior_strength)
            # 基準複勝率との対数比率をバイアス値として保持
            ratio = np.log(np.clip(smoothed, 0.02, 0.95) / np.clip(base_rate, 0.02, 0.95))
            self._bias[(v, s, fg)] = float(np.clip(ratio, -0.35, 0.35))

        return self

    def get_draw_bias(self, venue_code: str, surface: str, frame_num: Optional[int]) -> float:
        """物理プロファイルと学習期間データ由来の経験枠順バイアスを統合して返す。"""
        v = str(venue_code).zfill(2)
        prof = get_course_profile(v)
        f = int(frame_num) if frame_num is not None else 4
        # 枠番 1..8 を [-1.0(最内), +1.0(最外)] へ正規化
        norm_frame = (f - 4.5) / 3.5

        if surface == "turf":
            # 芝は内枠ほど距離ロス少（norm_frame が負ならプラス）
            structural = -norm_frame * prof.turf_inner_draw_adv * 0.25
        elif surface == "dirt":
            # ダートは外枠が砂被り回避でやや有利だが、極端な小回り大外は距離ロスあり
            structural = norm_frame * prof.dirt_outer_draw_adv * 0.20
        else:
            structural = 0.0

        empirical = self._bias.get((v, surface, frame_group(frame_num)), 0.0)
        return float(0.5 * structural + 0.5 * empirical)
