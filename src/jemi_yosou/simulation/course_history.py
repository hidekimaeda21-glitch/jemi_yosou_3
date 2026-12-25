"""Layer 4専用：過去同条件レースの決まり手・展開パターン照合＆馬別展開逆転証拠抽出（リークゼロ）。

絶対ルール：
- すべての集計は対象レース開催日より厳密に前（`race_date < target_race_date`）の確定レースのみを参照する。
- Layer 1〜3の特徴量には一切入れず、Layer 4 1,000回MC試走および買い目戦略層（穴馬ヒモ抽出）でのみ使用する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.simulation.pace_model import parse_early_position_ratio


@dataclass(frozen=True)
class CoursePacePattern:
    venue_code: str
    venue_name: str
    surface: str
    distance: Optional[int]
    track_condition: Optional[str]
    sample_races: int
    pattern_code: str  # HIGH_PACE_ATTRITION / SLOW_PACE_FRONT / BALANCED
    pattern_label: str  # 日本語ラベル
    front_top3_rate: float  # 3着内馬のうち先行(1〜2角通過率<=0.40)の比率
    closer_top3_rate: float  # 3着内馬のうち差し・追込(通過率>0.40)の比率
    upset_closer_rate: float  # 3着内に単勝15倍以上の差し・追込穴馬が突っ込んだレース比率
    attrition_index: float  # 0.0(極端前残り) 〜 1.0(極端ハイペース消耗差し決着)
    summary_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue_code": self.venue_code,
            "venue_name": self.venue_name,
            "surface": self.surface,
            "distance": self.distance,
            "track_condition": self.track_condition,
            "sample_races": self.sample_races,
            "pattern_code": self.pattern_code,
            "pattern_label": self.pattern_label,
            "front_top3_rate": round(self.front_top3_rate, 4),
            "closer_top3_rate": round(self.closer_top3_rate, 4),
            "upset_closer_rate": round(self.upset_closer_rate, 4),
            "attrition_index": round(self.attrition_index, 4),
            "summary_text": self.summary_text,
        }


@dataclass(frozen=True)
class HorseReversalEvidence:
    horse_id: str
    same_cond_fast3f_count: int  # 同コースまたは同距離帯での上がり3F 1〜2位実績回数
    same_cond_top2_count: int  # 同コースまたは同距離帯での連対(1〜2着)実績回数
    prev_loss_fast3f: bool  # 前走4着以下だが上がり3F 1〜2位（最速・次点）
    prev_slow_stuck_closer: bool  # 前走後方待機(通過率>0.55)で4着以下だが上がり上位（脚余し敗退）
    prev_finish_pos: Optional[int]
    prev_last3f_rank: Optional[int]
    best_same_cond_last3f_rank: Optional[int]

    @property
    def has_same_cond_backing(self) -> bool:
        """単なる大穴を除外するための同条件能力裏付け（連対実績または上がり上位実績1回以上）。"""
        return self.same_cond_top2_count >= 1 or self.same_cond_fast3f_count >= 1


def _going_band(track_condition: Optional[str]) -> str:
    if track_condition == "良":
        return "good"
    if track_condition in {"稍重", "重", "不良"}:
        return "soft"
    return "any"


class CoursePaceHistoryAnalyzer:
    """SQLiteの過去確定レース（< target_race_date）から同条件の決まり手・展開傾向を分類・照合する。"""

    def __init__(self, repo: DatabaseRepository) -> None:
        self.repo = repo
        self._rows_by_venue_surface: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._loaded = False

    def load_all(self) -> None:
        """確定済み3着内×コーナー通過順位ありレコードを (venue_code, surface) キーへ一括プリロードする。"""
        by_vs: dict[tuple[str, str], list[dict[str, Any]]] = {}
        with self.repo.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.race_id, r.race_date, r.venue_code, r.surface, r.distance,
                    r.field_size, r.track_condition,
                    e.finish_pos, e.corner_positions, e.win_odds
                FROM race_entries e
                JOIN races r ON e.race_id = r.race_id
                WHERE r.is_finished = 1
                  AND e.finish_pos IS NOT NULL
                  AND e.finish_pos <= 3
                  AND e.corner_positions IS NOT NULL;
                """
            ).fetchall()
        for r in rows:
            vc = str(r["venue_code"] or "").zfill(2)
            sf = str(r["surface"] or "unknown")
            by_vs.setdefault((vc, sf), []).append(
                {
                    "race_id": str(r["race_id"]),
                    "race_date": str(r["race_date"]),
                    "distance": int(r["distance"]) if r["distance"] is not None else None,
                    "field_size": r["field_size"],
                    "track_condition": r["track_condition"],
                    "finish_pos": r["finish_pos"],
                    "corner_positions": r["corner_positions"],
                    "win_odds": r["win_odds"],
                }
            )
        self._rows_by_venue_surface = by_vs
        self._loaded = True

    def _ensure_preloaded(self) -> None:
        if not self._loaded:
            self.load_all()

    def analyze_course_pattern(
        self,
        target_race_date: str,
        venue_code: str,
        venue_name: str,
        surface: str,
        distance: Optional[int],
        track_condition: Optional[str],
    ) -> CoursePacePattern:
        """対象レースと同条件（競馬場・芝ダ・距離±200m・馬場状態）の過去傾向をリークゼロ集計する。"""
        self._ensure_preloaded()
        dist_lo = (distance - 200) if distance else 1000
        dist_hi = (distance + 200) if distance else 3600
        going_b = _going_band(track_condition)
        vc = str(venue_code).zfill(2)

        # プリロード済み配列から厳密に race_date < target_race_date かつ距離帯一致のみ抽出
        rows = [
            r
            for r in self._rows_by_venue_surface.get((vc, surface), [])
            if r["race_date"] < target_race_date
            and r["distance"] is not None
            and dist_lo <= r["distance"] <= dist_hi
        ]

        # 馬場帯一致を優先抽出（8レース以上あれば馬場帯一致のみで集計）
        if going_b != "any":
            going_rows = [r for r in rows if _going_band(r["track_condition"]) == going_b]
            if len({r["race_id"] for r in going_rows}) >= 8:
                rows = going_rows

        race_ids = {r["race_id"] for r in rows}
        n_races = len(race_ids)
        if n_races < 3:
            return CoursePacePattern(
                venue_code=str(venue_code).zfill(2),
                venue_name=venue_name,
                surface=surface,
                distance=distance,
                track_condition=track_condition,
                sample_races=n_races,
                pattern_code="BALANCED",
                pattern_label="標準（過去同条件サンプル少）",
                front_top3_rate=0.50,
                closer_top3_rate=0.50,
                upset_closer_rate=0.15,
                attrition_index=0.50,
                summary_text=f"同条件過去{n_races}R：サンプル少のため標準傾向を適用",
            )

        front_cnt = 0
        closer_cnt = 0
        upset_closer_races: set[str] = set()

        for r in rows:
            ratio = parse_early_position_ratio(r["corner_positions"], r["field_size"])
            if ratio is None:
                continue
            if ratio <= 0.40:
                front_cnt += 1
            else:
                closer_cnt += 1
                if r["win_odds"] is not None and float(r["win_odds"]) >= 15.0:
                    upset_closer_races.add(str(r["race_id"]))

        total_top3 = max(front_cnt + closer_cnt, 1)
        front_rate = front_cnt / total_top3
        closer_rate = closer_cnt / total_top3
        upset_rate = len(upset_closer_races) / max(n_races, 1)

        # 消耗戦差し指数（差し比率 + 穴差し発生率から算出）
        attrition_idx = float(np.clip(0.75 * closer_rate + 0.25 * min(upset_rate * 2.0, 1.0), 0.0, 1.0))

        surf_jp = "芝" if surface == "turf" else ("ダート" if surface == "dirt" else surface)
        dist_jp = f"{distance}m" if distance else ""

        if closer_rate >= 0.56 or (closer_rate >= 0.52 and upset_rate >= 0.25):
            code = "HIGH_PACE_ATTRITION"
            label = "ハイペース消耗戦・差し台頭傾向"
            summary = (
                f"{venue_name}{surf_jp}{dist_jp} 過去{n_races}R: 差し3着内率{closer_rate * 100:.0f}%・"
                f"穴差し発生率{upset_rate * 100:.0f}%（前潰れ時の差し逆転警戒）"
            )
        elif front_rate >= 0.56:
            code = "SLOW_PACE_FRONT"
            label = "スロー前残り・先行イン有利傾向"
            summary = (
                f"{venue_name}{surf_jp}{dist_jp} 過去{n_races}R: 先行3着内率{front_rate * 100:.0f}% "
                f"（先行・インコース粘り込み優勢）"
            )
        else:
            code = "BALANCED"
            label = "バランス型（展開次第で逆転あり）"
            summary = (
                f"{venue_name}{surf_jp}{dist_jp} 過去{n_races}R: 先行{front_rate * 100:.0f}% / "
                f"差し{closer_rate * 100:.0f}%（穴差し率{upset_rate * 100:.0f}%）"
            )

        return CoursePacePattern(
            venue_code=str(venue_code).zfill(2),
            venue_name=venue_name,
            surface=surface,
            distance=distance,
            track_condition=track_condition,
            sample_races=n_races,
            pattern_code=code,
            pattern_label=label,
            front_top3_rate=front_rate,
            closer_top3_rate=closer_rate,
            upset_closer_rate=upset_rate,
            attrition_index=attrition_idx,
            summary_text=summary,
        )


class HorseReversalEvidenceExtractor:
    """厳密に `< target_race_date` の過去走から、同条件上がり1〜2位・連対実績・前走脚余し敗退を抽出する。"""

    def __init__(self, repo: DatabaseRepository) -> None:
        self.repo = repo
        # キャッシュ：race_id -> {horse_id: last_3f_rank}
        self._l3f_rank_cache: dict[str, dict[str, int]] = {}
        # 一括プリロード：horse_id -> [(run_date, run_dict), ...]（確定race_entries優先で重複排除済み）
        self._runs_by_horse: dict[str, list[dict[str, Any]]] = {}
        self._loaded = False

    def load_all(self) -> None:
        """全馬の過去走と確定済みレース内上がり3F順位を1トランザクションで一括プリロードする（N+1完全解消）。"""
        l3f_by_race: dict[str, list[tuple[str, float]]] = {}
        merged_by_horse_date: dict[str, dict[str, dict[str, Any]]] = {}

        with self.repo.connect() as conn:
            past_rows = conn.execute(
                """
                SELECT
                    horse_id, run_date, race_id, venue_name, surface, distance,
                    field_size, finish_pos, last_3f, corner_positions
                FROM horse_past_runs
                ORDER BY horse_id, run_date ASC;
                """
            ).fetchall()
            entry_rows = conn.execute(
                """
                SELECT
                    e.horse_id, r.race_date AS run_date, r.race_id, r.venue_name, r.surface, r.distance,
                    r.field_size, e.finish_pos, e.last_3f, e.corner_positions
                FROM race_entries e
                JOIN races r ON e.race_id = r.race_id
                WHERE r.is_finished = 1
                ORDER BY e.horse_id, r.race_date ASC;
                """
            ).fetchall()

        for r in past_rows:
            hid = str(r["horse_id"])
            rd = str(r["run_date"])
            merged_by_horse_date.setdefault(hid, {})[rd] = {
                "run_date": rd,
                "race_id": str(r["race_id"] or ""),
                "venue_name": r["venue_name"],
                "surface": r["surface"],
                "distance": r["distance"],
                "field_size": r["field_size"],
                "finish_pos": r["finish_pos"],
                "last_3f": r["last_3f"],
                "corner_positions": r["corner_positions"],
            }

        for r in entry_rows:
            hid = str(r["horse_id"])
            rd = str(r["run_date"])
            rid = str(r["race_id"] or "")
            l3f = r["last_3f"]
            if l3f is not None:
                l3f_by_race.setdefault(rid, []).append((hid, float(l3f)))
            # 同一 (horse_id, run_date) は確定済み race_entries を優先上書き
            merged_by_horse_date.setdefault(hid, {})[rd] = {
                "run_date": rd,
                "race_id": rid,
                "venue_name": r["venue_name"],
                "surface": r["surface"],
                "distance": r["distance"],
                "field_size": r["field_size"],
                "finish_pos": r["finish_pos"],
                "last_3f": l3f,
                "corner_positions": r["corner_positions"],
            }

        self._l3f_rank_cache = {}
        for rid, pairs in l3f_by_race.items():
            pairs.sort(key=lambda x: x[1])
            rank_map: dict[str, int] = {}
            cur_rank = 0
            prev_val: Optional[float] = None
            for idx, (hid, val) in enumerate(pairs, start=1):
                if prev_val is None or abs(val - prev_val) > 1e-6:
                    cur_rank = idx
                    prev_val = val
                rank_map[hid] = cur_rank
            self._l3f_rank_cache[rid] = rank_map

        self._runs_by_horse = {
            hid: [by_d[d] for d in sorted(by_d.keys(), reverse=True)]
            for hid, by_d in merged_by_horse_date.items()
        }
        self._loaded = True

    def _ensure_preloaded(self) -> None:
        if not self._loaded:
            self.load_all()

    def extract_for_horse(
        self,
        horse_id: str,
        target_race_date: str,
        venue_name: str,
        surface: str,
        distance: Optional[int],
    ) -> HorseReversalEvidence:
        """対象馬の `< target_race_date` 過去走から展開逆転・能力裏付け証拠をインメモリ抽出する。"""
        self._ensure_preloaded()

        # プリロード済み降順リストから厳密に run_date < target_race_date のみを抽出
        ordered = [run for run in self._runs_by_horse.get(str(horse_id), []) if run["run_date"] < target_race_date]
        if not ordered:
            return HorseReversalEvidence(
                horse_id=horse_id,
                same_cond_fast3f_count=0,
                same_cond_top2_count=0,
                prev_loss_fast3f=False,
                prev_slow_stuck_closer=False,
                prev_finish_pos=None,
                prev_last3f_rank=None,
                best_same_cond_last3f_rank=None,
            )

        # 馬場別の上がり3F優秀ライン（DB内に同レース全頭データがない補完過去走向けフォールバック）
        fast3f_threshold = 34.0 if surface == "turf" else 36.8

        same_cond_fast3f = 0
        same_cond_top2 = 0
        best_same_rank: Optional[int] = None

        for run in ordered:
            r_surf = run.get("surface") or "unknown"
            r_dist = run.get("distance")
            r_venue = run.get("venue_name") or ""
            same_surf = r_surf == surface
            same_dist = bool(distance and r_dist and abs(int(r_dist) - int(distance)) <= 200)
            same_venue = bool(venue_name and r_venue == venue_name)
            is_same_cond = same_surf and (same_dist or same_venue)

            fpos = run.get("finish_pos")
            if is_same_cond and fpos is not None and int(fpos) <= 2:
                same_cond_top2 += 1

            rid = str(run.get("race_id") or "")
            l3f_rank = self._l3f_rank_cache.get(rid, {}).get(horse_id)
            l3f_val = run.get("last_3f")
            is_fast3f_12 = False
            if l3f_rank is not None and l3f_rank <= 2:
                is_fast3f_12 = True
            elif l3f_rank is None and l3f_val is not None and float(l3f_val) <= fast3f_threshold:
                is_fast3f_12 = True
                l3f_rank = 2

            if is_same_cond and is_fast3f_12:
                same_cond_fast3f += 1
                if l3f_rank is not None:
                    best_same_rank = l3f_rank if best_same_rank is None else min(best_same_rank, l3f_rank)

        # 前走分析（着順悪いのに上がり1〜2位、または後方待機で脚を余して敗退）
        prev = ordered[0]
        prev_pos = int(prev["finish_pos"]) if prev.get("finish_pos") is not None else None
        prev_rid = str(prev.get("race_id") or "")
        prev_rank = self._l3f_rank_cache.get(prev_rid, {}).get(horse_id)
        prev_l3f = prev.get("last_3f")
        if prev_rank is None and prev_l3f is not None:
            prev_surf = prev.get("surface") or surface
            thr = 33.9 if prev_surf == "turf" else 36.7
            if float(prev_l3f) <= thr:
                prev_rank = 2

        prev_loss_fast3f = bool(prev_pos is not None and prev_pos >= 4 and prev_rank is not None and prev_rank <= 2)
        prev_ratio = parse_early_position_ratio(prev.get("corner_positions"), prev.get("field_size"))
        prev_slow_stuck_closer = bool(
            prev_pos is not None
            and prev_pos >= 4
            and prev_ratio is not None
            and prev_ratio >= 0.55
            and (prev_rank is not None and prev_rank <= 3)
        )

        return HorseReversalEvidence(
            horse_id=horse_id,
            same_cond_fast3f_count=same_cond_fast3f,
            same_cond_top2_count=same_cond_top2,
            prev_loss_fast3f=prev_loss_fast3f,
            prev_slow_stuck_closer=prev_slow_stuck_closer,
            prev_finish_pos=prev_pos,
            prev_last3f_rank=prev_rank,
            best_same_cond_last3f_rank=best_same_rank,
        )
