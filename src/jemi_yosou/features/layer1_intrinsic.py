"""Layer 1：馬単体の客観特徴量エンジニアリングエンジン（完全リーク防止・完全直交）。

厳守ルール：
1. 未来リーク完全防止：
   - 対象レース（race_date）の特徴量は、必ず `run_date < race_date` の確定データのみから算出する。
   - 基準タイム（スピード指数・上がり3F偏差値）および騎手/厩舎の過去1年実績も、
     全期間一括集計を行わず、必ず対象レース前日以前（`< race_date`）のデータのみで逐次計算する。
2. 直交分離（重複禁止）：
   - 枠番・馬番・通過順位・脚質・展開（Layer 4専用）およびオッズ・人気（EV_ONLY）は
     一切参照しない。
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd

from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.features.layer2_visual import VisualFeatureStore
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.scraper.constants import CLASS_LEVEL_MAP

SEX_CODE_MAP: dict[str, float] = {
    "牡": 0.0,
    "牝": 1.0,
    "セ": 2.0,
}

MARGIN_SPECIAL_SEC: dict[str, float] = {
    "同着": 0.0,
    "ハナ": 0.02,
    "アタマ": 0.05,
    "クビ": 0.08,
    "1/2": 0.10,
    "3/4": 0.14,
    "大": 2.50,
}

_LEFT_VENUES: frozenset[str] = frozenset({"東京", "新潟", "中京"})
_RIGHT_VENUES: frozenset[str] = frozenset({"札幌", "函館", "福島", "中山", "京都", "阪神", "小倉"})


def parse_margin_to_sec(margin_str: Optional[str]) -> Optional[float]:
    """netkeiba の着差表記（ハナ/アタマ/クビ/1/2/1.1/4/大/同着 等）を秒換算する。"""
    if not margin_str:
        return None
    s = str(margin_str).strip()
    if not s:
        return None
    if s in MARGIN_SPECIAL_SEC:
        return MARGIN_SPECIAL_SEC[s]
    m_mix = re.match(r"^(\d+)\.(\d+)/(\d+)$", s)
    if m_mix:
        whole, num, den = int(m_mix.group(1)), int(m_mix.group(2)), int(m_mix.group(3))
        if den > 0:
            return round((whole + num / den) * 0.175, 4)
    m_frac = re.match(r"^(\d+)/(\d+)$", s)
    if m_frac:
        num, den = int(m_frac.group(1)), int(m_frac.group(2))
        if den > 0:
            return round((num / den) * 0.175, 4)
    m_num = re.match(r"^(\d+(?:\.\d+)?)$", s)
    if m_num:
        return round(float(m_num.group(1)) * 0.175, 4)
    return None


def resolve_canonical_direction(
    venue_name: str,
    surface: str,
    distance: Optional[int],
    raw_direction: Optional[str],
) -> str:
    """競馬場×馬場×距離から正規化された回り（left / right / straight / unknown）を返す。"""
    v = str(venue_name or "").strip()
    if v == "新潟" and surface == "turf" and distance == 1000:
        return "straight"
    if v in _LEFT_VENUES:
        return "left"
    if v in _RIGHT_VENUES:
        return "right"
    if raw_direction in {"left", "right", "straight"}:
        return str(raw_direction)
    return "unknown"

# 距離×馬場の標準秒速フォールバック（前日以前サンプルが少ない初期期間用）
DEFAULT_SEC_PER_100M: dict[str, float] = {
    "turf": 5.95,
    "dirt": 6.18,
    "obstacle": 6.75,
    "unknown": 6.05,
}

DEFAULT_LAST3F_MEAN: dict[str, float] = {
    "turf": 35.0,
    "dirt": 37.8,
    "obstacle": 39.0,
    "unknown": 36.2,
}
DEFAULT_LAST3F_STD: float = 1.35


def _going_bucket(track_condition: Optional[str]) -> str:
    """馬場状態を 良 / 重系(稍重〜不良) の2帯に集約する。"""
    if track_condition == "良":
        return "good"
    if track_condition in {"稍重", "重", "不良"}:
        return "soft"
    return "unknown"


def _bayesian_rate(successes: int, trials: int, prior_mean: float, prior_strength: float) -> float:
    return (successes + prior_strength * prior_mean) / (trials + prior_strength)


def _class_level_from_str(grade_class: Optional[str], fallback: Optional[float] = None) -> float:
    if fallback is not None and not np.isnan(fallback):
        return float(fallback)
    if grade_class and grade_class in CLASS_LEVEL_MAP:
        return float(CLASS_LEVEL_MAP[grade_class])
    return 3.0


def jra_place_cutoff(field_size: Optional[int]) -> int:
    """JRA公式の複勝圏着順（8頭以上=3着内 / 5〜7頭=2着内 / 4頭以下=1着のみ）を返す。"""
    if field_size is None or (isinstance(field_size, float) and np.isnan(field_size)):
        return 3
    fs = int(field_size)
    if fs >= 8:
        return 3
    if fs >= 5:
        return 2
    return 1


@dataclass
class _PastRun:
    run_date: str
    surface: str
    distance: Optional[int]
    track_condition: Optional[str]
    class_level: float
    finish_pos: Optional[int]
    finish_time_sec: Optional[float]
    last_3f: Optional[float]
    weight_carried: Optional[float]
    horse_weight: Optional[int]
    field_size: Optional[int] = None
    venue_name: str = ""
    margin_behind_sec: Optional[float] = None
    direction: str = "unknown"


class _RollingBaselineTracker:
    """前日以前の過去確定走のみから競馬場別階層ベースラインと上がり3F統計を維持する（遅延キャッシュ付き）。"""

    def __init__(self) -> None:
        self._v_times_sdg: dict[tuple[str, str, int, str], list[float]] = defaultdict(list)
        self._v_times_sd: dict[tuple[str, str, int], list[float]] = defaultdict(list)
        self._times_by_key: dict[tuple[str, int, str], list[float]] = defaultdict(list)
        self._times_by_sd: dict[tuple[str, int], list[float]] = defaultdict(list)
        self._v_l3f_sd: dict[tuple[str, str, int], list[float]] = defaultdict(list)
        self._l3f_by_sd: dict[tuple[str, int], list[float]] = defaultdict(list)
        # キー単位の遅延統計キャッシュ（add_observation 時に変更キーのみ無効化）
        self._med_cache: dict[tuple[Any, ...], tuple[float, int]] = {}
        self._l3f_cache: dict[tuple[Any, ...], tuple[float, float, int]] = {}

    @staticmethod
    def _dist_band(distance: Optional[int]) -> int:
        if not distance:
            return 1600
        return int(round(distance / 100.0) * 100)

    def _get_median_stat(
        self,
        tag: str,
        store: dict[Any, list[float]],
        key: tuple[Any, ...],
    ) -> tuple[Optional[float], int]:
        ck = (tag, *key)
        cached = self._med_cache.get(ck)
        if cached is not None:
            return cached
        arr = store.get(key)
        if not arr:
            return None, 0
        val = (float(np.median(arr)), len(arr))
        self._med_cache[ck] = val
        return val

    def _get_mean_std_stat(
        self,
        tag: str,
        store: dict[Any, list[float]],
        key: tuple[Any, ...],
    ) -> tuple[Optional[float], Optional[float], int]:
        ck = (tag, *key)
        cached = self._l3f_cache.get(ck)
        if cached is not None:
            return cached
        arr = store.get(key)
        if not arr:
            return None, None, 0
        val = (float(np.mean(arr)), max(float(np.std(arr)), 0.4), len(arr))
        self._l3f_cache[ck] = val
        return val

    def add_observation(
        self,
        surface: str,
        distance: Optional[int],
        track_condition: Optional[str],
        finish_time_sec: Optional[float],
        last_3f: Optional[float],
        venue_name: str = "",
    ) -> None:
        if not distance:
            return
        db = self._dist_band(distance)
        gb = _going_bucket(track_condition)
        venue = str(venue_name or "").strip()
        if finish_time_sec is not None and 45.0 <= finish_time_sec <= 300.0:
            self._times_by_key[(surface, db, gb)].append(float(finish_time_sec))
            self._times_by_sd[(surface, db)].append(float(finish_time_sec))
            self._med_cache.pop(("sdg", surface, db, gb), None)
            self._med_cache.pop(("sd", surface, db), None)
            if venue:
                self._v_times_sdg[(venue, surface, db, gb)].append(float(finish_time_sec))
                self._v_times_sd[(venue, surface, db)].append(float(finish_time_sec))
                self._med_cache.pop(("vsdg", venue, surface, db, gb), None)
                self._med_cache.pop(("vsd", venue, surface, db), None)
        if last_3f is not None and 30.0 <= last_3f <= 48.0:
            self._l3f_by_sd[(surface, db)].append(float(last_3f))
            self._l3f_cache.pop(("sd", surface, db), None)
            if venue:
                self._v_l3f_sd[(venue, surface, db)].append(float(last_3f))
                self._l3f_cache.pop(("vsd", venue, surface, db), None)

    def speed_index(
        self,
        surface: str,
        distance: Optional[int],
        track_condition: Optional[str],
        finish_time_sec: Optional[float],
        venue_name: str = "",
    ) -> Optional[float]:
        if finish_time_sec is None or not distance or distance <= 0:
            return None
        db = self._dist_band(distance)
        gb = _going_bucket(track_condition)
        m_sdg, n_sdg = self._get_median_stat("sdg", self._times_by_key, (surface, db, gb))
        if n_sdg >= 15 and m_sdg is not None:
            g_base = m_sdg
        else:
            m_sd, n_sd = self._get_median_stat("sd", self._times_by_sd, (surface, db))
            if n_sd >= 15 and m_sd is not None:
                g_base = m_sd
            else:
                g_base = (distance / 100.0) * DEFAULT_SEC_PER_100M.get(surface, 6.05)

        baseline = g_base
        venue = str(venue_name or "").strip()
        if venue:
            mv_sdg, nv_sdg = self._get_median_stat("vsdg", self._v_times_sdg, (venue, surface, db, gb))
            if nv_sdg >= 8 and mv_sdg is not None:
                baseline = (nv_sdg * mv_sdg + 6.0 * g_base) / (nv_sdg + 6.0)
            else:
                mv_sd, nv_sd = self._get_median_stat("vsd", self._v_times_sd, (venue, surface, db))
                if nv_sd >= 8 and mv_sd is not None:
                    baseline = (nv_sd * mv_sd + 6.0 * g_base) / (nv_sd + 6.0)

        if baseline <= 0:
            return None
        # 基準より速い（タイムが小さい）ほど高指数：基準=50、1%速いごとに+10pt
        idx = 50.0 + ((baseline - finish_time_sec) / baseline) * 1000.0
        return float(np.clip(idx, 10.0, 95.0))

    def last3f_zscore(
        self,
        surface: str,
        distance: Optional[int],
        last_3f: Optional[float],
        venue_name: str = "",
    ) -> Optional[float]:
        if last_3f is None or not (30.0 <= last_3f <= 48.0):
            return None
        db = self._dist_band(distance)
        gm, gs, gn = self._get_mean_std_stat("sd", self._l3f_by_sd, (surface, db))
        if gn < 20 or gm is None or gs is None:
            gm = DEFAULT_LAST3F_MEAN.get(surface, 36.2)
            gs = DEFAULT_LAST3F_STD
        mean_v, std_v = gm, gs
        venue = str(venue_name or "").strip()
        if venue:
            vm, vs, vn = self._get_mean_std_stat("vsd", self._v_l3f_sd, (venue, surface, db))
            if vn >= 12 and vm is not None and vs is not None:
                w = vn / (vn + 8.0)
                mean_v = w * vm + (1.0 - w) * gm
                std_v = max(w * vs + (1.0 - w) * gs, 0.4)
        # 上がりが速い（秒数が小さい）ほど高偏差値（平均50・標準偏差10）
        z = 50.0 + ((mean_v - last_3f) / std_v) * 10.0
        return float(np.clip(z, 20.0, 85.0))


class _RollingEntityStats:
    """騎手・厩舎の「対象レース前日以前365日間」の勝率・複勝率を高速にローリング集計する。"""

    def __init__(self, window_days: int = 365) -> None:
        self.window_days = window_days
        # entity_id -> deque[(race_date_obj, is_win, is_place)]
        self._records: dict[str, deque[tuple[date, int, int]]] = defaultdict(deque)
        self._wins: dict[str, int] = defaultdict(int)
        self._places: dict[str, int] = defaultdict(int)

    def _evict_expired(self, entity_id: str, cutoff_date: date) -> None:
        q = self._records[entity_id]
        min_date = cutoff_date - timedelta(days=self.window_days)
        while q and q[0][0] < min_date:
            _, w, p = q.popleft()
            self._wins[entity_id] -= w
            self._places[entity_id] -= p

    def get_rates(
        self,
        entity_id: Optional[str],
        target_date: date,
        prior_win: float = 0.08,
        prior_place: float = 0.24,
        prior_strength: float = 20.0,
    ) -> tuple[float, float]:
        if not entity_id:
            return prior_win, prior_place
        self._evict_expired(entity_id, target_date)
        trials = len(self._records[entity_id])
        win_rate = _bayesian_rate(self._wins[entity_id], trials, prior_win, prior_strength)
        place_rate = _bayesian_rate(self._places[entity_id], trials, prior_place, prior_strength)
        return win_rate, place_rate

    def add_result(
        self,
        entity_id: Optional[str],
        race_date_obj: date,
        finish_pos: Optional[int],
        field_size: Optional[int] = None,
    ) -> None:
        if not entity_id or finish_pos is None:
            return
        is_win = 1 if finish_pos == 1 else 0
        place_cut = jra_place_cutoff(field_size)
        is_place = 1 if 1 <= finish_pos <= place_cut else 0
        self._records[entity_id].append((race_date_obj, is_win, is_place))
        self._wins[entity_id] += is_win
        self._places[entity_id] += is_place


class OrthogonalFeatureBuilder:
    """Layer 1（馬単体客観）＋ Layer 2（映像定性）をリークゼロ・重複ゼロで構築するビルダー。

    注：L4変数（枠番・馬番・脚質・展開）やオッズは特徴量カラムとして一切生成しない。
    メタデータ列（race_id, horse_id, race_date, target_win, target_place）と分離して返す。
    """

    def __init__(
        self,
        settings: Settings,
        repo: Optional[DatabaseRepository] = None,
    ) -> None:
        self.settings = settings
        self.repo = repo or DatabaseRepository(settings.db_file)
        self.guard = FeatureRegistryGuard(settings.feature_registry_file)
        self.visual_store = VisualFeatureStore(
            settings.visual_features_file,
            settings.layer2_visual,
        )

    def _load_all_races_and_entries(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        only_finished: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, list[_PastRun]]]:
        """SQLiteから対象レース・出走馬、および補完過去走（horse_past_runs）を読み込む。"""
        where_clauses = []
        params: list[Any] = []
        if only_finished:
            where_clauses.append("r.is_finished = 1")
        if start_date:
            where_clauses.append("r.race_date >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("r.race_date <= ?")
            params.append(end_date)
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        # 注意：特徴量生成に渡さないカラム（corner_positions, frame_num, win_odds等）は
        # このクエリ段階でも Layer 1 計算から完全に切り離す。
        sql_entries = f"""
        SELECT
            r.race_id,
            r.race_date,
            r.venue_code,
            r.venue_name,
            r.race_num,
            r.race_name,
            r.surface,
            r.distance,
            r.direction,
            r.track_condition,
            r.grade_class,
            r.class_level,
            r.field_size,
            r.is_finished,
            e.horse_id,
            e.horse_name,
            e.sex,
            e.age,
            e.weight_carried,
            e.jockey_id,
            e.trainer_id,
            e.horse_weight,
            e.weight_diff,
            e.finish_pos,
            e.finish_status,
            e.finish_time_sec,
            e.margin,
            e.last_3f
        FROM race_entries e
        JOIN races r ON e.race_id = r.race_id
        {where_sql}
        ORDER BY r.race_date ASC, r.race_id ASC, e.horse_num ASC;
        """
        with self.repo.connect() as conn:
            df = pd.read_sql_query(sql_entries, conn, params=params)
            # 補完過去走テーブル（shutuba_past.html 由来）も一括ロードし、参照時に必ず run_date < race_date フィルタする
            past_rows = conn.execute(
                """
                SELECT
                    horse_id, run_date, venue_name, surface, distance, track_condition,
                    grade_class, field_size, finish_pos, finish_time_sec, last_3f,
                    weight_carried, horse_weight
                FROM horse_past_runs
                ORDER BY horse_id, run_date ASC;
                """
            ).fetchall()

        past_map: dict[str, list[_PastRun]] = defaultdict(list)
        for pr in past_rows:
            p_surf = pr["surface"] or "unknown"
            p_venue = str(pr["venue_name"] or "")
            p_dist = pr["distance"]
            past_map[pr["horse_id"]].append(
                _PastRun(
                    run_date=pr["run_date"],
                    surface=p_surf,
                    distance=p_dist,
                    track_condition=pr["track_condition"],
                    class_level=_class_level_from_str(pr["grade_class"]),
                    finish_pos=pr["finish_pos"],
                    finish_time_sec=pr["finish_time_sec"],
                    last_3f=pr["last_3f"],
                    weight_carried=pr["weight_carried"],
                    horse_weight=pr["horse_weight"],
                    field_size=pr["field_size"],
                    venue_name=p_venue,
                    direction=resolve_canonical_direction(p_venue, p_surf, p_dist, None),
                )
            )
        return df, past_map

    def build_dataset(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        only_finished: bool = True,
        exclude_obstacle: bool = True,
    ) -> tuple[pd.DataFrame, list[str]]:
        """時系列厳守（開催日単位バケット処理）で Layer 1 + Layer 2 データセットを構築する。

        同一開催日内の全レースの特徴量を「前日以前の履歴のみ」で計算し終わってから、
        その開催日の確定結果を履歴・ローリング統計へコミットする。
        これにより、同一開催日内の後半レースへ前半レースの確定結果が漏れるリスクすら遮断する。
        """
        df, past_table_map = self._load_all_races_and_entries(
            start_date=None,  # 過去履歴・ローリング統計の立ち上げのため全履歴を時系列再生
            end_date=end_date,
            only_finished=only_finished,
        )
        if df.empty:
            return pd.DataFrame(), []

        # 補完過去走からも「基準タイムの初期ウォームアップ」を行う（ただし対象開始日以前のもののみ）
        baseline = _RollingBaselineTracker()
        jockey_stats = _RollingEntityStats(window_days=365)
        trainer_stats = _RollingEntityStats(window_days=365)
        # DB内確定レースから蓄積される馬ごとの過去走
        db_horse_history: dict[str, list[_PastRun]] = defaultdict(list)

        # horse_past_runs の全履歴を日付順に整理し、各開催日 < race_date の分だけ基準タイムへ投入
        all_past_flat: list[_PastRun] = []
        for runs in past_table_map.values():
            all_past_flat.extend(runs)
        all_past_flat.sort(key=lambda x: x.run_date)
        past_cursor = 0

        records: list[dict[str, Any]] = []

        # 開催日単位で厳密に昇順イテレーション
        for rdate_str, day_df in df.groupby("race_date", sort=True):
            target_date_obj = date.fromisoformat(str(rdate_str))

            # 1) 基準タイムへ `run_date < rdate_str` の過去走のみを厳密反映
            while past_cursor < len(all_past_flat) and all_past_flat[past_cursor].run_date < str(rdate_str):
                pr = all_past_flat[past_cursor]
                baseline.add_observation(
                    pr.surface,
                    pr.distance,
                    pr.track_condition,
                    pr.finish_time_sec,
                    pr.last_3f,
                    venue_name=pr.venue_name,
                )
                past_cursor += 1

            # 2) 当該開催日の全出走馬の特徴量を算出（まだ当日の確定結果は一切コミットしていない！）
            for row in day_df.itertuples(index=False):
                if exclude_obstacle and row.surface == "obstacle":
                    continue
                if row.finish_status in {"取消", "除外"}:
                    continue
                if only_finished and (pd.isna(row.finish_pos) or row.finish_status != "OK"):
                    continue

                if start_date is None or str(rdate_str) >= start_date:
                    # 対象馬の「厳密に run_date < rdate_str」の過去走を統合・重複排除
                    merged_by_date: dict[str, _PastRun] = {}
                    for pr in past_table_map.get(row.horse_id, []):
                        if pr.run_date < str(rdate_str):
                            merged_by_date[pr.run_date] = pr
                    for pr in db_horse_history.get(row.horse_id, []):
                        if pr.run_date < str(rdate_str):
                            merged_by_date[pr.run_date] = pr
                    past_runs = sorted(merged_by_date.values(), key=lambda x: x.run_date, reverse=True)

                    feat_row = self._compute_single_horse_features(
                        row=row,
                        race_date_str=str(rdate_str),
                        target_date_obj=target_date_obj,
                        past_runs=past_runs,
                        baseline=baseline,
                        jockey_stats=jockey_stats,
                        trainer_stats=trainer_stats,
                    )
                    records.append(feat_row)

            # 3) 当該開催日の全特徴量算出が終わってから、確定結果を履歴＆ローリング統計へコミット
            for _rid, rdf in day_df.groupby("race_id", sort=False):
                rdf_sorted = rdf.sort_values(["finish_pos"], na_position="last")
                cum_sec = 0.0
                winner_time: Optional[float] = None
                prev_fpos: Optional[int] = None
                for row in rdf_sorted.itertuples(index=False):
                    if row.is_finished != 1 or pd.isna(row.finish_pos):
                        continue
                    fpos = int(row.finish_pos)
                    ftime = None if pd.isna(row.finish_time_sec) else float(row.finish_time_sec)
                    l3f = None if pd.isna(row.last_3f) else float(row.last_3f)
                    dist = None if pd.isna(row.distance) else int(row.distance)
                    wc = None if pd.isna(row.weight_carried) else float(row.weight_carried)
                    hw = None if pd.isna(row.horse_weight) else int(row.horse_weight)
                    fs = None if pd.isna(row.field_size) else int(row.field_size)
                    venue_now = str(row.venue_name or "")
                    surf_c = row.surface or "unknown"
                    raw_dir = None if pd.isna(row.direction) else str(row.direction)
                    dir_c = resolve_canonical_direction(venue_now, surf_c, dist, raw_dir)
                    clv = _class_level_from_str(
                        row.grade_class, None if pd.isna(row.class_level) else float(row.class_level)
                    )

                    if fpos == 1:
                        cum_sec = 0.0
                        if winner_time is None and ftime is not None:
                            winner_time = ftime
                        m_behind: Optional[float] = 0.0
                    else:
                        m_str = None if pd.isna(row.margin) else str(row.margin)
                        step = parse_margin_to_sec(m_str)
                        if prev_fpos is not None and fpos == prev_fpos:
                            m_behind = cum_sec
                        elif step is not None:
                            cum_sec = min(4.0, cum_sec + step)
                            m_behind = cum_sec
                        elif ftime is not None and winner_time is not None:
                            cum_sec = float(np.clip(ftime - winner_time, 0.0, 4.0))
                            m_behind = cum_sec
                        else:
                            m_behind = None
                    prev_fpos = fpos

                    baseline.add_observation(
                        surf_c,
                        dist,
                        row.track_condition,
                        ftime,
                        l3f,
                        venue_name=venue_now,
                    )
                    jockey_stats.add_result(row.jockey_id, target_date_obj, fpos, field_size=fs)
                    trainer_stats.add_result(row.trainer_id, target_date_obj, fpos, field_size=fs)
                    db_horse_history[row.horse_id].append(
                        _PastRun(
                            run_date=str(rdate_str),
                            surface=surf_c,
                            distance=dist,
                            track_condition=row.track_condition,
                            class_level=clv,
                            finish_pos=fpos,
                            finish_time_sec=ftime,
                            last_3f=l3f,
                            weight_carried=wc,
                            horse_weight=hw,
                            field_size=fs,
                            venue_name=venue_now,
                            margin_behind_sec=m_behind,
                            direction=dir_c,
                        )
                    )

        if not records:
            return pd.DataFrame(), []

        out_df = pd.DataFrame(records)
        # レース内相対偏差への置換（発走前のメンバー間比較のみ・未来リーク0・VIF重複0）
        rel_mappings = (
            ("_raw_speed_index_mean3", "l1_speed_index_race_rel"),
            ("_raw_past_finish_pct_mean3", "l1_past_finish_pct_race_rel"),
            ("_raw_jockey_place_rate_1y", "l1_jockey_place_rate_race_rel"),
            ("_raw_surface_aptitude", "l1_surface_aptitude_race_rel"),
        )
        for raw_col, rel_col in rel_mappings:
            race_mean = out_df.groupby("race_id")[raw_col].transform("mean")
            out_df[rel_col] = (out_df[raw_col] - race_mean).fillna(0.0)
        out_df = out_df.drop(columns=[raw_col for raw_col, _ in rel_mappings])

        feature_cols = self.guard.features_by_layer("L1") + self.guard.features_by_layer("L2")

        # 構造的直交性チェック（ここで違反があれば例外送出）
        self.guard.validate_layer3_inputs(feature_cols)
        return out_df, feature_cols

    def _compute_single_horse_features(
        self,
        row: Any,
        race_date_str: str,
        target_date_obj: date,
        past_runs: list[_PastRun],
        baseline: _RollingBaselineTracker,
        jockey_stats: _RollingEntityStats,
        trainer_stats: _RollingEntityStats,
    ) -> dict[str, Any]:
        # --- 基礎能力：スピード指数・上がり3F偏差値・過去相対着順・累積負け着差 ---
        speed_vals: list[float] = []
        l3f_vals: list[float] = []
        finish_pct_vals: list[float] = []
        margin_vals: list[float] = []
        for pr in past_runs[:5]:
            si = baseline.speed_index(
                pr.surface,
                pr.distance,
                pr.track_condition,
                pr.finish_time_sec,
                venue_name=pr.venue_name,
            )
            if si is not None:
                speed_vals.append(si)
            lz = baseline.last3f_zscore(
                pr.surface,
                pr.distance,
                pr.last_3f,
                venue_name=pr.venue_name,
            )
            if lz is not None:
                l3f_vals.append(lz)
            if pr.finish_pos is not None and pr.finish_pos >= 1:
                fs = pr.field_size if (pr.field_size and pr.field_size >= 2) else max(14, pr.finish_pos + 2)
                pct = 1.0 - (pr.finish_pos - 1.0) / max(fs - 1.0, 1.0)
                finish_pct_vals.append(float(np.clip(pct, 0.0, 1.0)))
            if pr.margin_behind_sec is not None:
                margin_vals.append(float(pr.margin_behind_sec))

        si_mean3 = float(np.mean(speed_vals[:3])) if speed_vals else np.nan
        si_max5 = float(np.max(speed_vals[:5])) if speed_vals else np.nan
        si_peak_gap = float(si_max5 - si_mean3) if (not np.isnan(si_max5) and not np.isnan(si_mean3)) else 0.0
        si_trend = float(speed_vals[0] - np.mean(speed_vals[1:5])) if len(speed_vals) >= 2 else 0.0
        past_finish_pct_mean3 = float(np.mean(finish_pct_vals[:3])) if finish_pct_vals else 0.50
        past_margin_sec_mean3 = float(np.mean(margin_vals[:3])) if margin_vals else np.nan

        l3f_mean3 = float(np.mean(l3f_vals[:3])) if l3f_vals else np.nan
        l3f_delta = float(l3f_vals[0] - l3f_mean3) if (l3f_vals and not np.isnan(l3f_mean3)) else 0.0

        # --- 条件・負担 ---
        wc_now = 55.0 if pd.isna(row.weight_carried) else float(row.weight_carried)
        prev_wc = past_runs[0].weight_carried if (past_runs and past_runs[0].weight_carried is not None) else wc_now
        wc_diff = wc_now - prev_wc

        hw_now = None if pd.isna(row.horse_weight) else float(row.horse_weight)
        if hw_now is None and past_runs and past_runs[0].horse_weight is not None:
            hw_now = float(past_runs[0].horse_weight)
        hw_for_ratio = hw_now if (hw_now and hw_now > 300.0) else 470.0
        wc_ratio = wc_now / hw_for_ratio

        class_now = _class_level_from_str(row.grade_class, None if pd.isna(row.class_level) else float(row.class_level))
        prev_class = past_runs[0].class_level if past_runs else class_now
        class_diff = class_now - prev_class
        placed_classes = [
            pr.class_level
            for pr in past_runs
            if pr.finish_pos is not None and 1 <= pr.finish_pos <= jra_place_cutoff(pr.field_size)
        ]
        best_class_placed = max(placed_classes) if placed_classes else 0.0

        # --- 適性（同馬場基礎複勝率 ＋ 距離/馬場状態/回りの相対適性差分へ直交分解） ---
        dist_now = None if pd.isna(row.distance) else int(row.distance)
        surf_now = row.surface or "unknown"
        going_now = _going_bucket(row.track_condition)
        raw_dir_now = None if pd.isna(row.direction) else str(row.direction)
        dir_now = resolve_canonical_direction(str(row.venue_name or ""), surf_now, dist_now, raw_dir_now)

        dist_trials = dist_hits = 0
        surf_trials = surf_hits = 0
        going_trials = going_hits = 0
        dir_trials = dir_hits = 0

        for pr in past_runs:
            if pr.finish_pos is None:
                continue
            is_place = 1 if 1 <= pr.finish_pos <= jra_place_cutoff(pr.field_size) else 0
            if dist_now and pr.distance and abs(pr.distance - dist_now) <= 200:
                dist_trials += 1
                dist_hits += is_place
            if pr.surface == surf_now:
                surf_trials += 1
                surf_hits += is_place
            if _going_bucket(pr.track_condition) == going_now and going_now != "unknown":
                going_trials += 1
                going_hits += is_place
            pr_dir = pr.direction
            if pr_dir == "unknown":
                pr_dir = resolve_canonical_direction(pr.venue_name, pr.surface, pr.distance, None)
            if dir_now != "unknown" and pr_dir == dir_now:
                dir_trials += 1
                dir_hits += is_place

        surf_apt = _bayesian_rate(surf_hits, surf_trials, prior_mean=0.25, prior_strength=3.0)
        dist_apt_raw = _bayesian_rate(dist_hits, dist_trials, prior_mean=surf_apt, prior_strength=3.0)
        going_apt_raw = _bayesian_rate(going_hits, going_trials, prior_mean=surf_apt, prior_strength=3.0)
        dir_apt_raw = _bayesian_rate(dir_hits, dir_trials, prior_mean=surf_apt, prior_strength=3.0)
        dist_apt_delta = dist_apt_raw - surf_apt
        going_apt_delta = going_apt_raw - surf_apt
        dir_apt_delta = dir_apt_raw - surf_apt

        # --- 陣営実績（前日以前1年間ローリング：複勝率＋勝ち切り転換率へ直交分解） ---
        jk_win_1y, jk_place_1y = jockey_stats.get_rates(row.jockey_id, target_date_obj)
        jk_win_conv_1y = float(np.clip(jk_win_1y / max(jk_place_1y, 0.05), 0.0, 1.0))
        _, tr_place_1y = trainer_stats.get_rates(row.trainer_id, target_date_obj)

        # --- 状態・ローテーション ---
        if past_runs:
            d_prev = date.fromisoformat(past_runs[0].run_date)
            rest_days = float(np.clip((target_date_obj - d_prev).days, 1, 365))
        else:
            rest_days = 42.0

        is_second_up = 0.0
        if len(past_runs) >= 2 and rest_days < 90.0:
            d_p1 = date.fromisoformat(past_runs[0].run_date)
            d_p2 = date.fromisoformat(past_runs[1].run_date)
            if (d_p1 - d_p2).days >= 90:
                is_second_up = 1.0

        horse_age = 4.0 if pd.isna(row.age) else float(row.age)
        sex_code = SEX_CODE_MAP.get(str(row.sex or ""), 0.0)

        wdiff = 0.0 if pd.isna(row.weight_diff) else float(row.weight_diff)
        prev_bw = hw_for_ratio - wdiff
        weight_diff_pct = (wdiff / prev_bw * 100.0) if prev_bw > 200.0 else 0.0

        # --- Layer 2：映像定性特徴量（タイムディケイ適用・1回だけ合流） ---
        l2_feats = self.visual_store.build_features_for_horse(row.horse_id, race_date_str)

        fpos = None if pd.isna(row.finish_pos) else int(row.finish_pos)
        fs_now = None if pd.isna(row.field_size) else int(row.field_size)
        place_cut_now = jra_place_cutoff(fs_now)
        return {
            # メタ列（特徴量入力には含めない）
            "race_id": row.race_id,
            "horse_id": row.horse_id,
            "race_date": race_date_str,
            "target_win": 1 if fpos == 1 else 0,
            "target_place": 1 if (fpos is not None and 1 <= fpos <= place_cut_now) else 0,
            # 一時計算用（build_datasetでレース内相対偏差へ変換後に削除）
            "_raw_speed_index_mean3": si_mean3,
            "_raw_past_finish_pct_mean3": past_finish_pct_mean3,
            "_raw_jockey_place_rate_1y": jk_place_1y,
            "_raw_surface_aptitude": surf_apt,
            # Layer 1（26個・完全直交化＋S-1アブレーション厳選済み）
            "l1_speed_index_peak_gap": si_peak_gap,
            "l1_speed_index_trend": si_trend,
            "l1_past_margin_sec_mean3": past_margin_sec_mean3,
            "l1_last3f_zscore_mean3": l3f_mean3,
            "l1_last3f_zscore_delta": l3f_delta,
            "l1_weight_carried": wc_now,
            "l1_weight_carried_diff": wc_diff,
            "l1_weight_carried_ratio": wc_ratio,
            "l1_class_level": class_now,
            "l1_class_diff_from_prev": class_diff,
            "l1_best_class_placed": best_class_placed,
            "l1_distance_aptitude_delta": dist_apt_delta,
            "l1_going_aptitude_delta": going_apt_delta,
            "l1_direction_aptitude_delta": dir_apt_delta,
            "l1_jockey_win_conversion_1y": jk_win_conv_1y,
            "l1_trainer_place_rate_1y": tr_place_1y,
            "l1_rest_days": rest_days,
            "l1_is_second_up": is_second_up,
            "l1_horse_age": horse_age,
            "l1_horse_sex_code": sex_code,
            "l1_horse_weight_diff_pct": weight_diff_pct,
            "l1_career_starts": float(len(past_runs)),
            # Layer 2（6個）
            **l2_feats,
        }
