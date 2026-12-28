"""netkeiba データ収集パイプライン（キャッシュ優先・中断再開対応・サーバー負荷配慮）。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Optional

from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.scraper.cache_store import HttpCacheStore
from jemi_yosou.scraper.client import NetkeibaClient
from jemi_yosou.scraper.odds_parser import ODDS_TYPE_MAP, parse_jra_odds_json
from jemi_yosou.scraper.race_list_parser import (
    RaceListItem,
    parse_calendar_dates,
    parse_race_list_sub,
)
from jemi_yosou.scraper.result_parser import parse_race_result, parse_win5_result
from jemi_yosou.scraper.retry_runner import RetryOutcome, run_intermittent_retry
from jemi_yosou.scraper.shutuba_parser import parse_shutuba, parse_shutuba_past5

logger = logging.getLogger(__name__)

CALENDAR_URL = "https://race.netkeiba.com/top/calendar.html?year={year}&month={month}"
RACE_LIST_SUB_URL = "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={ymd}"
WIN5_RESULT_URL = "https://race.netkeiba.com/top/win5.html?date={ymd}"
RESULT_URL = "https://race.netkeiba.com/race/result.html?race_id={race_id}"
SHUTUBA_URL = "https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
SHUTUBA_PAST_URL = "https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}"
# NOTE: netkeiba の api_get_jra_odds.html は発走前・前売り発売中（status=middle）において
# `&action=init` を付けないと空レスポンス（reason="result odds empty"）を返す仕様。
# 確定後（status=result）も `&action=init` 付きで同一の確定オッズが返るため常時付与する。
ODDS_API_URL = "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type={api_type}&action=init"


class FrameNotReadyError(RuntimeError):
    """出馬表の枠番・馬番がまだ発表・反映されていない（枠順確定前/遅延）ことを示す例外。"""


def has_confirmed_frame_and_numbers(entries: list[dict], min_runners: int = 2) -> bool:
    """出走馬一覧に有効な枠番(1〜8)・馬番(1〜18)が揃っているか検証する。"""
    if len(entries) < min_runners:
        return False
    valid_hnums: set[int] = set()
    valid_frames = 0
    for e in entries:
        hn = e.get("horse_num")
        fn = e.get("frame_num")
        if hn is None or not (1 <= int(hn) <= 18):
            return False
        valid_hnums.add(int(hn))
        if fn is not None and (1 <= int(fn) <= 8):
            valid_frames += 1
    return len(valid_hnums) == len(entries) and valid_frames >= len(entries)


@dataclass
class CollectSummary:
    dates_processed: int = 0
    expected_races: int = 0
    races_saved: int = 0
    entries_saved: int = 0
    payouts_saved: int = 0
    past_runs_saved: int = 0
    odds_saved: int = 0
    cache_hits: int = 0
    network_requests: int = 0
    skipped_race_ids: list[str] = field(default_factory=list)
    incomplete_race_ids: list[str] = field(default_factory=list)
    canceled_race_ids: list[str] = field(default_factory=list)
    win5_payouts_saved: int = 0

    @property
    def is_complete(self) -> bool:
        return self.expected_races > 0 and not self.skipped_race_ids and not self.incomplete_race_ids


class NetkeibaCollector:
    """開催日・期間指定で netkeiba からレース結果・払戻金・過去5走・オッズを安全に収集する。"""

    def __init__(
        self,
        settings: Settings,
        repo: Optional[DatabaseRepository] = None,
        client: Optional[NetkeibaClient] = None,
    ) -> None:
        self.settings = settings
        self.repo = repo or DatabaseRepository(settings.db_file)
        self.cache = HttpCacheStore(self.repo)
        self.client = client or NetkeibaClient(self.cache, settings.scraper)

    def fetch_kaisai_dates(self, year: int, month: int, force_refresh: bool = False) -> list[str]:
        """指定年月のJRA開催日一覧（YYYY-MM-DD）を取得する。"""
        url = CALENDAR_URL.format(year=year, month=month)
        today = date.today()
        is_past_month = (year, month) < (today.year, today.month)
        ttl = None if is_past_month else self.settings.scraper.ttl_seconds.race_list_upcoming
        resp = self.client.get(url, cache_type="calendar", ttl_seconds=ttl, force_refresh=force_refresh)
        return parse_calendar_dates(resp.decode_text())

    def fetch_race_list_for_date(self, race_date: str, force_refresh: bool = False) -> list[RaceListItem]:
        """指定開催日（YYYY-MM-DD）のレース一覧を取得する。

        開催前に取得・キャッシュされた未確定(`shutuba.html`)一覧が開催終了日以降も
        永久キャッシュとして残り続けるのを防ぐため、過去日にもかかわらず未確定レースが
        含まれるキャッシュ応答を受け取った場合は自動で1回だけ最新を再取得する。
        """
        ymd = race_date.replace("-", "")
        url = RACE_LIST_SUB_URL.format(ymd=ymd)
        is_past = race_date < date.today().isoformat()
        ttl = (
            self.settings.scraper.ttl_seconds.race_list_past
            if is_past
            else self.settings.scraper.ttl_seconds.race_list_upcoming
        )
        resp = self.client.get(
            url,
            cache_type="race_list",
            ttl_seconds=ttl,
            force_refresh=force_refresh,
        )
        items = parse_race_list_sub(resp.decode_text(), race_date=race_date)
        if is_past and not force_refresh and resp.from_cache and items and any(not it.is_finished for it in items):
            logger.info(
                "過去日(%s)のレース一覧キャッシュに未確定レースが残っているため最新を再取得します。",
                race_date,
            )
            resp = self.client.get(
                url,
                cache_type="race_list",
                ttl_seconds=ttl,
                force_refresh=True,
            )
            items = parse_race_list_sub(resp.decode_text(), race_date=race_date)
        return items

    def _probe_kaisai_dates_directly(
        self,
        d_start: date,
        d_end: date,
        force_refresh: bool = False,
    ) -> list[str]:
        """calendar.html に依存せず race_list_sub.html?kaisai_date=YYYYMMDD で直接開催日を特定する。"""
        span_days = (d_end - d_start).days + 1
        candidate_dates: list[date] = []
        cur = d_start
        while cur <= d_end:
            # 14日以内は全日確認（平日・祝日開催も完全捕捉）。長期間は土日＋祝日の多い月曜を優先プローブ
            if span_days <= 14 or cur.weekday() in (5, 6, 0):
                candidate_dates.append(cur)
            cur += timedelta(days=1)

        found: list[str] = []
        for d in candidate_dates:
            ds = d.isoformat()
            try:
                items = self.fetch_race_list_for_date(ds, force_refresh=force_refresh)
                if items:
                    found.append(ds)
            except Exception as exc:
                logger.warning("代替ルート(race_list_sub)での開催確認失敗 (%s): %s", ds, exc)
        return found

    def discover_kaisai_dates_in_range(
        self,
        start_date: str,
        end_date: str,
        force_refresh: bool = False,
        direct_probe_threshold_days: int = 3,
    ) -> list[str]:
        """指定期間 [start_date, end_date] の JRA 開催日一覧を取得する（403時フォールバック付き）。

        - 短期間（デフォルト3日以内、例: 1日のギャップ補完）は calendar.html に依存せず
          race_list_sub.html?kaisai_date=YYYYMMDD で直接開催有無とレース一覧を同時取得する。
        - 4日以上の期間は calendar.html を優先し、403 Forbidden 等で拒否された月のみ
          race_list_sub.html による直接プローブへ自動フォールバックする。
        """
        d_start = date.fromisoformat(start_date)
        d_end = date.fromisoformat(end_date)
        if d_start > d_end:
            return []

        span_days = (d_end - d_start).days + 1
        if span_days <= direct_probe_threshold_days:
            logger.info(
                "短期間(%d日)のため calendar.html を経由せず race_list_sub.html で直接開催確認します (%s 〜 %s)",
                span_days,
                start_date,
                end_date,
            )
            return self._probe_kaisai_dates_directly(d_start, d_end, force_refresh=force_refresh)

        ym_list: list[tuple[int, int]] = []
        cur_y, cur_m = d_start.year, d_start.month
        while (cur_y, cur_m) <= (d_end.year, d_end.month):
            ym_list.append((cur_y, cur_m))
            cur_m += 1
            if cur_m > 12:
                cur_m = 1
                cur_y += 1

        target_dates: list[str] = []
        for y, m in ym_list:
            try:
                month_dates = self.fetch_kaisai_dates(y, m, force_refresh=force_refresh)
                for d_str in month_dates:
                    if start_date <= d_str <= end_date:
                        target_dates.append(d_str)
            except Exception as exc:
                logger.warning(
                    "calendar.html (%04d-%02d) 取得失敗 (%s)。race_list_sub.html 代替ルートへフォールバックします。",
                    y,
                    m,
                    exc,
                )
                m_start = max(d_start, date(y, m, 1))
                next_m_first = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
                m_end = min(d_end, next_m_first - timedelta(days=1))
                target_dates.extend(self._probe_kaisai_dates_directly(m_start, m_end, force_refresh=force_refresh))

        return sorted(set(target_dates))

    def _is_race_ready_in_db(self, race_id: str, only_finished: bool) -> bool:
        """対象レースが既にDBに必要条件（確定結果・開催中止または枠順完備）付きで保存済みか確認する。"""
        with self.repo.connect() as conn:
            row = conn.execute(
                "SELECT is_finished, race_status FROM races WHERE race_id = ?;",
                (race_id,),
            ).fetchone()
            if row is None:
                return False
            if str(row["race_status"] or "") == "CANCELED":
                return True
            if only_finished and int(row["is_finished"]) != 1:
                return False
            ent_row = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN frame_num BETWEEN 1 AND 8 AND horse_num BETWEEN 1 AND 18 THEN 1 ELSE 0 END) AS ok
                FROM race_entries
                WHERE race_id = ?;
                """,
                (race_id,),
            ).fetchone()
            total = int(ent_row["total"] or 0)
            ok = int(ent_row["ok"] or 0)
            return total >= 2 and ok == total

    def collect_race_result(
        self,
        race_id: str,
        race_date: str,
        include_past5: bool = True,
        include_odds: bool = False,
        is_win5_leg: Optional[bool] = None,
        force_refresh: bool = False,
    ) -> tuple[int, int, int, int]:
        """1レース分の確定結果・払戻金・（任意で過去5走・オッズ）を取得しSQLiteへ保存する。"""
        url = RESULT_URL.format(race_id=race_id)
        resp = self.client.get(
            url,
            cache_type="race_result",
            ttl_seconds=self.settings.scraper.ttl_seconds.race_result,
            force_refresh=force_refresh,
        )
        parsed = parse_race_result(
            resp.decode_text(),
            race_id=race_id,
            race_date=race_date,
            source_url=url,
        )
        if is_win5_leg is not None:
            parsed["race"]["is_win5_leg"] = int(is_win5_leg)
        if parsed["race"].get("race_status") == "CANCELED":
            self.repo.upsert_race(parsed["race"])
            logger.info("開催中止レースを検出・記録しました: %s (%s)", race_id, race_date)
            return 0, 0, 0, 0
        if not parsed["entries"]:
            raise FrameNotReadyError(f"確定結果の出走馬が未反映です: {race_id}")

        self.repo.upsert_race(parsed["race"])
        entries_n = self.repo.upsert_entries(race_id, parsed["entries"])
        payouts_n = self.repo.upsert_payouts(race_id, parsed["payouts"])

        past_n = 0
        if include_past5:
            past_url = SHUTUBA_PAST_URL.format(race_id=race_id)
            past_resp = self.client.get(
                past_url,
                cache_type="shutuba_past",
                ttl_seconds=self.settings.scraper.ttl_seconds.race_result,
                force_refresh=force_refresh,
            )
            past_map = parse_shutuba_past5(past_resp.decode_text())
            for hid, runs in past_map.items():
                past_n += self.repo.upsert_horse_past_runs(hid, runs)

        odds_n = 0
        if include_odds:
            odds_n = self.collect_race_odds(race_id=race_id, is_final=True, force_refresh=force_refresh)

        return entries_n, payouts_n, past_n, odds_n

    def collect_win5_payout(self, race_date: str, force_refresh: bool = False) -> int:
        """対象開催日のWIN5確定払戻金を netkeiba から取得し payouts(bet_type='win5') へ保存する。"""
        ymd = race_date.replace("-", "")
        url = WIN5_RESULT_URL.format(ymd=ymd)
        is_past = race_date < date.today().isoformat()
        ttl = (
            self.settings.scraper.ttl_seconds.race_list_past
            if is_past
            else self.settings.scraper.ttl_seconds.race_list_upcoming
        )
        resp = self.client.get(
            url,
            cache_type="win5_result",
            ttl_seconds=ttl,
            force_refresh=force_refresh,
        )
        parsed = parse_win5_result(resp.decode_text(), race_date=race_date)
        if (
            is_past
            and not force_refresh
            and resp.from_cache
            and not parsed["is_finished"]
            and not parsed["is_canceled"]
        ):
            logger.info("過去日(%s)のWIN5結果キャッシュが未確定のため最新を再取得します。", race_date)
            resp = self.client.get(
                url,
                cache_type="win5_result",
                ttl_seconds=ttl,
                force_refresh=True,
            )
            parsed = parse_win5_result(resp.decode_text(), race_date=race_date)

        payouts = parsed.get("payouts") or []
        if not payouts:
            if parsed.get("is_carryover"):
                logger.info("WIN5 (%s): 的中なし（キャリーオーバー）", race_date)
            elif parsed.get("is_canceled"):
                logger.info("WIN5 (%s): 開催中止・不成立", race_date)
            return 0

        anchor_race_id: Optional[str] = None
        leg_ids = list(parsed.get("leg_race_ids") or [])
        with self.repo.connect() as conn:
            for cand_id in reversed(leg_ids):
                row = conn.execute("SELECT race_id FROM races WHERE race_id = ?;", (cand_id,)).fetchone()
                if row is not None:
                    anchor_race_id = str(row["race_id"])
                    break
            if anchor_race_id is None:
                row = conn.execute(
                    """
                    SELECT race_id FROM races
                    WHERE race_date = ? AND is_win5_leg = 1
                    ORDER BY race_id DESC LIMIT 1;
                    """,
                    (race_date,),
                ).fetchone()
                if row is not None:
                    anchor_race_id = str(row["race_id"])
            if anchor_race_id is None:
                row = conn.execute(
                    """
                    SELECT race_id FROM races
                    WHERE race_date = ?
                    ORDER BY race_id DESC LIMIT 1;
                    """,
                    (race_date,),
                ).fetchone()
                if row is not None:
                    anchor_race_id = str(row["race_id"])

        if anchor_race_id is None:
            logger.warning("WIN5払戻金の紐付け先race_idがDBに見つかりません: %s", race_date)
            return 0

        return self.repo.upsert_payouts(anchor_race_id, payouts)

    def refresh_race_shutuba_conditions(
        self,
        race_id: str,
        race_date: str,
        force_refresh: bool = True,
    ) -> dict[str, Any]:
        """発走前レースの出馬表から当日馬体重・馬場状態・天候・取消状況のみを安全に再取得・差分更新する。

        取得失敗・馬体重未発表時は例外を送出せず、既存DB値を保持したまま結果dictを返す。
        """
        url = SHUTUBA_URL.format(race_id=race_id)
        try:
            resp = self.client.get(
                url,
                cache_type="shutuba",
                ttl_seconds=self.settings.scraper.ttl_seconds.shutuba,
                force_refresh=force_refresh,
            )
            parsed = parse_shutuba(resp.decode_text(), race_id=race_id, race_date=race_date, source_url=url)
            race_info = parsed.get("race") or {}
            entries = parsed.get("entries") or []
            weights_available = sum(1 for e in entries if e.get("horse_weight") is not None)
            upd = self.repo.update_raceday_conditions(
                race_id=race_id,
                track_condition=race_info.get("track_condition"),
                weather=race_info.get("weather"),
                entry_updates=entries,
            )
            return {
                "race_id": race_id,
                "fetched": True,
                "weights_available": weights_available,
                "total_entries": len(entries),
                "track_condition": race_info.get("track_condition"),
                "weather": race_info.get("weather"),
                **upd,
            }
        except Exception as exc:
            logger.warning("当日出馬表（馬体重・馬場状態）の再取得をスキップします (%s): %s", race_id, exc)
            return {
                "race_id": race_id,
                "fetched": False,
                "skipped_finished": False,
                "track_condition_changed": False,
                "weather_changed": False,
                "weights_updated": 0,
                "scratched_updated": 0,
                "weights_available": 0,
                "has_changes": False,
                "error": str(exc),
            }

    def collect_upcoming_race(
        self,
        race_id: str,
        race_date: str,
        include_past5: bool = True,
        include_odds: bool = True,
        force_refresh: bool = False,
        require_confirmed_frames: bool = True,
        frame_retry_attempts: int = 2,
        frame_retry_wait_sec: float = 10.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> tuple[int, int, int]:
        """開催前レースの出馬表・過去5走・最新オッズを取得しSQLiteへ保存する（枠順未確定時は自動再試行）。"""
        url = SHUTUBA_URL.format(race_id=race_id)
        parsed: Optional[dict] = None
        attempts = max(1, int(frame_retry_attempts))

        for attempt in range(1, attempts + 1):
            resp = self.client.get(
                url,
                cache_type="shutuba",
                ttl_seconds=self.settings.scraper.ttl_seconds.shutuba,
                force_refresh=(force_refresh or attempt > 1),
            )
            cand = parse_shutuba(resp.decode_text(), race_id=race_id, race_date=race_date, source_url=url)
            if not require_confirmed_frames or has_confirmed_frame_and_numbers(cand["entries"]):
                parsed = cand
                break
            if attempt < attempts:
                wait = frame_retry_wait_sec * (2 ** (attempt - 1))
                logger.warning(
                    "枠順/馬番が未確定のため %.1f秒後に再取得します (%s, 試行 %d/%d)",
                    wait,
                    race_id,
                    attempt,
                    attempts,
                )
                if wait > 0:
                    sleep_fn(wait)

        if parsed is None:
            raise FrameNotReadyError(f"枠番・馬番がまだ確定していません: {race_id} ({race_date})")

        self.repo.upsert_race(parsed["race"])
        entries_n = self.repo.upsert_entries(race_id, parsed["entries"])

        past_n = 0
        if include_past5:
            past_url = SHUTUBA_PAST_URL.format(race_id=race_id)
            past_resp = self.client.get(
                past_url,
                cache_type="shutuba_past",
                ttl_seconds=self.settings.scraper.ttl_seconds.shutuba,
                force_refresh=force_refresh,
            )
            for hid, runs in parse_shutuba_past5(past_resp.decode_text()).items():
                past_n += self.repo.upsert_horse_past_runs(hid, runs)

        odds_n = 0
        if include_odds:
            try:
                odds_n = self.collect_race_odds(
                    race_id=race_id,
                    is_final=False,
                    force_refresh=force_refresh,
                )
            except Exception as exc:
                logger.warning("開催前オッズ未反映/取得スキップ (%s): %s", race_id, exc)
        return entries_n, past_n, odds_n

    def collect_race_odds(
        self,
        race_id: str,
        bet_types: tuple[str, ...] = ("tansho", "fukusho", "umaren", "wide", "sanrenpuku"),
        is_final: bool = True,
        force_refresh: bool = False,
    ) -> int:
        """JRAオッズAPIから指定券種のオッズを取得しSQLiteへ保存する。"""
        by_api_type: dict[int, list[str]] = {}
        for bt in bet_types:
            api_type = ODDS_TYPE_MAP[bt][0]
            by_api_type.setdefault(api_type, []).append(bt)

        ttl = None if is_final else self.settings.scraper.ttl_seconds.odds
        total_saved = 0
        for api_type, bts in by_api_type.items():
            url = ODDS_API_URL.format(race_id=race_id, api_type=api_type)
            resp = self.client.get(
                url,
                cache_type=f"odds_type{api_type}",
                ttl_seconds=ttl,
                force_refresh=force_refresh,
            )
            parsed = parse_jra_odds_json(resp.decode_text(), tuple(bts))
            for bt, rows in parsed.items():
                if rows:
                    total_saved += self.repo.insert_odds_snapshots(
                        race_id=race_id,
                        bet_type=bt,
                        odds_rows=rows,
                        is_final=is_final,
                    )
        return total_saved

    def collect_date(
        self,
        race_date: str,
        min_race_num: int = 1,
        max_race_num: int = 12,
        include_past5: bool = True,
        include_odds: bool = False,
        only_finished: bool = True,
        force_refresh: bool = False,
        require_confirmed_frames: bool = True,
        skip_already_ready: bool = False,
    ) -> CollectSummary:
        """指定開催日の対象レースを一括収集し、欠損・枠順未確定レースも追跡する。"""
        summary = CollectSummary(dates_processed=1)
        items = self.fetch_race_list_for_date(race_date, force_refresh=force_refresh)
        targets = [it for it in items if min_race_num <= it.race_num <= max_race_num]
        summary.expected_races = len(targets)

        for it in targets:
            if it.is_canceled:
                self.repo.upsert_race(
                    {
                        "race_id": it.race_id,
                        "race_date": race_date,
                        "venue_code": it.venue_code,
                        "venue_name": it.venue_name,
                        "race_num": it.race_num,
                        "race_name": it.race_name,
                        "surface": it.surface,
                        "distance": it.distance,
                        "grade_class": it.grade_class,
                        "class_level": it.class_level,
                        "field_size": it.field_size,
                        "is_win5_leg": int(it.is_win5_leg),
                        "is_finished": 0,
                        "race_status": "CANCELED",
                    }
                )
                summary.canceled_race_ids.append(it.race_id)
                continue
            if only_finished and not it.is_finished:
                summary.incomplete_race_ids.append(it.race_id)
                continue
            if skip_already_ready and self._is_race_ready_in_db(it.race_id, only_finished=only_finished):
                with self.repo.connect() as conn:
                    st_row = conn.execute(
                        "SELECT race_status FROM races WHERE race_id = ?;",
                        (it.race_id,),
                    ).fetchone()
                if st_row and str(st_row["race_status"] or "") == "CANCELED":
                    summary.canceled_race_ids.append(it.race_id)
                else:
                    summary.races_saved += 1
                continue
            try:
                if it.is_finished:
                    e_n, p_n, past_n, o_n = self.collect_race_result(
                        race_id=it.race_id,
                        race_date=race_date,
                        include_past5=include_past5,
                        include_odds=include_odds,
                        is_win5_leg=it.is_win5_leg,
                        force_refresh=force_refresh,
                    )
                    if (e_n, p_n, past_n, o_n) == (0, 0, 0, 0):
                        with self.repo.connect() as conn:
                            st_row = conn.execute(
                                "SELECT race_status FROM races WHERE race_id = ?;",
                                (it.race_id,),
                            ).fetchone()
                        if st_row and str(st_row["race_status"] or "") == "CANCELED":
                            summary.canceled_race_ids.append(it.race_id)
                            continue
                    summary.races_saved += 1
                    summary.entries_saved += e_n
                    summary.payouts_saved += p_n
                    summary.past_runs_saved += past_n
                    summary.odds_saved += o_n
                else:
                    e_n, past_n, o_n = self.collect_upcoming_race(
                        race_id=it.race_id,
                        race_date=race_date,
                        include_past5=include_past5,
                        include_odds=include_odds,
                        force_refresh=force_refresh,
                        require_confirmed_frames=require_confirmed_frames,
                    )
                    summary.races_saved += 1
                    summary.entries_saved += e_n
                    summary.past_runs_saved += past_n
                    summary.odds_saved += o_n
            except FrameNotReadyError as exc:
                logger.warning("枠順/結果未確定のため待機対象に記録 %s (%s): %s", it.race_id, race_date, exc)
                summary.incomplete_race_ids.append(it.race_id)
            except Exception as exc:
                logger.warning("レース %s (%s) の収集をスキップしました: %s", it.race_id, race_date, exc)
                summary.skipped_race_ids.append(it.race_id)

        if any(it.is_win5_leg and it.is_finished for it in items):
            try:
                w5_n = self.collect_win5_payout(race_date=race_date, force_refresh=force_refresh)
                summary.win5_payouts_saved += w5_n
                summary.payouts_saved += w5_n
            except Exception as exc:
                logger.warning("WIN5払戻金の取得をスキップしました (%s): %s", race_date, exc)

        summary.cache_hits = self.client.stats.cache_hits
        summary.network_requests = self.client.stats.network_requests
        return summary

    def collect_date_with_retry(
        self,
        race_date: str,
        min_race_num: int = 9,
        max_race_num: int = 12,
        include_past5: bool = True,
        include_odds: bool = False,
        only_finished: bool = False,
        require_confirmed_frames: bool = True,
        max_wait_minutes: float = 75.0,
        retry_interval_seconds: float = 600.0,
        max_attempts: Optional[int] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> RetryOutcome[CollectSummary]:
        """混雑エラー・枠順発表遅延等で未完了レースが残った場合、十分な間隔を空けて断続リトライする。"""

        def _attempt(idx: int) -> tuple[bool, CollectSummary, str]:
            summ = self.collect_date(
                race_date=race_date,
                min_race_num=min_race_num,
                max_race_num=max_race_num,
                include_past5=include_past5,
                include_odds=include_odds,
                only_finished=only_finished,
                force_refresh=(idx > 1),
                require_confirmed_frames=require_confirmed_frames,
                skip_already_ready=(idx > 1),
            )
            if summ.is_complete:
                return True, summ, f"{race_date}: 全{summ.expected_races}Rの取得完了"
            reason = (
                f"{race_date}: expected={summ.expected_races}, saved={summ.races_saved}, "
                f"incomplete={len(summ.incomplete_race_ids)}, skipped={len(summ.skipped_race_ids)}"
            )
            return False, summ, reason

        return run_intermittent_retry(
            attempt_fn=_attempt,
            max_wait_minutes=max_wait_minutes,
            retry_interval_seconds=retry_interval_seconds,
            max_attempts=max_attempts,
            sleep_fn=sleep_fn,
            monotonic_fn=monotonic_fn,
        )
