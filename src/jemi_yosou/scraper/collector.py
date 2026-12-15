"""netkeiba データ収集パイプライン（キャッシュ優先・中断再開対応・サーバー負荷配慮）。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Optional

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
from jemi_yosou.scraper.result_parser import parse_race_result
from jemi_yosou.scraper.shutuba_parser import parse_shutuba, parse_shutuba_past5

logger = logging.getLogger(__name__)

CALENDAR_URL = "https://race.netkeiba.com/top/calendar.html?year={year}&month={month}"
RACE_LIST_SUB_URL = "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={ymd}"
RESULT_URL = "https://race.netkeiba.com/race/result.html?race_id={race_id}"
SHUTUBA_URL = "https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
SHUTUBA_PAST_URL = "https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}"
ODDS_API_URL = "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type={api_type}"


@dataclass
class CollectSummary:
    dates_processed: int = 0
    races_saved: int = 0
    entries_saved: int = 0
    payouts_saved: int = 0
    past_runs_saved: int = 0
    odds_saved: int = 0
    cache_hits: int = 0
    network_requests: int = 0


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

    def fetch_kaisai_dates(self, year: int, month: int) -> list[str]:
        """指定年月のJRA開催日一覧（YYYY-MM-DD）を取得する。"""
        url = CALENDAR_URL.format(year=year, month=month)
        today = date.today()
        is_past_month = (year, month) < (today.year, today.month)
        ttl = None if is_past_month else self.settings.scraper.ttl_seconds.race_list_upcoming
        resp = self.client.get(url, cache_type="calendar", ttl_seconds=ttl)
        return parse_calendar_dates(resp.decode_text())

    def fetch_race_list_for_date(self, race_date: str, force_refresh: bool = False) -> list[RaceListItem]:
        """指定開催日（YYYY-MM-DD）のレース一覧を取得する。"""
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
        return parse_race_list_sub(resp.decode_text(), race_date=race_date)

    def collect_race_result(
        self,
        race_id: str,
        race_date: str,
        include_past5: bool = True,
        include_odds: bool = False,
        is_win5_leg: Optional[bool] = None,
    ) -> tuple[int, int, int, int]:
        """1レース分の確定結果・払戻金・（任意で過去5走・オッズ）を取得しSQLiteへ保存する。"""
        url = RESULT_URL.format(race_id=race_id)
        resp = self.client.get(
            url,
            cache_type="race_result",
            ttl_seconds=self.settings.scraper.ttl_seconds.race_result,
        )
        parsed = parse_race_result(
            resp.decode_text(),
            race_id=race_id,
            race_date=race_date,
            source_url=url,
        )
        if is_win5_leg is not None:
            parsed["race"]["is_win5_leg"] = int(is_win5_leg)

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
            )
            past_map = parse_shutuba_past5(past_resp.decode_text())
            for hid, runs in past_map.items():
                past_n += self.repo.upsert_horse_past_runs(hid, runs)

        odds_n = 0
        if include_odds:
            odds_n = self.collect_race_odds(race_id=race_id, is_final=True)

        return entries_n, payouts_n, past_n, odds_n

    def collect_upcoming_race(
        self,
        race_id: str,
        race_date: str,
        include_past5: bool = True,
        include_odds: bool = True,
        force_refresh: bool = False,
    ) -> tuple[int, int, int]:
        """開催前レースの出馬表・過去5走・最新オッズを取得しSQLiteへ保存する。"""
        url = SHUTUBA_URL.format(race_id=race_id)
        resp = self.client.get(
            url,
            cache_type="shutuba",
            ttl_seconds=self.settings.scraper.ttl_seconds.shutuba,
            force_refresh=force_refresh,
        )
        parsed = parse_shutuba(resp.decode_text(), race_id=race_id, race_date=race_date, source_url=url)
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
            odds_n = self.collect_race_odds(
                race_id=race_id,
                is_final=False,
                force_refresh=force_refresh,
            )
        return entries_n, past_n, odds_n

    def collect_race_odds(
        self,
        race_id: str,
        bet_types: tuple[str, ...] = ("tansho", "fukusho", "umaren", "wide", "sanrenpuku"),
        is_final: bool = True,
        force_refresh: bool = False,
    ) -> int:
        """JRAオッズAPIから指定券種のオッズを取得しSQLiteへ保存する。"""
        # API typeごとにグルーピングしてリクエスト数を最小化（type=1で単勝・複勝を同時取得）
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
    ) -> CollectSummary:
        """指定開催日の対象レースを一括収集する。"""
        summary = CollectSummary(dates_processed=1)
        items = self.fetch_race_list_for_date(race_date)
        targets = [it for it in items if min_race_num <= it.race_num <= max_race_num]
        for it in targets:
            if only_finished and not it.is_finished:
                continue
            try:
                if it.is_finished:
                    e_n, p_n, past_n, o_n = self.collect_race_result(
                        race_id=it.race_id,
                        race_date=race_date,
                        include_past5=include_past5,
                        include_odds=include_odds,
                        is_win5_leg=it.is_win5_leg,
                    )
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
                    )
                    summary.races_saved += 1
                    summary.entries_saved += e_n
                    summary.past_runs_saved += past_n
                    summary.odds_saved += o_n
            except Exception as exc:
                logger.warning("レース %s (%s) の収集をスキップしました: %s", it.race_id, race_date, exc)
                continue

        summary.cache_hits = self.client.stats.cache_hits
        summary.network_requests = self.client.stats.network_requests
        return summary
