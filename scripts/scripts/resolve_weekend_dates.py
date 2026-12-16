#!/usr/bin/env python3
"""JST（日本標準時）を基準に、JRA開催日（土日・祝日・平日・代替開催）を自動解決するヘルパー。

- `--check-jra-calendar` 指定時：
  netkeiba公式JRAカレンダー（＋レース一覧フォールバック）をライブ参照し、
  * `predict`         : 翌日（today+1日）にJRA開催がある場合のみ対象日を返す（当日開催もあれば2日分保持）
  * `refresh-odds`    : 当日（today）にJRA開催がある場合のみ対象日を返す
  * `collect-results` : 前日（today-1日）にJRA開催がある場合のみ対象日を返す
  対象日にJRA開催がない場合は空行を出力して終了コード0で終了する。
- オプション未指定時：従来の週末土日フォールバック解決（既存テスト互換）を返す。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

JST = timezone(timedelta(hours=9))


def resolve_target_dates(mode: str, now_jst: datetime | None = None) -> list[str]:
    """オフライン週末フォールバック（既存互換）：実行曜日とモードに応じて土日を返す。"""
    now = now_jst or datetime.now(JST)
    today = now.date()
    wd = today.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6

    if mode == "collect-results":
        days_since_sat = (wd - 5) % 7
        sat = today - timedelta(days=days_since_sat)
        sun = sat + timedelta(days=1)
        return [sat.isoformat(), sun.isoformat()]

    if wd <= 5:
        sat = today + timedelta(days=(5 - wd))
    else:
        sat = today - timedelta(days=1)
    sun = sat + timedelta(days=1)
    return [sat.isoformat(), sun.isoformat()]


def resolve_live_calendar_dates(mode: str, now_jst: datetime | None = None) -> list[str]:
    """netkeiba公式JRAカレンダーを参照し、平日・祝日・代替開催を含む実際の開催日を解決する。"""
    from jemi_yosou.config import load_settings
    from jemi_yosou.scraper.collector import NetkeibaCollector
    from jemi_yosou.scraper.schedule_checker import resolve_jra_schedule_dates

    settings = load_settings()
    collector = NetkeibaCollector(settings)
    return resolve_jra_schedule_dates(
        mode=mode,
        fetch_month_fn=lambda y, m: collector.fetch_kaisai_dates(y, m, force_refresh=False),
        now_jst=now_jst,
        has_race_list_fn=lambda ds: len(collector.fetch_race_list_for_date(ds, force_refresh=False)) > 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="JST基準 JRA開催日自動判定ヘルパー")
    parser.add_argument(
        "--mode",
        choices=["predict", "refresh-odds", "collect-results"],
        default="predict",
    )
    parser.add_argument(
        "--check-jra-calendar",
        action="store_true",
        help="netkeibaのJRA公式開催カレンダーを参照し、平日・祝日開催も含めて正確に判定する",
    )
    args = parser.parse_args()
    dates = resolve_live_calendar_dates(args.mode) if args.check_jra_calendar else resolve_target_dates(args.mode)
    print(" ".join(dates))


if __name__ == "__main__":
    main()
