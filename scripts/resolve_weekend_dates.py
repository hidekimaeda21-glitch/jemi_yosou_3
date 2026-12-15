#!/usr/bin/env python3
"""JST（日本標準時）を基準に、GitHub Actions 実行時の今週末JRA開催日（土日）を自動算出するヘルパー。"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

JST = timezone(timedelta(hours=9))


def resolve_target_dates(mode: str, now_jst: datetime | None = None) -> list[str]:
    """実行曜日とモードに応じて対象開催日（YYYY-MM-DD）を返す。

    - predict: 今週末の土・日（金曜は翌日土曜＆翌々日日曜、
      土曜は当日土曜＆翌日日曜、日曜は前日土曜＆当日日曜）
    - collect-results: 直近終了した土・日（月曜実行なら前々日土曜＆前日日曜）
    """
    now = now_jst or datetime.now(JST)
    today = now.date()
    wd = today.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6

    if mode == "collect-results":
        # 直近の土曜日を求める（月曜wd=0 -> -2日、日曜wd=6 -> -1日）
        days_since_sat = (wd - 5) % 7
        sat = today - timedelta(days=days_since_sat)
        sun = sat + timedelta(days=1)
        return [sat.isoformat(), sun.isoformat()]

    # predict / refresh-odds 向け：今週の土日
    if wd <= 5:
        sat = today + timedelta(days=(5 - wd))
    else:
        # 日曜実行時は前日土曜＋当日日曜を保持（土日タブ切替を維持）
        sat = today - timedelta(days=1)
    sun = sat + timedelta(days=1)
    return [sat.isoformat(), sun.isoformat()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["predict", "refresh-odds", "collect-results"], default="predict")
    args = parser.parse_args()
    dates = resolve_target_dates(args.mode)
    print(" ".join(dates))


if __name__ == "__main__":
    main()
