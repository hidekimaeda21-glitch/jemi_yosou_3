"""JRA開催日自動判定モジュール（平日・祝日・3日間開催・代替開催に完全対応）。

netkeiba の公式開催カレンダーを参照し、以下のルールで対象開催日を自動判定する（すべて JST 基準）：
- `predict`（毎日 12:00 JST 起動）：
  * 翌日（today + 1日）が JRA 開催日なら対象あり。
  * 当日（today）も JRA 開催日であれば [today, tomorrow] の2日分を保持し、当日画面を消さずに翌日分を追加する。
  * 翌日に JRA 開催がなければ空リスト [] を返し、無駄な再学習・push を行わずに正常終了する。
- `refresh-odds`（毎日 08:30 / 13:00 JST 起動）：
  * 当日（today）が JRA 開催日なら対象あり（翌日も開催かつ既にDB出馬表があれば [today, tomorrow]）。
  * 当日に JRA 開催がなければ空リスト [] を返して正常終了する。
- `collect-results`（毎日 07:00 JST 起動）：
  * 前日（today - 1日）が JRA 開催日なら [yesterday] を対象に確定結果・払戻金収集＆全5区分自動精算を実行。
  * 前日に JRA 開催がなければ空リスト [] を返して正常終了する。
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Optional

JST = timezone(timedelta(hours=9))
logger = logging.getLogger(__name__)


def _collect_calendar_dates_for_span(
    fetch_month_fn: Callable[[int, int], list[str]],
    probe_dates: list[date],
) -> set[str]:
    """月跨ぎ・年跨ぎ（例: 12/31 -> 1/1 や 1/4 -> 1/5）に対応して必要月のJRA開催日を集合で返す。"""
    months = sorted({(d.year, d.month) for d in probe_dates})
    found: set[str] = set()
    for y, m in months:
        try:
            for ds in fetch_month_fn(y, m):
                found.add(str(ds))
        except Exception as exc:
            logger.warning("JRA開催カレンダー取得エラー (%04d-%02d): %s", y, m, exc)
    return found


def resolve_jra_schedule_dates(
    mode: str,
    fetch_month_fn: Callable[[int, int], list[str]],
    now_jst: Optional[datetime] = None,
    has_race_list_fn: Optional[Callable[[str], bool]] = None,
) -> list[str]:
    """JRA公式カレンダー（＋任意で代替開催レース一覧確認）から実行対象の開催日リストを返す。

    対象日にJRA開催がない場合は空リスト [] を返す。
    """
    now = now_jst or datetime.now(JST)
    today = now.date()
    yesterday = today - timedelta(days=1)
    tomorrow = today + timedelta(days=1)

    kaisai_dates = _collect_calendar_dates_for_span(fetch_month_fn, [yesterday, today, tomorrow])

    def _is_kaisai_day(d: date) -> bool:
        ds = d.isoformat()
        if ds in kaisai_dates:
            return True
        # 雪・台風等による急遽の平日代替開催でカレンダー反映が遅れた場合に備えたレース一覧フォールバック確認
        if has_race_list_fn is not None:
            try:
                if has_race_list_fn(ds):
                    return True
            except Exception as exc:
                logger.warning("レース一覧フォールバック確認失敗 (%s): %s", ds, exc)
        return False

    if mode == "predict":
        if not _is_kaisai_day(tomorrow):
            return []
        dates = [tomorrow.isoformat()]
        if _is_kaisai_day(today):
            dates.insert(0, today.isoformat())
        return dates

    if mode == "refresh-odds":
        dates: list[str] = []
        if _is_kaisai_day(today):
            dates.append(today.isoformat())
        # 前売り開始後（19:00 JST〜）は翌日開催分の最新オッズ反映にも対応（例: 金曜21:00→土曜、土曜21:00→日曜）
        if now.hour >= 19 and _is_kaisai_day(tomorrow):
            dates.append(tomorrow.isoformat())
        return dates

    if mode == "collect-results":
        if not _is_kaisai_day(yesterday):
            return []
        return [yesterday.isoformat()]

    return []
