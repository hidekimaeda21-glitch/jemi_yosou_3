"""netkeiba 開催カレンダー＆開催日レース一覧パーサー。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from bs4 import BeautifulSoup

from jemi_yosou.scraper.constants import (
    JRA_VENUE_CODE_TO_NAME,
    infer_grade_class,
    parse_surface_distance_direction,
)


@dataclass(frozen=True)
class RaceListItem:
    race_id: str
    race_date: str  # YYYY-MM-DD
    venue_code: str
    venue_name: str
    race_num: int
    race_name: str
    surface: str
    distance: Optional[int]
    field_size: Optional[int]
    grade_class: str
    class_level: float
    is_win5_leg: bool
    is_finished: bool
    is_canceled: bool = False


GRADE_ICON_CLASS_MAP: dict[str, str] = {
    "Icon_GradeType1": "G1",
    "Icon_GradeType2": "G2",
    "Icon_GradeType3": "G3",
    "Icon_GradeType5": "OP",
    "Icon_GradeType15": "L",
    "Icon_GradeType16": "3勝",
    "Icon_GradeType17": "2勝",
    "Icon_GradeType18": "1勝",
}


def parse_calendar_dates(html: str) -> list[str]:
    """calendar.html から開催日（YYYY-MM-DD）の昇順リストを抽出する。"""
    raw_dates = sorted(set(re.findall(r"kaisai_date=(\d{8})", html)))
    return [f"{d[0:4]}-{d[4:6]}-{d[6:8]}" for d in raw_dates]


def parse_race_list_sub(html: str, race_date: str) -> list[RaceListItem]:
    """race_list_sub.html から当該開催日のJRA全レース一覧を抽出する。"""
    soup = BeautifulSoup(html, "lxml")
    items: list[RaceListItem] = []
    seen_ids: set[str] = set()

    for li in soup.select("li.RaceList_DataItem"):
        link = li.select_one("a[href*='race_id=']")
        if not link:
            continue
        href = str(link.get("href", ""))
        m = re.search(r"race_id=(\d{12})", href)
        if not m:
            continue
        race_id = m.group(1)
        if race_id in seen_ids:
            continue
        seen_ids.add(race_id)

        venue_code = race_id[4:6]
        venue_name = JRA_VENUE_CODE_TO_NAME.get(venue_code, f"不明({venue_code})")
        race_num = int(race_id[10:12])

        title_el = li.select_one(".ItemTitle")
        race_name = title_el.get_text(" ", strip=True) if title_el else ""

        icon_classes: set[str] = set()
        for sp in li.select("span"):
            for c in sp.get("class") or []:
                icon_classes.add(c)

        # Icon_GradeType13 は netkeiba における WIN5 対象レースアイコン
        is_win5_leg = "Icon_GradeType13" in icon_classes

        # グレード推定（アイコンクラスを優先し、なければレース名から推定）
        grade_hint = ""
        for cls_name, grade_label in GRADE_ICON_CLASS_MAP.items():
            if cls_name in icon_classes:
                grade_hint = grade_label
                break
        grade_class, class_level = infer_grade_class(race_name, grade_hint)

        long_el = li.select_one(".RaceList_ItemLong")
        long_text = long_el.get_text(" ", strip=True) if long_el else ""
        surface, distance, _ = parse_surface_distance_direction(long_text)

        num_el = li.select_one(".RaceList_Itemnumber")
        num_text = num_el.get_text(" ", strip=True) if num_el else ""
        m_num = re.search(r"(\d+)\s*頭", num_text)
        field_size = int(m_num.group(1)) if m_num else None

        is_finished = "result.html" in href
        # レース名に「中止」等が含まれる誤検知を避け、タイトル要素を除いたテキストで中止判定
        status_parts: list[str] = []
        for el in li.select(".RaceList_Itemtime, .RaceList_Item02, span"):
            if title_el is not None and el is title_el:
                continue
            status_parts.append(el.get_text(" ", strip=True))
        status_text = " ".join(status_parts)
        is_canceled = (not is_finished) and bool(
            re.search(r"開催中止|競走中止|レース中止|開催取[り]?やめ|競走取[り]?やめ|取止め|中止|取止", status_text)
        )

        items.append(
            RaceListItem(
                race_id=race_id,
                race_date=race_date,
                venue_code=venue_code,
                venue_name=venue_name,
                race_num=race_num,
                race_name=race_name,
                surface=surface,
                distance=distance,
                field_size=field_size,
                grade_class=grade_class,
                class_level=class_level,
                is_win5_leg=is_win5_leg,
                is_finished=is_finished,
                is_canceled=is_canceled,
            )
        )

    items.sort(key=lambda x: (x.venue_code, x.race_num))
    return items
