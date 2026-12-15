"""netkeiba 出馬表（shutuba.html）＆全出走馬の過去5走（shutuba_past.html）パーサー。

shutuba_past.html を使うことで、1レースたった1リクエストで全出走馬の過去5走を取得でき、
netkeibaサーバーへの負荷を1/15以下に抑えつつ高精度な特徴量基盤を構築できる。
"""

from __future__ import annotations

import re
from typing import Any, Optional

from bs4 import BeautifulSoup

from jemi_yosou.scraper.constants import (
    JRA_VENUE_CODE_TO_NAME,
    infer_grade_class,
    parse_horse_weight,
    parse_surface_distance_direction,
    parse_time_to_seconds,
)


def _extract_id(href: str, pattern: str) -> Optional[str]:
    m = re.search(pattern, href or "")
    return m.group(1) if m else None


def _parse_int(text: str) -> Optional[int]:
    m = re.search(r"\d+", (text or "").replace(",", ""))
    return int(m.group(0)) if m else None


def _parse_float(text: str) -> Optional[float]:
    s = (text or "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def parse_shutuba(
    html: str,
    race_id: str,
    race_date: Optional[str] = None,
    source_url: Optional[str] = None,
) -> dict[str, Any]:
    """race.netkeiba.com/race/shutuba.html から出馬表メタ情報と出走馬一覧を抽出する。"""
    soup = BeautifulSoup(html, "lxml")

    resolved_date = race_date
    if not resolved_date:
        title_txt = soup.title.get_text(" ", strip=True) if soup.title else ""
        m_d = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", title_txt)
        if m_d:
            resolved_date = f"{int(m_d.group(1)):04d}-{int(m_d.group(2)):02d}-{int(m_d.group(3)):02d}"
        else:
            resolved_date = f"{race_id[0:4]}-01-01"

    race_name_el = soup.select_one(".RaceName")
    race_name = race_name_el.get_text(" ", strip=True) if race_name_el else ""
    icon_classes: set[str] = set()
    if race_name_el:
        for sp in race_name_el.select("span"):
            for c in sp.get("class") or []:
                icon_classes.add(c)
    is_win5_leg = 1 if "Icon_GradeType13" in icon_classes else 0

    data01_txt = soup.select_one(".RaceData01").get_text(" ", strip=True) if soup.select_one(".RaceData01") else ""
    data02_txt = soup.select_one(".RaceData02").get_text(" ", strip=True) if soup.select_one(".RaceData02") else ""
    surface, distance, direction = parse_surface_distance_direction(data01_txt)
    grade_class, class_level = infer_grade_class(race_name, data02_txt)
    m_st = re.search(r"(\d{1,2}:\d{2})", data01_txt)
    start_time = m_st.group(1) if m_st else None

    weather: Optional[str] = None
    m_w = re.search(r"天候\s*:\s*([^\s/]+)", data01_txt)
    if m_w:
        weather = m_w.group(1).strip()
    track_condition: Optional[str] = None
    for cand in ("不良", "稍重", "良", "重"):
        if cand in data01_txt:
            track_condition = cand
            break

    entries: list[dict[str, Any]] = []
    for tr in soup.select("table.Shutuba_Table tr.HorseList"):
        # 取消馬（Cancelクラス）を判定
        tr_classes = set(tr.get("class") or [])
        is_canceled = "Cancel" in tr_classes

        tds = tr.select("td")
        if len(tds) < 8:
            continue

        frame_num = _parse_int(tds[0].get_text("", strip=True))
        horse_num = _parse_int(tds[1].get_text("", strip=True))
        if horse_num is None:
            continue

        horse_a = tr.select_one("td.HorseInfo a[href*='/horse/']") or tr.select_one("a[href*='/horse/']")
        horse_name = horse_a.get_text("", strip=True) if horse_a else tds[3].get_text("", strip=True)
        horse_id = (
            _extract_id(str(horse_a.get("href", "")) if horse_a else "", r"/horse/(\w+)")
            or f"unknown_{race_id}_{horse_num}"
        )

        sex_age_td = tr.select_one("td.Barei") or tds[4]
        sex_age = sex_age_td.get_text("", strip=True)
        sex = sex_age[0] if sex_age else None
        age = _parse_int(sex_age[1:]) if len(sex_age) > 1 else None

        weight_carried = _parse_float(tds[5].get_text("", strip=True))

        jockey_a = tr.select_one("td.Jockey a") or tds[6].select_one("a")
        jockey_name = jockey_a.get_text("", strip=True) if jockey_a else tds[6].get_text("", strip=True)
        jockey_id = _extract_id(str(jockey_a.get("href", "")) if jockey_a else "", r"/jockey/(?:result/recent/)?(\w+)")

        trainer_td = tr.select_one("td.Trainer") or tds[7]
        trainer_a = trainer_td.select_one("a")
        trainer_name = trainer_td.get_text(" ", strip=True) or None
        trainer_id = _extract_id(
            str(trainer_a.get("href", "")) if trainer_a else "", r"/trainer/(?:result/recent/)?(\w+)"
        )

        weight_td = tr.select_one("td.Weight") or (tds[8] if len(tds) > 8 else None)
        horse_weight, weight_diff = (
            parse_horse_weight(weight_td.get_text("", strip=True).replace(" ", "")) if weight_td else (None, None)
        )

        odds_td = tr.select_one("td.Popular") or (tds[9] if len(tds) > 9 else None)
        win_odds = _parse_float(odds_td.get_text("", strip=True)) if odds_td else None
        pop_td = tr.select_one("td.Popular_Ninki") or (tds[10] if len(tds) > 10 else None)
        popularity = _parse_int(pop_td.get_text("", strip=True)) if pop_td else None

        entries.append(
            {
                "horse_num": horse_num,
                "frame_num": frame_num,
                "horse_id": horse_id,
                "horse_name": horse_name,
                "sex": sex,
                "age": age,
                "weight_carried": weight_carried,
                "jockey_id": jockey_id,
                "jockey_name": jockey_name,
                "trainer_id": trainer_id,
                "trainer_name": trainer_name,
                "horse_weight": horse_weight,
                "weight_diff": weight_diff,
                "finish_pos": None,
                "finish_status": "取消" if is_canceled else "UPCOMING",
                "finish_time_sec": None,
                "margin": None,
                "last_3f": None,
                "corner_positions": None,
                "win_odds": win_odds,
                "popularity": popularity,
                "prize_man_yen": None,
            }
        )

    venue_code = race_id[4:6]
    race = {
        "race_id": race_id,
        "race_date": resolved_date,
        "venue_code": venue_code,
        "venue_name": JRA_VENUE_CODE_TO_NAME.get(venue_code, f"不明({venue_code})"),
        "race_num": int(race_id[10:12]),
        "race_name": race_name,
        "start_time": start_time,
        "surface": surface,
        "distance": distance,
        "direction": direction,
        "weather": weather,
        "track_condition": track_condition,
        "grade_class": grade_class,
        "class_level": class_level,
        "field_size": len(entries) if entries else None,
        "is_win5_leg": is_win5_leg,
        "is_finished": 0,
        "source_url": source_url,
    }
    return {"race": race, "entries": entries}


def parse_shutuba_past5(html: str) -> dict[str, list[dict[str, Any]]]:
    """race.netkeiba.com/race/shutuba_past.html から全出走馬の過去5走データを抽出する。

    Returns:
        {horse_id: [past_run_dict, ...]}
    """
    soup = BeautifulSoup(html, "lxml")
    result: dict[str, list[dict[str, Any]]] = {}

    for tr in soup.select("table.Shutuba_Past5_Table tbody tr.HorseList"):
        horse_a = tr.select_one("td.Horse_Info a[href*='/horse/']") or tr.select_one("a[href*='/horse/']")
        if not horse_a:
            continue
        horse_id = _extract_id(str(horse_a.get("href", "")), r"/horse/(\w+)")
        if not horse_id:
            continue

        runs: list[dict[str, Any]] = []
        for td in tr.select("td.Past"):
            d1 = td.select_one(".Data01")
            if not d1:
                continue
            d1_txt = d1.get_text(" ", strip=True).replace("\xa0", " ")
            m_date = re.search(r"(\d{4})\.(\d{1,2})\.(\d{1,2})", d1_txt)
            if not m_date:
                continue
            run_date = f"{int(m_date.group(1)):04d}-{int(m_date.group(2)):02d}-{int(m_date.group(3)):02d}"

            # 開催場・着順（例: "2025.10.26 京都 3"）
            after_date = d1_txt[m_date.end() :].strip()
            parts_d1 = after_date.split()
            venue_name = parts_d1[0] if parts_d1 else None
            finish_pos: Optional[int] = None
            finish_status = "UNKNOWN"
            if len(parts_d1) >= 2:
                if parts_d1[-1].isdigit():
                    finish_pos = int(parts_d1[-1])
                    finish_status = "OK"
                else:
                    finish_status = parts_d1[-1]

            d2 = td.select_one(".Data02")
            race_name = d2.get_text(" ", strip=True) if d2 else ""
            past_race_a = td.select_one("a[href*='/race/']")
            past_race_id = _extract_id(str(past_race_a.get("href", "")) if past_race_a else "", r"/race/(\d{12})")

            grade_class, _ = infer_grade_class(race_name)

            # Data03: "18頭 14番 13人 荻野極 57.0"
            d3_txt = (
                td.select_one(".Data03").get_text(" ", strip=True).replace("\xa0", " ")
                if td.select_one(".Data03")
                else ""
            )
            m_fs = re.search(r"(\d+)頭", d3_txt)
            m_hn = re.search(r"(\d+)番", d3_txt)
            m_pop = re.search(r"(\d+)人", d3_txt)
            m_wc = re.search(r"(\d{2}\.\d)", d3_txt)
            field_size = int(m_fs.group(1)) if m_fs else None
            horse_num = int(m_hn.group(1)) if m_hn else None
            popularity = int(m_pop.group(1)) if m_pop else None
            weight_carried = float(m_wc.group(1)) if m_wc else None

            jockey_name: Optional[str] = None
            m_jk = re.search(r"\d+人\s+([^\s\d]+)", d3_txt)
            if m_jk:
                jockey_name = m_jk.group(1)

            # Data05: "芝3000(外) 3:04.4 稍"
            d5_txt = (
                td.select_one(".Data05").get_text(" ", strip=True).replace("\xa0", " ")
                if td.select_one(".Data05")
                else ""
            )
            surface = "unknown"
            if "障" in d5_txt:
                surface = "obstacle"
            elif "芝" in d5_txt:
                surface = "turf"
            elif "ダ" in d5_txt:
                surface = "dirt"
            m_dist = re.search(r"[芝ダ障](\d{3,4})", d5_txt)
            distance = int(m_dist.group(1)) if m_dist else None
            m_time = re.search(r"(\d+:\d{2}\.\d)", d5_txt)
            finish_time_sec = parse_time_to_seconds(m_time.group(1)) if m_time else None

            track_condition: Optional[str] = None
            for cand, norm in (("不", "不良"), ("稍", "稍重"), ("良", "良"), ("重", "重")):
                if re.search(rf"\b{cand}$|\s{cand}$", d5_txt):
                    track_condition = norm
                    break

            # Data06: "4-5-2-1 (35.7) 480(+8)"
            d6_txt = (
                td.select_one(".Data06").get_text(" ", strip=True).replace("\xa0", " ")
                if td.select_one(".Data06")
                else ""
            )
            m_corner = re.search(r"(\d+(?:-\d+)+)", d6_txt)
            corner_positions = m_corner.group(1) if m_corner else None
            m_l3f = re.search(r"\((\d{2}\.\d)\)", d6_txt)
            last_3f = float(m_l3f.group(1)) if m_l3f else None
            m_bw = re.search(r"(\d{3,4}\([+\-]?\d+\))", d6_txt)
            horse_weight, weight_diff = parse_horse_weight(m_bw.group(1)) if m_bw else (None, None)

            runs.append(
                {
                    "run_date": run_date,
                    "race_id": past_race_id,
                    "venue_name": venue_name,
                    "race_name": race_name,
                    "surface": surface,
                    "distance": distance,
                    "track_condition": track_condition,
                    "grade_class": grade_class,
                    "field_size": field_size,
                    "frame_num": None,
                    "horse_num": horse_num,
                    "finish_pos": finish_pos,
                    "finish_status": finish_status,
                    "weight_carried": weight_carried,
                    "finish_time_sec": finish_time_sec,
                    "last_3f": last_3f,
                    "corner_positions": corner_positions,
                    "horse_weight": horse_weight,
                    "weight_diff": weight_diff,
                    "win_odds": None,
                    "popularity": popularity,
                    "jockey_name": jockey_name,
                }
            )

        if runs:
            result[horse_id] = runs

    return result
