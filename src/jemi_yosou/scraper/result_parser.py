"""netkeiba レース確定結果＆払戻金パーサー（race.netkeiba.com/race/result.html）。"""

from __future__ import annotations

import re
from typing import Any, Optional

from bs4 import BeautifulSoup

from jemi_yosou.scraper.constants import (
    BET_TYPE_JP_TO_KEY,
    JRA_VENUE_CODE_TO_NAME,
    infer_grade_class,
    normalize_combination,
    parse_horse_weight,
    parse_surface_distance_direction,
    parse_time_to_seconds,
)

GRADE_ICON_MAP: dict[str, str] = {
    "Icon_GradeType1": "G1",
    "Icon_GradeType2": "G2",
    "Icon_GradeType3": "G3",
    "Icon_GradeType5": "OP",
    "Icon_GradeType15": "L",
    "Icon_GradeType16": "3勝",
    "Icon_GradeType17": "2勝",
    "Icon_GradeType18": "1勝",
}


def _extract_id(href: str, pattern: str) -> Optional[str]:
    m = re.search(pattern, href or "")
    return m.group(1) if m else None


def _parse_float(text: str) -> Optional[float]:
    s = (text or "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _parse_int(text: str) -> Optional[int]:
    m = re.search(r"\d+", (text or "").replace(",", ""))
    return int(m.group(0)) if m else None


def _extract_weather_and_going(data01_text: str) -> tuple[Optional[str], Optional[str]]:
    weather: Optional[str] = None
    going: Optional[str] = None
    m_w = re.search(r"天候\s*:\s*([^\s/]+)", data01_text)
    if m_w:
        weather = m_w.group(1).strip()
    for candidate in ("不良", "稍重", "良", "重"):
        if f"馬場:{candidate}" in data01_text or f"/{candidate}" in data01_text.replace(" ", ""):
            going = candidate
            break
    if going is None:
        m_g = re.search(r"馬場\s*:\s*([^\s/]+)", data01_text)
        if m_g:
            going = m_g.group(1).strip()
    return weather, going


def _parse_payouts(soup: BeautifulSoup) -> list[dict[str, Any]]:
    """table.Payout_Detail_Table から全8券種の確定払戻金を抽出する。"""
    payouts: list[dict[str, Any]] = []
    for tr in soup.select("table.Payout_Detail_Table tr"):
        th = tr.select_one("th")
        if not th:
            continue
        bet_jp = th.get_text("", strip=True)
        bet_type = BET_TYPE_JP_TO_KEY.get(bet_jp)
        if not bet_type:
            continue

        res_td = tr.select_one("td.Result")
        pay_td = tr.select_one("td.Payout")
        ninki_td = tr.select_one("td.Ninki")
        if not res_td or not pay_td:
            continue

        # 組番抽出：複数組（複勝・ワイド・同着）は <ul> または <div> 単位
        combos: list[str] = []
        uls = res_td.select("ul")
        if uls:
            for ul in uls:
                txt = ul.get_text(" ", strip=True)
                if txt:
                    combos.append(normalize_combination(bet_type, txt))
        else:
            divs = [d.get_text(" ", strip=True) for d in res_td.select("div")]
            non_empty = [d for d in divs if re.search(r"\d", d)]
            if non_empty:
                for d in non_empty:
                    combos.append(normalize_combination(bet_type, d))
            else:
                raw = res_td.get_text(" ", strip=True)
                if re.search(r"\d", raw):
                    combos.append(normalize_combination(bet_type, raw))

        # 払戻金抽出：'170円<br>1,070円<br>150円' 形式に対応
        pay_html = pay_td.decode_contents()
        pay_parts = re.split(r"<br\s*/?>", pay_html, flags=re.IGNORECASE)
        pay_values: list[int] = []
        for part in pay_parts:
            txt = BeautifulSoup(part, "lxml").get_text("", strip=True)
            for m in re.finditer(r"([\d,]+)\s*円", txt):
                pay_values.append(int(m.group(1).replace(",", "")))

        # 人気順抽出
        ninki_values: list[Optional[int]] = []
        if ninki_td:
            ninki_spans = ninki_td.select("span")
            if ninki_spans:
                for sp in ninki_spans:
                    ninki_values.append(_parse_int(sp.get_text("", strip=True)))
            else:
                for m in re.finditer(r"(\d+)\s*人気", ninki_td.get_text(" ", strip=True)):
                    ninki_values.append(int(m.group(1)))

        for idx, (combo, yen) in enumerate(zip(combos, pay_values)):
            pop = ninki_values[idx] if idx < len(ninki_values) else None
            payouts.append(
                {
                    "bet_type": bet_type,
                    "combination": combo,
                    "payout_yen": yen,
                    "popularity": pop,
                }
            )
    return payouts


def _interpolate_cumulative_time(points: list[tuple[int, float]], target_dist: int) -> Optional[float]:
    """距離-累積タイム系列から任意距離の累積タイムを取得（未一致時は隣接2点から線形補間）。"""
    if not points:
        return None
    for dist, sec in points:
        if dist == target_dist:
            return sec
    for (d_lo, s_lo), (d_hi, s_hi) in zip(points, points[1:]):
        if d_lo < target_dist < d_hi and d_hi > d_lo:
            ratio = (target_dist - d_lo) / (d_hi - d_lo)
            return s_lo + ratio * (s_hi - s_lo)
    return None


def _parse_lap_and_pace(soup: BeautifulSoup) -> dict[str, Any]:
    """table.Race_HaronTime および .RapPace_Title から前後半3F・ペース差・ペースラベルを抽出する。"""
    pace_label: Optional[str] = None
    pace_el = soup.select_one(".RapPace_Title")
    if pace_el is not None:
        pace_txt = pace_el.get_text(" ", strip=True)
        m_p = re.search(r"ペース\s*[:：]\s*([HMS])", pace_txt, flags=re.IGNORECASE)
        if not m_p:
            m_p = re.search(r"\b([HMS])\b", pace_txt, flags=re.IGNORECASE)
        if m_p:
            pace_label = m_p.group(1).upper()

    first_3f: Optional[float] = None
    last_3f: Optional[float] = None

    tbl = soup.select_one("table.Race_HaronTime")
    if tbl is not None:
        trs = tbl.select("tr")
        dists: list[int] = []
        cum_secs: list[Optional[float]] = []
        sec_laps: list[Optional[float]] = []

        if len(trs) >= 1:
            for c in trs[0].select("th,td"):
                m_d = re.search(r"(\d+)\s*m", c.get_text("", strip=True), flags=re.IGNORECASE)
                if m_d:
                    dists.append(int(m_d.group(1)))
        if len(trs) >= 2:
            cum_secs = [parse_time_to_seconds(c.get_text("", strip=True)) for c in trs[1].select("td,th")]
        if len(trs) >= 3:
            sec_laps = [_parse_float(c.get_text("", strip=True)) for c in trs[2].select("td,th")]

        if dists and len(dists) == len(cum_secs):
            points = sorted(
                ((d, s) for d, s in zip(dists, cum_secs) if s is not None),
                key=lambda x: x[0],
            )
            if points:
                total_dist = points[-1][0]
                if total_dist >= 600:
                    f3 = _interpolate_cumulative_time(points, 600)
                    if f3 is not None:
                        first_3f = round(f3, 2)
                    c_end = _interpolate_cumulative_time(points, total_dist)
                    c_prev = _interpolate_cumulative_time(points, total_dist - 600)
                    if total_dist == 600 and c_end is not None:
                        last_3f = round(c_end, 2)
                    elif c_end is not None and c_prev is not None:
                        last_3f = round(c_end - c_prev, 2)

        # 距離ヘッダ欠落時のみ区間ラップ先頭/末尾3ハロンの合算へフォールバック
        if first_3f is None and len(sec_laps) >= 3 and all(v is not None for v in sec_laps[:3]):
            first_3f = round(sum(float(v) for v in sec_laps[:3] if v is not None), 2)
        if last_3f is None and len(sec_laps) >= 3 and all(v is not None for v in sec_laps[-3:]):
            last_3f = round(sum(float(v) for v in sec_laps[-3:] if v is not None), 2)

    # 異常値ガード（25.0秒〜55.0秒外は欠損扱い）
    if first_3f is not None and not (25.0 <= first_3f <= 55.0):
        first_3f = None
    if last_3f is not None and not (25.0 <= last_3f <= 55.0):
        last_3f = None

    pace_diff: Optional[float] = None
    if first_3f is not None and last_3f is not None:
        pace_diff = round(first_3f - last_3f, 2)

    return {
        "first_3f_sec": first_3f,
        "last_3f_sec": last_3f,
        "pace_diff_sec": pace_diff,
        "pace_label": pace_label,
    }


def parse_race_result(
    html: str,
    race_id: str,
    race_date: Optional[str] = None,
    source_url: Optional[str] = None,
) -> dict[str, Any]:
    """race.netkeiba.com/race/result.html をパースして race / entries / payouts を返す。"""
    soup = BeautifulSoup(html, "lxml")

    # タイトルやパンくずから開催日を補完（YYYY年MM月DD日）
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

    data01_el = soup.select_one(".RaceData01")
    data02_el = soup.select_one(".RaceData02")
    data01_txt = data01_el.get_text(" ", strip=True) if data01_el else ""
    data02_txt = data02_el.get_text(" ", strip=True) if data02_el else ""

    surface, distance, direction = parse_surface_distance_direction(data01_txt)
    weather, track_condition = _extract_weather_and_going(data01_txt)
    m_st = re.search(r"(\d{1,2}:\d{2})", data01_txt)
    start_time = m_st.group(1) if m_st else None

    grade_hint = ""
    for cls_name, lbl in GRADE_ICON_MAP.items():
        if cls_name in icon_classes:
            grade_hint = lbl
            break
    grade_class, class_level = infer_grade_class(race_name, f"{grade_hint} {data02_txt}")

    venue_code = race_id[4:6]
    venue_name = JRA_VENUE_CODE_TO_NAME.get(venue_code, f"不明({venue_code})")
    race_num = int(race_id[10:12])

    entries: list[dict[str, Any]] = []
    for tr in soup.select("table#All_Result_Table tbody tr"):
        tds = tr.select("td")
        if len(tds) < 12:
            continue

        rank_raw = tds[0].get_text("", strip=True)
        finish_pos = int(rank_raw) if rank_raw.isdigit() else None
        finish_status = "OK" if finish_pos is not None else (rank_raw or "UNKNOWN")

        frame_num = _parse_int(tds[1].get_text("", strip=True))
        horse_num = _parse_int(tds[2].get_text("", strip=True))
        if horse_num is None:
            continue

        horse_a = tds[3].select_one("a")
        horse_name = horse_a.get_text("", strip=True) if horse_a else tds[3].get_text("", strip=True)
        horse_id = (
            _extract_id(str(horse_a.get("href", "")) if horse_a else "", r"/horse/(\w+)")
            or f"unknown_{race_id}_{horse_num}"
        )

        sex_age = tds[4].get_text("", strip=True)
        sex = sex_age[0] if sex_age else None
        age = _parse_int(sex_age[1:]) if len(sex_age) > 1 else None

        weight_carried = _parse_float(tds[5].get_text("", strip=True))

        jockey_a = tds[6].select_one("a")
        jockey_name = jockey_a.get_text("", strip=True) if jockey_a else tds[6].get_text("", strip=True)
        jockey_id = _extract_id(str(jockey_a.get("href", "")) if jockey_a else "", r"/jockey/(?:result/recent/)?(\w+)")

        finish_time_sec = parse_time_to_seconds(tds[7].get_text("", strip=True))
        margin = tds[8].get_text("", strip=True) or None
        popularity = _parse_int(tds[9].get_text("", strip=True))
        win_odds = _parse_float(tds[10].get_text("", strip=True))
        last_3f = _parse_float(tds[11].get_text("", strip=True))

        corner_positions = tds[12].get_text("", strip=True) if len(tds) > 12 else None
        if corner_positions == "":
            corner_positions = None

        trainer_id: Optional[str] = None
        trainer_name: Optional[str] = None
        if len(tds) > 13:
            trainer_a = tds[13].select_one("a")
            trainer_name = tds[13].get_text(" ", strip=True) or None
            trainer_id = _extract_id(
                str(trainer_a.get("href", "")) if trainer_a else "",
                r"/trainer/(?:result/recent/)?(\w+)",
            )

        horse_weight, weight_diff = (
            parse_horse_weight(tds[14].get_text("", strip=True).replace(" ", "")) if len(tds) > 14 else (None, None)
        )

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
                "finish_pos": finish_pos,
                "finish_status": finish_status,
                "finish_time_sec": finish_time_sec,
                "margin": margin,
                "last_3f": last_3f,
                "corner_positions": corner_positions,
                "win_odds": win_odds,
                "popularity": popularity,
                "prize_man_yen": None,
            }
        )

    payouts = _parse_payouts(soup)
    lap_info = _parse_lap_and_pace(soup)
    field_size = len(entries) if entries else None
    is_finished = 1 if any(e["finish_pos"] == 1 for e in entries) else 0

    is_canceled = False
    if is_finished == 0:
        # 個別馬の競走中止（table#All_Result_Table 内）を誤検知しないよう結果テーブルを除外して本文判定する
        soup_copy = BeautifulSoup(html, "lxml")
        for tbl in soup_copy.select("table#All_Result_Table"):
            tbl.decompose()
        non_table_text = soup_copy.get_text(" ", strip=True)
        if re.search(
            r"開催中止|レース中止|競走中止|開催取[り]?やめ|競走取[り]?やめ|中止となりました|取止め",
            non_table_text,
        ):
            is_canceled = True
    race_status = "FINISHED" if is_finished == 1 else ("CANCELED" if is_canceled else "UPCOMING")

    race = {
        "race_id": race_id,
        "race_date": resolved_date,
        "venue_code": venue_code,
        "venue_name": venue_name,
        "race_num": race_num,
        "race_name": race_name,
        "start_time": start_time,
        "surface": surface,
        "distance": distance,
        "direction": direction,
        "weather": weather,
        "track_condition": track_condition,
        "grade_class": grade_class,
        "class_level": class_level,
        "field_size": field_size,
        "first_3f_sec": lap_info["first_3f_sec"],
        "last_3f_sec": lap_info["last_3f_sec"],
        "pace_diff_sec": lap_info["pace_diff_sec"],
        "pace_label": lap_info["pace_label"],
        "is_win5_leg": is_win5_leg,
        "is_finished": is_finished,
        "race_status": race_status,
        "source_url": source_url,
    }

    return {"race": race, "entries": entries, "payouts": payouts}


def parse_japanese_yen(text: str) -> Optional[int]:
    """'620万1500円' / '11万9790円' / '1億234万5600円' / '54,320円' / '-円' を整数円へ変換する。"""
    cleaned = re.sub(r"[\s,]", "", str(text or ""))
    m = re.search(r"(?:(\d+)億)?(?:(\d+)万)?(\d+)?円", cleaned)
    if not m:
        return None
    oku_s, man_s, rem_s = m.group(1), m.group(2), m.group(3)
    if oku_s is None and man_s is None and rem_s is None:
        return None
    total = (
        (int(oku_s) * 100_000_000 if oku_s else 0)
        + (int(man_s) * 10_000 if man_s else 0)
        + (int(rem_s) if rem_s else 0)
    )
    return int(total) if total > 0 else None


def parse_win5_result(html: str, race_date: str) -> dict[str, Any]:
    """race.netkeiba.com/top/win5.html?date=YYYYMMDD から対象5レースIDとWIN5払戻金を抽出する。"""
    soup = BeautifulSoup(html, "lxml")

    leg_race_ids: list[str] = []
    seen_leg_ids: set[str] = set()
    for a in soup.select("table.win5raceresult2 a[href*='race_id=']"):
        m_id = re.search(r"race_id=(\d{12})", str(a.get("href", "")))
        if m_id:
            rid = m_id.group(1)
            if rid not in seen_leg_ids:
                seen_leg_ids.add(rid)
                leg_race_ids.append(rid)
                if len(leg_race_ids) >= 5:
                    break

    combos: list[str] = []
    pay_values: list[int] = []
    win5_table_text_parts: list[str] = []
    zero_winning_tickets = False

    for tr in soup.select("table.Win5_Table tr"):
        win5_table_text_parts.append(tr.get_text(" ", strip=True))
        th = tr.select_one("th")
        td = tr.select_one("td")
        if not th or not td:
            continue
        header = th.get_text("", strip=True)

        if "的中馬番" in header:
            uls = td.select("div.Win5_UmabanWrap ul") or td.select("ul")
            for ul in uls:
                nums: list[str] = []
                for li in ul.select("li"):
                    t = li.get_text("", strip=True)
                    if t.isdigit():
                        nums.append(str(int(t)))
                # WIN5の組番は1R〜5Rのレース順が必須（ソート禁止）
                if len(nums) == 5:
                    combos.append("-".join(nums))

        elif "払戻金" in header:
            pay_html = td.decode_contents()
            parts = re.split(r"<br\s*/?>|</li>|</p>", pay_html, flags=re.IGNORECASE)
            for part in parts:
                part_txt = BeautifulSoup(part, "lxml").get_text("", strip=True)
                yen = parse_japanese_yen(part_txt)
                if yen is not None:
                    pay_values.append(yen)

        elif "的中票数" in header:
            ticket_txt = re.sub(r"[\s,]", "", td.get_text("", strip=True))
            if re.search(r"(?:^|\D)0票", ticket_txt):
                zero_winning_tickets = True

    table_text = " ".join(win5_table_text_parts)
    is_carryover = bool(
        (not pay_values) and (
            "キャリーオーバー" in table_text or "的中なし" in table_text or zero_winning_tickets
        )
    )
    body_text = soup.get_text(" ", strip=True)
    is_canceled = bool(
        (not pay_values)
        and (not is_carryover)
        and re.search(r"開催中止|不成立|発売取[り]?やめ|取止め", body_text)
    )

    payouts: list[dict[str, Any]] = []
    if combos and pay_values:
        for combo, yen in zip(combos, pay_values):
            payouts.append(
                {
                    "bet_type": "win5",
                    "combination": combo,
                    "payout_yen": int(yen),
                    "popularity": None,
                }
            )
    elif pay_values:
        for yen in pay_values:
            payouts.append(
                {
                    "bet_type": "win5",
                    "combination": "WIN5",
                    "payout_yen": int(yen),
                    "popularity": None,
                }
            )

    return {
        "race_date": race_date,
        "leg_race_ids": leg_race_ids,
        "payouts": payouts,
        "is_carryover": is_carryover,
        "is_canceled": is_canceled,
        "is_finished": bool(payouts) or is_carryover,
    }
