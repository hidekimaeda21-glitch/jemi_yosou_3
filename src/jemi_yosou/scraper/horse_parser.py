"""netkeiba 競走馬血統・プロフィールパーサー（/horse/ped/{horse_id}/ および旧2代血統表対応）。"""

from __future__ import annotations

import re
from typing import Any, Optional

from bs4 import BeautifulSoup

_EMPTY_PEDIGREE_VALUES: frozenset[str] = frozenset({"", "-", "--", "---", "----", "不明", "不詳"})
_SKIP_LINK_TEXTS: frozenset[str] = frozenset(
    {"[血統]", "[産駒]", "血統", "産駒", "[詳細]", "詳細", "成績", "[成績]", "もっと見る"}
)
_ERROR_TITLE_MARKERS: tuple[str, ...] = ("403", "404", "error", "エラー", "メンテナンス", "not found")


def _normalize_pedigree_name(raw: str) -> Optional[str]:
    """血統セルのテキストから余分な空白・改行・ノイズを正規化し、プレースホルダを None 化する。"""
    txt = re.sub(r"\s+", " ", (raw or "").replace("\xa0", " ")).strip()
    if txt in _EMPTY_PEDIGREE_VALUES or txt in _SKIP_LINK_TEXTS:
        return None
    if re.fullmatch(r"\[[^\]]+\]", txt):
        return None
    return txt


def _extract_first_line(el: Any) -> Optional[str]:
    lines = [ln.strip() for ln in el.get_text("\n").splitlines() if ln.strip()]
    for ln in lines:
        cleaned = re.sub(r"\[(?:血統|産駒|詳細|成績)\]", "", ln).strip()
        # 行末の「1999 鹿毛」や「(米)」のみの行はスキップし、馬名本体を採用する
        if re.fullmatch(r"\d{4}\s*.*", cleaned) and not re.search(r"[^\d\sァ-ンぁ-んー]", cleaned):
            continue
        norm = _normalize_pedigree_name(cleaned)
        if norm:
            return norm
    return None


def _extract_cell_horse_name(td: Any) -> Optional[str]:
    """blood_table の <td> から馬名を優先抽出（[血統]/[産駒]等の補助リンクを除外）。"""
    if td is None:
        return None
    for link in td.select("a"):
        href = str(link.get("href") or "")
        if "ped/" in href or "/horse/sire/" in href or "/horse/mare/" in href:
            raw_txt = link.get_text("", strip=True)
            if raw_txt in _SKIP_LINK_TEXTS:
                continue
        else:
            raw_txt = link.get_text("", strip=True)
            if raw_txt in _SKIP_LINK_TEXTS:
                continue
        name = _extract_first_line(link)
        if name:
            return name
    return _extract_first_line(td)


def _extract_horse_name_fallback(soup: BeautifulSoup) -> Optional[str]:
    """馬名を .horse_title h1 -> h1 -> <title> の優先順位で抽出する。"""
    for sel in (".horse_title h1", "h1"):
        el = soup.select_one(sel)
        if el is not None:
            cand = _normalize_pedigree_name(el.get_text(" ", strip=True))
            if cand and not any(m in cand.lower() for m in _ERROR_TITLE_MARKERS):
                return cand
    if soup.title is not None:
        title_txt = soup.title.get_text(" ", strip=True)
        if not any(m in title_txt.lower() for m in _ERROR_TITLE_MARKERS):
            head = re.split(r"[\(|｜]", title_txt, maxsplit=1)[0].strip()
            cand = _normalize_pedigree_name(head)
            if cand:
                return cand
    return None


def _infer_birth_year_from_horse_id(horse_id: str) -> Optional[int]:
    hid = str(horse_id or "").strip()
    if len(hid) >= 4 and hid[:4].isdigit():
        yr = int(hid[:4])
        if 1980 <= yr <= 2100:
            return yr
    return None


def _parse_blood_table(blood_tbl: Any) -> tuple[Optional[str], Optional[str], Optional[str], str]:
    """table.blood_table の構造（5代 / 3代 / 2代）を自動判定して父・母・母父を抽出する。"""
    trs = blood_tbl.select("tr")
    r16 = blood_tbl.select("td[rowspan='16']")
    r8 = blood_tbl.select("td[rowspan='8']")
    r4 = blood_tbl.select("td[rowspan='4']")
    r2 = blood_tbl.select("td[rowspan='2']")

    # 1. 5代血統表（db.netkeiba.com/horse/ped/{horse_id}/・全32行）
    if len(r16) >= 2 or len(trs) >= 17:
        sire = _extract_cell_horse_name(r16[0]) if len(r16) >= 2 else None
        dam = _extract_cell_horse_name(r16[1]) if len(r16) >= 2 else None
        damsire = _extract_cell_horse_name(r8[2]) if len(r8) >= 3 else None

        # rowspan 属性が省略・変更されている場合の位置ベースフォールバック
        if len(trs) >= 17:
            row0_tds = trs[0].select("td")
            row16_tds = trs[16].select("td")
            if sire is None and row0_tds:
                sire = _extract_cell_horse_name(row0_tds[0])
            if dam is None and row16_tds:
                dam = _extract_cell_horse_name(row16_tds[0])
            if damsire is None and len(row16_tds) >= 2:
                damsire = _extract_cell_horse_name(row16_tds[1])
        return sire, dam, damsire, "5gen"

    # 2. 3代血統表（全8行）
    if len(r4) >= 2:
        sire = _extract_cell_horse_name(r4[0])
        dam = _extract_cell_horse_name(r4[1])
        damsire = _extract_cell_horse_name(r2[2]) if len(r2) >= 3 else None
        if damsire is None and len(trs) >= 5:
            row4_tds = trs[4].select("td")
            if len(row4_tds) >= 2:
                damsire = _extract_cell_horse_name(row4_tds[1])
        return sire, dam, damsire, "3gen"

    # 3. 2代血統表（旧 /horse/{horse_id}/ 形式・全4行）
    if len(r2) >= 2 or len(trs) >= 3:
        sire = _extract_cell_horse_name(r2[0]) if len(r2) >= 2 else None
        dam = _extract_cell_horse_name(r2[1]) if len(r2) >= 2 else None
        damsire: Optional[str] = None
        if len(r2) >= 2:
            dam_tr = r2[1].find_parent("tr")
            if dam_tr is not None:
                dam_tds = dam_tr.select("td")
                if len(dam_tds) >= 2:
                    damsire = _extract_cell_horse_name(dam_tds[1])
        if len(trs) >= 3:
            row0_tds = trs[0].select("td")
            row2_tds = trs[2].select("td")
            if sire is None and row0_tds:
                sire = _extract_cell_horse_name(row0_tds[0])
            if dam is None and row2_tds:
                dam = _extract_cell_horse_name(row2_tds[0])
            if damsire is None and len(row2_tds) >= 2:
                damsire = _extract_cell_horse_name(row2_tds[1])
        return sire, dam, damsire, "2gen"

    return None, None, None, "none"


def parse_horse_profile(html: str, horse_id: str) -> dict[str, Any]:
    """db.netkeiba.com/horse/ped/{horse_id}/（または旧2代血統表）から血統と基本プロフィールを抽出する。

    メンテナンス画面やJS未実行の空ページで血統テーブルが不在の場合は
    has_blood_table=False / pedigree_layout="none" を返し、呼び出し側で DB の pedigree_fetched_at を刻印しない。
    """
    soup = BeautifulSoup(html, "lxml")

    horse_name = _extract_horse_name_fallback(soup)

    sex: Optional[str] = None
    txt01 = soup.select_one(".horse_title p.txt_01")
    if txt01 is not None:
        t = txt01.get_text(" ", strip=True)
        m_sex = re.search(r"([牡牝セ騙])", t)
        if m_sex:
            sex = "セ" if m_sex.group(1) == "騙" else m_sex.group(1)

    birth_year: Optional[int] = None
    for tr in soup.select("table.db_prof_table tr"):
        th = tr.select_one("th")
        td = tr.select_one("td")
        if th is None or td is None:
            continue
        if "生年月日" in th.get_text("", strip=True):
            m_y = re.search(r"(\d{4})\s*年", td.get_text(" ", strip=True))
            if m_y:
                year_val = int(m_y.group(1))
                if 1980 <= year_val <= 2100:
                    birth_year = year_val
            break
    if birth_year is None:
        birth_year = _infer_birth_year_from_horse_id(horse_id)

    sire: Optional[str] = None
    dam: Optional[str] = None
    damsire: Optional[str] = None
    pedigree_layout = "none"
    has_blood_table = False

    blood_tbl = soup.select_one("table.blood_table.detail") or soup.select_one("table.blood_table")
    if blood_tbl is not None:
        sire, dam, damsire, pedigree_layout = _parse_blood_table(blood_tbl)
        has_blood_table = bool(sire or dam or damsire)
        if not has_blood_table:
            pedigree_layout = "none"

    return {
        "horse_id": str(horse_id),
        "horse_name": horse_name,
        "sex": sex,
        "birth_year": birth_year,
        "sire": sire,
        "dam": dam,
        "damsire": damsire,
        "has_blood_table": has_blood_table,
        "pedigree_layout": pedigree_layout,
    }
