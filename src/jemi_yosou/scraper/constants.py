"""JRA競馬場コード・クラス水準・馬券種別の正規化定数。"""

from __future__ import annotations

import re
from typing import Optional

# JRA中央10競馬場コード（netkeiba race_id の 5〜6桁目）
JRA_VENUE_CODE_TO_NAME: dict[str, str] = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}

JRA_VENUE_NAME_TO_CODE: dict[str, str] = {v: k for k, v in JRA_VENUE_CODE_TO_NAME.items()}

# 払戻金・オッズの券種正規化マップ
BET_TYPE_JP_TO_KEY: dict[str, str] = {
    "単勝": "tansho",
    "複勝": "fukusho",
    "枠連": "wakuren",
    "馬連": "umaren",
    "ワイド": "wide",
    "馬単": "umatan",
    "3連複": "sanrenpuku",
    "三連複": "sanrenpuku",
    "3連単": "sanrentan",
    "三連単": "sanrentan",
}

# クラス水準マッピング（Layer 1 客観特徴量の基準レート）
CLASS_LEVEL_MAP: dict[str, float] = {
    "新馬": 1.0,
    "未勝利": 2.0,
    "1勝": 3.0,
    "2勝": 4.0,
    "3勝": 5.0,
    "OP": 6.0,
    "L": 6.5,
    "G3": 7.5,
    "G2": 8.5,
    "G1": 10.0,
}


def infer_grade_class(race_name: str, race_info_text: str = "") -> tuple[str, float]:
    """レース名および条件テキストから統一クラス名とクラス水準レートを推定する。"""
    combined = f"{race_name} {race_info_text}"
    if re.search(r"\bG1\b|GI(?!I)|\bJ\.G1\b|GⅠ", combined):
        return "G1", CLASS_LEVEL_MAP["G1"]
    if re.search(r"\bG2\b|GII(?!I)|\bJ\.G2\b|GⅡ", combined):
        return "G2", CLASS_LEVEL_MAP["G2"]
    if re.search(r"\bG3\b|GIII|\bJ\.G3\b|GⅢ", combined):
        return "G3", CLASS_LEVEL_MAP["G3"]
    if re.search(r"\(L\)|リステッド", combined):
        return "L", CLASS_LEVEL_MAP["L"]
    if "オープン" in combined or "(OP)" in combined or "OP" in combined:
        return "OP", CLASS_LEVEL_MAP["OP"]
    if "3勝" in combined or "1600万" in combined:
        return "3勝", CLASS_LEVEL_MAP["3勝"]
    if "2勝" in combined or "1000万" in combined:
        return "2勝", CLASS_LEVEL_MAP["2勝"]
    if "1勝" in combined or "500万" in combined:
        return "1勝", CLASS_LEVEL_MAP["1勝"]
    if "新馬" in combined:
        return "新馬", CLASS_LEVEL_MAP["新馬"]
    if "未勝利" in combined:
        return "未勝利", CLASS_LEVEL_MAP["未勝利"]
    return "UNKNOWN", 3.0


def parse_time_to_seconds(time_str: str) -> Optional[float]:
    """'1:33.5' や '58.2' 形式の走破タイムを秒（float）へ変換する。"""
    s = (time_str or "").strip()
    if not s:
        return None
    m = re.match(r"^(\d+):(\d+(?:\.\d+)?)$", s)
    if m:
        return int(m.group(1)) * 60.0 + float(m.group(2))
    m2 = re.match(r"^(\d+(?:\.\d+)?)$", s)
    if m2:
        return float(m2.group(1))
    return None


def parse_surface_distance_direction(text: str) -> tuple[str, Optional[int], Optional[str]]:
    """'芝左2400m' / 'ダ右1800m' / '障芝 ダート3000m' 等から馬場・距離・回りを抽出する。"""
    s = (text or "").replace("\xa0", " ").strip()
    surface = "unknown"
    if "障" in s:
        surface = "obstacle"
    elif "芝" in s:
        surface = "turf"
    elif "ダ" in s:
        surface = "dirt"

    dist_m = re.search(r"(\d{3,4})\s*m", s)
    distance = int(dist_m.group(1)) if dist_m else None

    direction: Optional[str] = None
    if "直線" in s or "直" in s:
        direction = "straight"
    elif "左" in s:
        direction = "left"
    elif "右" in s:
        direction = "right"
    return surface, distance, direction


def parse_horse_weight(text: str) -> tuple[Optional[int], Optional[int]]:
    """'486(+4)' / '502(-2)' / '470(0)' / '計不' から馬体重と増減を抽出する。"""
    s = (text or "").strip()
    m = re.match(r"^(\d{3,4})\(([+\-]?\d+)\)$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.match(r"^(\d{3,4})", s)
    if m2:
        return int(m2.group(1)), None
    return None, None


def normalize_combination(bet_type: str, raw_combo: str) -> str:
    """払戻金・オッズの組番表記をハイフン区切りへ統一する（順不同券種は昇順ソート）。"""
    nums = [int(x) for x in re.findall(r"\d+", raw_combo)]
    if not nums:
        return raw_combo.strip()
    if bet_type in {"wakuren", "umaren", "wide", "sanrenpuku"}:
        nums = sorted(nums)
    return "-".join(str(n) for n in nums)
