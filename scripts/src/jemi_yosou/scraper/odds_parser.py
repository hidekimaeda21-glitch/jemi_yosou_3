"""netkeiba JRAオッズAPIパーサー（api_get_jra_odds.html）。

対応券種：
- type=1 -> 単勝(key="1") / 複勝(key="2")
- type=4 -> 馬連(key="4")
- type=5 -> ワイド(key="5")
- type=7 -> 3連複(key="7")
"""

from __future__ import annotations

import json
from typing import Any, Optional

ODDS_TYPE_MAP: dict[str, tuple[int, str, int]] = {
    # bet_type: (api_type_param, response_key, num_horses_in_combo)
    "tansho": (1, "1", 1),
    "fukusho": (1, "2", 1),
    "umaren": (4, "4", 2),
    "wide": (5, "5", 2),
    "sanrenpuku": (7, "7", 3),
}


def _decode_combo_key(raw_key: str, num_horses: int) -> str:
    """'010203' -> '1-2-3' のように2桁ゼロ埋め組番を正規化する。"""
    if len(raw_key) == num_horses * 2 and raw_key.isdigit():
        nums = [int(raw_key[i : i + 2]) for i in range(0, len(raw_key), 2)]
        return "-".join(str(n) for n in sorted(nums))
    return raw_key


def _to_float(val: Any) -> Optional[float]:
    try:
        v = float(str(val).replace(",", "").strip())
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def parse_jra_odds_json(raw_text: str, target_bet_types: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    """api_get_jra_odds.html のJSONレスポンスから指定券種のオッズ一覧を抽出する。"""
    payload = json.loads(raw_text)
    data = payload.get("data")
    if not isinstance(data, dict):
        return {bt: [] for bt in target_bet_types}

    odds_root = data.get("odds")
    if not isinstance(odds_root, dict):
        return {bt: [] for bt in target_bet_types}

    parsed: dict[str, list[dict[str, Any]]] = {}
    for bt in target_bet_types:
        _, resp_key, num_horses = ODDS_TYPE_MAP[bt]
        bucket = odds_root.get(resp_key)
        rows: list[dict[str, Any]] = []
        if isinstance(bucket, dict):
            for combo_key, vals in bucket.items():
                if not isinstance(vals, list) or not vals:
                    continue
                odds_min = _to_float(vals[0])
                if odds_min is None:
                    continue
                odds_max = _to_float(vals[1]) if len(vals) > 1 else None
                rows.append(
                    {
                        "combination": _decode_combo_key(str(combo_key), num_horses),
                        "odds": odds_min,
                        "odds_max": odds_max,
                    }
                )
        parsed[bt] = rows
    return parsed
